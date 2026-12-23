// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Response usage and full-turn latency metrics for routed requests.

use std::sync::LazyLock;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use opentelemetry::{KeyValue, global};
use switchyard_protocol::{LlmResponse, LlmResponseChunk, Response, Usage};
use switchyard_translation::StreamCodecRegistry;

use crate::SharedRoutingLog;
use crate::routing_log::RoutingLogContext;
use crate::stats::{StatsAccumulator, TokenUsage};

static STREAM_CODECS: LazyLock<StreamCodecRegistry> =
    LazyLock::new(StreamCodecRegistry::with_builtins);

/// A dropped response is a request failure even if its backend dispatched successfully.
struct RequestCompletion {
    stats: Option<StatsAccumulator>,
}

impl RequestCompletion {
    fn finish(&mut self) {
        self.stats = None;
    }
}

impl Drop for RequestCompletion {
    fn drop(&mut self) {
        if let Some(stats) = &self.stats {
            stats.record_request_failure();
        }
    }
}

/// Observes a routed response without changing its aggregate or streaming contents.
/// `model` is the served target; stats retain both target and provider aggregates.
pub(crate) fn observe(
    response: Response,
    model: &str,
    provider_model: &str,
    started: Instant,
    stats: StatsAccumulator,
    cache_eligible: f64,
    routing_log: Option<(SharedRoutingLog, RoutingLogContext)>,
) -> Response {
    let Response {
        llm_response,
        metadata,
        upstream_headers,
    } = response;
    let model = model.to_string();
    let provider_model = provider_model.to_string();

    let llm_response = match llm_response {
        LlmResponse::Agg(agg) => {
            record_terminal(&stats, &agg.usage, &model, started, cache_eligible);
            if let Some((log, context)) = routing_log {
                let duration = context.answer_duration(false);
                log.append(context, &model, &provider_model, None, &agg.usage, duration);
            }
            LlmResponse::Agg(agg)
        }
        LlmResponse::Stream(mut stream) => {
            let mut completion = RequestCompletion {
                stats: Some(stats.clone()),
            };
            let wrapped = async_stream::stream! {
                let mut latest_usage = None;
                let mut terminal_seen = false;
                let mut recorded = false;
                while let Some(item) = stream.next().await {
                    let failed = match &item {
                        Err(_) => true,
                        Ok(event) => event.normalized().iter().any(|chunk| {
                            matches!(
                                chunk,
                                LlmResponseChunk::StreamError { .. }
                                    | LlmResponseChunk::DecodeError { .. }
                            )
                        }),
                    };
                    if failed {
                        // Only usage in the error event is final. Earlier counts can be partial.
                        latest_usage = None;
                        stats.record_response_error(model.as_str());
                        completion.finish();
                    }
                    if let Ok(event) = &item {
                        for chunk in event.normalized() {
                            match chunk {
                                LlmResponseChunk::Usage(usage) => {
                                    latest_usage = Some(usage.clone());
                                }
                                LlmResponseChunk::MessageStop { .. } => {
                                    terminal_seen = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    // Commit before yielding: a client can stop polling at the terminal event.
                    if !recorded && (failed || terminal_seen) {
                        if let Some(usage) = latest_usage.as_ref() {
                            record_terminal(&stats, usage, &model, started, cache_eligible);
                            recorded = true;
                        }
                        if (failed || recorded) && let Some((log, context)) = routing_log.as_ref() {
                            log.append(
                                context.clone().with_success(!failed),
                                &model,
                                &provider_model,
                                None,
                                latest_usage.as_ref().unwrap_or(&Usage::default()),
                                context.answer_duration(true),
                            );
                        }
                    }
                    // A consumer can stop at the terminal event without polling EOF.
                    if !failed && let Ok(event) = &item
                    {
                        let terminal = event.preservation().map_or(terminal_seen, |frame| {
                            STREAM_CODECS.codec(frame.source().clone()).is_ok_and(|codec| {
                                codec.stops_at_terminal_event() && codec.is_terminal_event(frame.raw())
                            })
                        });
                        if terminal {
                            completion.finish();
                        }
                    }
                    yield item;
                    if failed {
                        return;
                    }
                }
                if !recorded {
                    let usage = latest_usage.unwrap_or_default();
                    record_terminal(&stats, &usage, &model, started, cache_eligible);
                    if let Some((log, context)) = routing_log {
                        let duration = context.answer_duration(true);
                        log.append(context, &model, &provider_model, None, &usage, duration);
                    }
                }
                completion.finish();
            };
            LlmResponse::Stream(Box::pin(wrapped))
        }
    };

    Response {
        llm_response,
        metadata,
        upstream_headers,
    }
}

pub(crate) fn token_usage(usage: &Usage) -> TokenUsage {
    let cached_tokens = usage.cached_input_tokens().unwrap_or(0);
    let cache_creation_tokens = usage.cache_creation_input_tokens().unwrap_or(0);
    TokenUsage {
        prompt_tokens: usage
            .input_tokens
            .unwrap_or(0)
            .saturating_add(cached_tokens)
            .saturating_add(cache_creation_tokens),
        completion_tokens: usage.output_tokens.unwrap_or(0),
        cached_tokens,
        cache_creation_tokens,
        cacheable_prompt_tokens: 0,
        reasoning_tokens: usage.reasoning_tokens.unwrap_or(0),
    }
}

/// Records final usage and latency in both OpenTelemetry metrics and JSON stats.
fn record_terminal(
    stats: &StatsAccumulator,
    usage: &Usage,
    model: &str,
    started: Instant,
    cache_eligible: f64,
) {
    let total_latency = started.elapsed();
    let provider_model = stats.provider_model(&model.into());
    record_usage(usage, &provider_model);
    record_latency(&provider_model, total_latency);
    let mut token_usage = token_usage(usage);
    token_usage.cacheable_prompt_tokens =
        (token_usage.prompt_tokens as f64 * cache_eligible).round() as u64;
    stats.record_usage(model, token_usage, total_latency.as_secs_f64() * 1_000.0);
}

fn attributes(model: &str) -> [KeyValue; 1] {
    [KeyValue::new("model", model.to_string())]
}

fn record_usage(usage: &Usage, model: &str) {
    let attributes = attributes(model);
    let meter = global::meter("switchyard");
    let cached = usage.cached_input_tokens();
    let cache_creation = usage.cache_creation_input_tokens();

    if usage.input_tokens.is_some() || cached.is_some() || cache_creation.is_some() {
        let prompt =
            usage.input_tokens.unwrap_or(0) + cached.unwrap_or(0) + cache_creation.unwrap_or(0);
        meter
            .u64_counter("switchyard.prompt_tokens")
            .build()
            .add(prompt, &attributes);
    }
    for (name, value) in [
        ("switchyard.completion_tokens", usage.output_tokens),
        ("switchyard.cached_tokens", cached),
        ("switchyard.cache_creation_tokens", cache_creation),
        ("switchyard.reasoning_tokens", usage.reasoning_tokens),
    ] {
        if let Some(value) = value {
            meter.u64_counter(name).build().add(value, &attributes);
        }
    }
}

fn record_latency(model: &str, latency: Duration) {
    global::meter("switchyard")
        .f64_histogram("switchyard.total_latency_ms")
        .build()
        .record(latency.as_secs_f64() * 1000.0, &attributes(model));
}

#[cfg(test)]
mod tests {
    use futures_util::{StreamExt, stream};
    use switchyard_protocol::{LlmResponseChunk, LlmResponseStreamEvent, Metadata, Response};

    use super::*;

    /// An OpenAI Responses client may stop polling immediately after receiving the
    /// terminal `response.completed` event. Switchyard must record usage and routing
    /// data before returning that event because the stream wrapper will not resume
    /// after the client drops it.
    #[tokio::test]
    async fn terminal_event_is_recorded_before_the_client_drops_the_stream() {
        let dir = tempfile::tempdir().expect("temp dir");
        let log = SharedRoutingLog::new(dir.path().join("routing.jsonl")).expect("routing log");
        let context = RoutingLogContext::from_metadata(&Metadata {
            session_id: Some("streaming-session".to_string()),
            ..Metadata::default()
        });
        context.dispatched(Duration::from_millis(50));
        let usage = Usage {
            input_tokens: Some(10),
            output_tokens: Some(3),
            ..Usage::default()
        };
        let source = stream::iter([Ok(LlmResponseStreamEvent::new(vec![
            LlmResponseChunk::Usage(usage),
            LlmResponseChunk::MessageStop { reason: None },
        ]))]);
        let response = Response {
            llm_response: LlmResponse::Stream(Box::pin(source)),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        };
        let stats = StatsAccumulator::default();
        let observed = observe(
            response,
            "model/worker",
            "model/worker",
            Instant::now(),
            stats.clone(),
            0.0,
            Some((log.clone(), context)),
        );

        let LlmResponse::Stream(mut observed) = observed.llm_response else {
            panic!("expected stream");
        };
        assert!(observed.next().await.is_some());
        drop(observed);

        let routing = log
            .snapshot_session("streaming-session")
            .expect("read routing log")
            .expect("terminal event was recorded");
        let routing = serde_json::to_value(routing).expect("serialize routing stats");
        assert_eq!(routing["models"]["model/worker"]["calls"], 1);
        assert_eq!(routing["models"]["model/worker"]["prompt_tokens"], 10);
        assert_eq!(routing["models"]["model/worker"]["completion_tokens"], 3);
        assert!(
            routing["total_llm_latency_ms"]
                .as_f64()
                .is_some_and(|ms| ms >= 50.0)
        );
        assert_eq!(routing["calls_with_latency"], 1);

        let process = stats.snapshot();
        assert_eq!(process.total_errors, 0);
        assert_eq!(process.models["model/worker"].prompt_tokens, 10);
        assert_eq!(process.models["model/worker"].completion_tokens, 3);
    }
}
