// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Response usage and full-turn latency metrics for routed requests.

use std::time::{Duration, Instant};

use futures_util::StreamExt;
use opentelemetry::{KeyValue, global};
use switchyard_protocol::{LlmResponse, LlmResponseChunk, ModelId, Response, Usage};
use switchyard_translation::stops_stream_at_event;

use crate::RequestLog;
use crate::stats::{RequestCompletion, StatsAccumulator, TokenUsage};

/// Observes a routed response without changing its aggregate or streaming contents.
/// `model` is the served target; stats retain both target and provider aggregates.
pub(crate) fn observe(
    mut response: Response,
    model: &ModelId,
    started: Instant,
    stats: StatsAccumulator,
    completion: &mut RequestCompletion,
    cache_eligible: f64,
    mut routing_log: Option<RequestLog>,
) -> Response {
    response.llm_response = match response.llm_response {
        LlmResponse::Agg(agg) => {
            record_terminal(&stats, &agg.usage, model, started, cache_eligible);
            if let Some((log, context)) = routing_log {
                let duration = context.answer_duration(false);
                log.append(
                    context,
                    model,
                    stats.provider_model(model),
                    None,
                    &agg.usage,
                    duration,
                );
            }
            LlmResponse::Agg(agg)
        }
        LlmResponse::Stream(mut stream) => {
            let model = model.clone();
            // Take ownership before the first poll: the client can drop an unread body.
            let mut completion = std::mem::take(completion);
            LlmResponse::Stream(Box::pin(async_stream::stream! {
                let mut record = |usage: Option<&Usage>, success: bool| {
                    if let Some(usage) = usage {
                        record_terminal(&stats, usage, &model, started, cache_eligible);
                    }
                    if let Some((log, context)) = routing_log.take() {
                        let duration = context.answer_duration(true);
                        log.append(
                            context.with_success(success),
                            &model,
                            stats.provider_model(&model),
                            None,
                            usage.unwrap_or(&Usage::default()),
                            duration,
                        );
                    }
                };
                let mut latest_usage = Usage::default();
                while let Some(item) = stream.next().await {
                    let mut failed = item.is_err();
                    let mut terminal = false;
                    let mut event_usage = None;
                    if let Ok(event) = &item {
                        for chunk in event.normalized() {
                            match chunk {
                                LlmResponseChunk::Usage(usage) => event_usage = Some(usage),
                                LlmResponseChunk::MessageStop { .. } => terminal = true,
                                LlmResponseChunk::StreamError { .. }
                                | LlmResponseChunk::DecodeError { .. } => failed = true,
                                _ => {}
                            }
                        }
                        // Chat and Converse can send final usage after MessageStop.
                        if let Some(frame) = event.preservation() {
                            terminal = stops_stream_at_event(frame);
                        }
                    }
                    if failed {
                        // Only the error event can supply final usage for a failed stream.
                        if completion.pending() {
                            record(event_usage, false);
                        }
                        stats.record_response_error(&model, &mut completion);
                        yield item;
                        return;
                    }
                    if terminal && completion.pending() {
                        // A client can stop polling as soon as it receives this event.
                        record(Some(event_usage.unwrap_or(&latest_usage)), true);
                        completion.finish();
                    } else if let Some(usage) = event_usage {
                        latest_usage.clone_from(usage);
                    }
                    yield item;
                }
                if completion.pending() {
                    record(Some(&latest_usage), true);
                    completion.finish();
                }
            }))
        }
    };
    response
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
    model: &ModelId,
    started: Instant,
    cache_eligible: f64,
) {
    let total_latency = started.elapsed();
    let provider_model = stats.provider_model(model);
    record_usage(usage, provider_model);
    record_latency(provider_model, total_latency);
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
    use crate::SharedRoutingLog;
    use crate::routing_log::RoutingLogContext;

    #[tokio::test]
    async fn terminal_event_is_recorded_before_the_client_drops_the_stream()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let log = SharedRoutingLog::new(dir.path().join("routing.jsonl"))?;
        let context = RoutingLogContext::from_metadata(&Metadata {
            session_id: Some("streaming-session".into()),
            ..Metadata::default()
        });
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
            &"model/worker".into(),
            Instant::now(),
            stats.clone(),
            &mut stats.completion(),
            0.0,
            Some((log.clone(), context)),
        );
        let LlmResponse::Stream(mut observed) = observed.llm_response else {
            return Err("expected stream".into());
        };
        assert!(observed.next().await.is_some());
        drop(observed);

        let session = log
            .snapshot_session("streaming-session")?
            .ok_or("missing stream")?;
        let routing = serde_json::to_value(session)?;
        assert_eq!(routing["models"]["model/worker"]["calls"], 1);
        assert_eq!(routing["models"]["model/worker"]["prompt_tokens"], 10);
        assert_eq!(routing["models"]["model/worker"]["completion_tokens"], 3);

        let process = stats.snapshot();
        assert_eq!(process.models["model/worker"].prompt_tokens, 10);
        assert_eq!(process.models["model/worker"].completion_tokens, 3);
        Ok(())
    }
}
