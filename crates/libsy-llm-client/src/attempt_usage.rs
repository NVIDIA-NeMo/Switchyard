// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tracks usage and outcome for one dispatched HTTP attempt.

use std::task::{Poll, ready};
use std::time::Instant;

use futures_util::{StreamExt, stream};
use reqwest::header::HeaderMap;
use serde::Deserialize;
use serde_json::Value;
use switchyard_protocol::{
    AttemptOutcome, AttemptUsage, CallUsageContext, LlmResponseChunk, LlmResponseStream,
    LlmResponseStreamEvent, Usage, UsageObserver,
};
use switchyard_translation::{
    UsageAccumulator, WireFormat, extract_system_one_usage, is_final_usage_event,
    stops_stream_at_event,
};

pub(crate) fn header_cost(headers: &HeaderMap) -> Option<f64> {
    headers
        .get("x-litellm-response-cost")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|cost| cost.is_finite() && *cost >= 0.0)
}

#[derive(Clone, Copy)]
pub(crate) enum UsageFormat {
    Model(WireFormat),
    SystemOne,
}

/// Reports one dispatched attempt once, even when the caller drops the future or stream.
pub(crate) struct AttemptUsageGuard {
    pending: Option<(UsageObserver, AttemptUsage)>,
    started: Instant,
    usage: UsageAccumulator,
    format: UsageFormat,
    partial_body: Vec<u8>,
    chat_usage_is_latest: bool,
}

impl AttemptUsageGuard {
    pub(crate) fn dispatched(context: CallUsageContext, retry: bool, format: UsageFormat) -> Self {
        let (observer, mut record) = context.into_attempt();
        record.retry = retry;
        Self {
            pending: Some((observer, record)),
            started: Instant::now(),
            usage: UsageAccumulator::default(),
            format,
            partial_body: Vec::new(),
            chat_usage_is_latest: false,
        }
    }

    pub(crate) fn capture_response(&mut self, response: &reqwest::Response) {
        if let Some((_, record)) = &mut self.pending {
            record.status_code = Some(response.status().as_u16());
        }
        if let Some(cost) = header_cost(response.headers()) {
            self.usage.observe_usage(Usage {
                provider_cost: Some(cost),
                ..Usage::default()
            });
        }
    }

    pub(crate) fn provider_cost(&self) -> Option<f64> {
        self.usage.usage().provider_cost
    }

    // A complete JSON value may arrive before the HTTP body fails or the caller cancels.
    fn parse_body(&mut self, complete: bool) -> serde_json::Result<Value> {
        let mut decoder = serde_json::Deserializer::from_slice(&self.partial_body);
        let body = Value::deserialize(&mut decoder)?;
        let observed = match self.format {
            UsageFormat::Model(format) => self.usage.observe(&body, format),
            UsageFormat::SystemOne => {
                let usage = extract_system_one_usage(&body);
                let observed = usage != Usage::default();
                self.usage.observe_usage(usage);
                observed
            }
        };
        decoder.end()?;
        if complete && let Some((_, record)) = &mut self.pending {
            record.usage_final = observed;
        }
        Ok(body)
    }

    pub(crate) fn observe_event(&mut self, event: &LlmResponseStreamEvent) {
        let Some((_, record)) = &mut self.pending else {
            return;
        };
        let UsageFormat::Model(format) = self.format else {
            return;
        };
        let preserved = event.preservation();
        if let Some(frame) = preserved {
            let raw = frame.raw();
            let observed = self.usage.observe(raw, format);
            if format == WireFormat::OpenAiChat {
                // A charge or prompt count cannot confirm how much the latest choice generated.
                if raw["choices"].as_array().is_some_and(|c| !c.is_empty()) {
                    self.chat_usage_is_latest = false;
                    record.usage_final = false;
                }
                if raw["usage"]["completion_tokens"].is_u64() {
                    self.chat_usage_is_latest = true;
                    record.usage_final = is_final_usage_event(raw, format);
                }
            } else {
                record.usage_final |= observed && is_final_usage_event(raw, format);
            }
        }
        for chunk in event.normalized() {
            match chunk {
                LlmResponseChunk::Usage(usage)
                    if preserved.is_none() && *usage != Usage::default() =>
                {
                    self.usage.observe_usage(usage.clone());
                    record.usage_final |= format != WireFormat::OpenAiChat;
                }
                LlmResponseChunk::DecodeError { .. } | LlmResponseChunk::StreamError { .. } => {
                    record.outcome = AttemptOutcome::Error;
                }
                _ => {}
            }
        }
        if preserved.is_some_and(stops_stream_at_event) {
            self.finish(AttemptOutcome::Success);
        }
    }

    pub(crate) fn observe_stream(mut self, mut chunks: LlmResponseStream) -> LlmResponseStream {
        if self.pending.is_none() {
            return chunks;
        }
        // The client already checked the first event for a retry or a context overflow.
        // A deadline can still replace that event with an error before the caller polls.
        let mut prefetched = true;
        stream::poll_fn(move |cx| {
            let item = ready!(chunks.poll_next_unpin(cx));
            match &item {
                Some(Ok(_)) if prefetched => prefetched = false,
                Some(Ok(event)) => self.observe_event(event),
                Some(Err(_)) => self.finish(AttemptOutcome::Error),
                None => self.finish(AttemptOutcome::Success),
            }
            Poll::Ready(item)
        })
        .boxed()
    }

    pub(crate) fn finish_ok(&mut self, ok: bool) {
        self.finish(if ok {
            AttemptOutcome::Success
        } else {
            AttemptOutcome::Error
        });
    }

    pub(crate) fn finish(&mut self, outcome: AttemptOutcome) {
        let Some((observer, mut record)) = self.pending.take() else {
            return;
        };
        if !self.partial_body.is_empty() {
            let _ = self.parse_body(false);
        }
        // An in-band error takes precedence over EOF or cancellation.
        if record.outcome != AttemptOutcome::Error {
            record.outcome = outcome;
        }
        if record.outcome == AttemptOutcome::Success && self.chat_usage_is_latest {
            record.usage_final = true;
        }
        let usage = std::mem::take(&mut self.usage).into_usage();
        record.usage = (usage != Usage::default()).then_some(usage);
        record.duration_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        observer(record);
    }
}

impl Drop for AttemptUsageGuard {
    fn drop(&mut self) {
        self.finish(AttemptOutcome::Cancelled);
    }
}

/// Stores response chunks in `AttemptUsageGuard` so failed reads still report partial usage.
pub(crate) async fn read_response_body(
    mut response: reqwest::Response,
    guard: Option<&mut AttemptUsageGuard>,
) -> reqwest::Result<(Vec<u8>, Option<serde_json::Result<Value>>)> {
    let Some(guard) = guard else {
        return Ok((response.bytes().await?.into(), None));
    };
    while let Some(chunk) = response.chunk().await? {
        guard.partial_body.extend_from_slice(&chunk);
    }
    let json = guard.parse_body(true);
    Ok((std::mem::take(&mut guard.partial_body), Some(json)))
}
