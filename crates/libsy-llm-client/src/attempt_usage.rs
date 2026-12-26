// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tracks one dispatched provider attempt through response decoding and stream drop.

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Instant;

use futures_util::Stream;
use reqwest::header::HeaderMap;
use serde::Deserialize;
use serde_json::Value;
use switchyard_protocol::{
    AttemptOutcome, AttemptUsage, CallUsageContext, LlmResponseChunk, LlmResponseStream,
    LlmResponseStreamEvent, Usage,
};
use switchyard_translation::{
    UsageAccumulator, WireFormat, extract_system_one_usage, is_final_usage_event,
    is_terminal_stream_event,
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

/// Reports a dispatched attempt exactly once, including when its owner is dropped.
pub(crate) struct AttemptUsageGuard {
    pending: Option<PendingAttempt>,
    started: Instant,
    usage: UsageAccumulator,
    format: UsageFormat,
    partial_body: Vec<u8>,
    chat_usage_is_latest: bool,
}

struct PendingAttempt {
    context: CallUsageContext,
    record: AttemptUsage,
}

impl AttemptUsageGuard {
    /// Starts reporting after the HTTP request has been built and before dispatch.
    pub(crate) fn dispatched(context: CallUsageContext, retry: bool, format: UsageFormat) -> Self {
        let mut record = context.attempt();
        record.retry = retry;
        Self {
            pending: Some(PendingAttempt { context, record }),
            started: Instant::now(),
            usage: UsageAccumulator::default(),
            format,
            partial_body: Vec::new(),
            chat_usage_is_latest: false,
        }
    }

    pub(crate) fn capture_response(&mut self, response: &reqwest::Response) {
        if let Some(PendingAttempt { record, .. }) = &mut self.pending {
            record.status_code = Some(response.status().as_u16());
            // Later snapshots replace this charge only if the body reports a valid cost.
            if let Some(cost) = header_cost(response.headers()) {
                self.usage.observe_usage(Usage {
                    provider_cost: Some(cost),
                    ..Usage::default()
                });
            }
        }
    }

    pub(crate) fn provider_cost(&self) -> Option<f64> {
        self.usage.usage().provider_cost
    }

    // A provider can send a complete JSON object before the HTTP body fails.
    // Keep that evidence, but only mark it final after both JSON and HTTP EOF.
    fn parse_body(&mut self, complete: bool) -> serde_json::Result<Value> {
        let mut decoder = serde_json::Deserializer::from_slice(&self.partial_body);
        let body = Value::deserialize(&mut decoder)?;
        let end = decoder.end();
        let observed = match self.format {
            UsageFormat::Model(format) => self.usage.observe(&body, format),
            UsageFormat::SystemOne => {
                let usage = extract_system_one_usage(&body);
                let observed = usage != Usage::default();
                self.usage.observe_usage(usage);
                observed
            }
        };
        if let Some(PendingAttempt { record, .. }) = &mut self.pending {
            record.usage_final = complete && end.is_ok() && observed;
        }
        end.map(|()| body)
    }

    /// Captures raw usage before semantic failures can stop stream consumption.
    pub(crate) fn observe_event(&mut self, event: &LlmResponseStreamEvent, format: WireFormat) {
        let Some(PendingAttempt { record, .. }) = &mut self.pending else {
            return;
        };
        let preserved = event.preservation();
        if let Some(preserved) = preserved {
            let observed = self.usage.observe(preserved.raw(), format);
            record.usage_final |= observed && is_final_usage_event(preserved.raw(), format);
            if format == WireFormat::OpenAiChat {
                if observed {
                    self.chat_usage_is_latest = true;
                } else if preserved
                    .raw()
                    .get("choices")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|choices| !choices.is_empty())
                {
                    self.chat_usage_is_latest = false;
                }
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
        if preserved.is_some_and(is_terminal_stream_event) {
            self.finish(AttemptOutcome::Success);
        }
    }

    /// A clean Chat EOF confirms the last usage snapshot when no dedicated final frame exists.
    fn finalize_body_usage(&mut self) {
        if self.chat_usage_is_latest
            && let Some(PendingAttempt { record, .. }) = &mut self.pending
            && record.outcome != AttemptOutcome::Error
        {
            record.usage_final = true;
        }
    }

    /// Delivers the terminal record; subsequent finishes and drops are inert.
    pub(crate) fn finish(&mut self, outcome: AttemptOutcome) {
        if !self.partial_body.is_empty() {
            let _ = self.parse_body(false);
            self.partial_body.clear();
        }
        if let Some(PendingAttempt {
            context,
            mut record,
        }) = self.pending.take()
        {
            if record.outcome != AttemptOutcome::Error {
                record.outcome = outcome;
            }
            let usage = std::mem::take(&mut self.usage).into_usage();
            record.usage = (usage != Usage::default()).then_some(usage);
            record.duration_ms = self.started.elapsed().as_secs_f64() * 1000.0;
            context.report(record);
        }
    }
}

impl Drop for AttemptUsageGuard {
    fn drop(&mut self) {
        self.finish(AttemptOutcome::Cancelled);
    }
}

/// A failed read or a deadline leaves the bytes with the guard. On EOF the caller
/// can reuse the parsed JSON or decode the original bytes with a strict schema.
pub(crate) async fn read_response_body<T>(
    mut response: reqwest::Response,
    guard: Option<&mut AttemptUsageGuard>,
    decode: impl FnOnce(&[u8], Option<serde_json::Result<Value>>) -> T,
) -> reqwest::Result<T> {
    let Some(guard) = guard else {
        return Ok(decode(&response.bytes().await?, None));
    };
    while let Some(chunk) = response.chunk().await? {
        guard.partial_body.extend_from_slice(&chunk);
    }
    let json = guard.parse_body(true);
    let body = std::mem::take(&mut guard.partial_body);
    Ok(decode(&body, Some(json)))
}

/// Keeps reporting alive even when the returned stream has never been polled.
pub(crate) fn observe_attempt_stream(
    chunks: LlmResponseStream,
    guard: AttemptUsageGuard,
    format: WireFormat,
) -> LlmResponseStream {
    if guard.pending.is_none() {
        return chunks;
    }
    Box::pin(AttemptUsageStream {
        chunks,
        guard,
        format,
        prefetched: true,
    })
}

/// Owns the guard outside async generator bodies so dropping an unpolled stream reports it.
struct AttemptUsageStream {
    chunks: LlmResponseStream,
    guard: AttemptUsageGuard,
    format: WireFormat,
    // prepare_response_stream already observed the first event before returning the stream.
    prefetched: bool,
}

impl Stream for AttemptUsageStream {
    type Item = Result<LlmResponseStreamEvent, switchyard_protocol::LlmClientError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.chunks.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(event))) => {
                if !std::mem::take(&mut this.prefetched) {
                    this.guard.observe_event(&event, this.format);
                }
                Poll::Ready(Some(Ok(event)))
            }
            Poll::Ready(Some(Err(error))) => {
                this.guard.finish(AttemptOutcome::Error);
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                if this.format == WireFormat::OpenAiChat {
                    this.guard.finalize_body_usage();
                }
                this.guard.finish(AttemptOutcome::Success);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}
