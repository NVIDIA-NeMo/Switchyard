// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tracks usage and outcome for one dispatched HTTP attempt.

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
        let Some(PendingAttempt { record, .. }) = &mut self.pending else {
            return;
        };
        record.status_code = Some(response.status().as_u16());
        if let Some(cost) = header_cost(response.headers()) {
            self.usage.observe_usage(Usage {
                provider_cost: Some(cost),
                ..Usage::default()
            });
        }
    }

    // Parses whatever JSON arrived and marks usage final only at a clean HTTP EOF.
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

    pub(crate) fn observe_event(&mut self, event: &LlmResponseStreamEvent, format: WireFormat) {
        let Some(PendingAttempt { record, .. }) = &mut self.pending else {
            return;
        };
        let preserved = event.preservation();
        if let Some(raw) = preserved.map(|frame| frame.raw()) {
            let observed = self.usage.observe(raw, format);
            record.usage_final |= observed && is_final_usage_event(raw, format);
            // Some OpenAI-compatible streams report usage on a non-empty choices chunk instead of
            // a trailing empty-choices chunk, so promote that usage to final only if no later
            // choices arrive before EOF.
            if format == WireFormat::OpenAiChat
                && (observed || raw["choices"].as_array().is_some_and(|c| !c.is_empty()))
            {
                self.chat_usage_is_latest = observed;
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

    pub(crate) fn finish_ok(&mut self, ok: bool) {
        self.finish(if ok {
            AttemptOutcome::Success
        } else {
            AttemptOutcome::Error
        });
    }

    pub(crate) fn finish(&mut self, outcome: AttemptOutcome) {
        if !self.partial_body.is_empty() {
            let _ = self.parse_body(false);
            self.partial_body.clear();
        }
        let Some(PendingAttempt {
            context,
            mut record,
        }) = self.pending.take()
        else {
            return;
        };
        // Preserve an earlier DecodeError or StreamError so stream EOF or Drop cannot downgrade it
        // to Success or Cancelled.
        if record.outcome != AttemptOutcome::Error {
            record.outcome = outcome;
        }
        let usage = std::mem::take(&mut self.usage).into_usage();
        record.usage = (usage != Usage::default()).then_some(usage);
        record.duration_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        context.report(record);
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

/// Wraps a response stream so dropping it before completion still reports the attempt.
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

struct AttemptUsageStream {
    chunks: LlmResponseStream,
    guard: AttemptUsageGuard,
    format: WireFormat,
    // prepare_response_stream already observed the first event.
    prefetched: bool,
}

impl Stream for AttemptUsageStream {
    type Item = Result<LlmResponseStreamEvent, switchyard_protocol::LlmClientError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let poll = this.chunks.as_mut().poll_next(cx);
        match &poll {
            Poll::Ready(Some(Ok(event))) if !std::mem::take(&mut this.prefetched) => {
                this.guard.observe_event(event, this.format);
            }
            Poll::Ready(Some(Err(_))) => this.guard.finish(AttemptOutcome::Error),
            Poll::Ready(None) => {
                if this.guard.chat_usage_is_latest
                    && let Some(PendingAttempt { record, .. }) = &mut this.guard.pending
                {
                    record.usage_final |= record.outcome != AttemptOutcome::Error;
                }
                this.guard.finish(AttemptOutcome::Success);
            }
            _ => {}
        }
        poll
    }
}
