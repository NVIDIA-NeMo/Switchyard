// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tracks one dispatched provider attempt through response decoding and stream drop.

use std::pin::Pin;
use std::sync::LazyLock;
use std::task::{Context, Poll};
use std::time::Instant;

use futures_util::Stream;
use reqwest::header::HeaderMap;
use switchyard_protocol::{
    AttemptOutcome, AttemptUsage, CallUsageContext, LlmResponseChunk, LlmResponseStream,
    LlmResponseStreamEvent, Usage,
};
use switchyard_translation::{
    StreamCodecRegistry, UsageAccumulator, WireFormat, is_final_usage_event,
};

static STREAM_CODECS: LazyLock<StreamCodecRegistry> =
    LazyLock::new(StreamCodecRegistry::with_builtins);

/// Reports a dispatched attempt exactly once, including when its owner is dropped.
pub(crate) struct AttemptUsageGuard {
    pending: Option<PendingAttempt>,
    started: Instant,
    usage: UsageAccumulator,
    chat_usage_is_latest: bool,
}

struct PendingAttempt {
    context: CallUsageContext,
    record: AttemptUsage,
}

impl AttemptUsageGuard {
    /// Starts reporting after the HTTP request has been built and before dispatch.
    pub(crate) fn new(context: Option<CallUsageContext>) -> Self {
        let pending = context.map(|context| PendingAttempt {
            record: context.attempt(),
            context,
        });
        Self {
            pending,
            started: Instant::now(),
            usage: UsageAccumulator::default(),
            chat_usage_is_latest: false,
        }
    }

    pub(crate) fn dispatched(context: CallUsageContext, retry: bool) -> Self {
        let mut guard = Self::new(Some(context));
        if let Some(pending) = &mut guard.pending {
            pending.record.retry = retry;
        }
        guard
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn set_status(&mut self, status: u16) {
        if let Some(PendingAttempt { record, .. }) = &mut self.pending {
            record.status_code = Some(status);
        }
    }

    /// Uses a gateway's charge only until a response body supplies its own cost.
    pub(crate) fn capture_headers(&mut self, headers: &HeaderMap) {
        let Some(PendingAttempt { record, .. }) = &mut self.pending else {
            return;
        };
        let cost = headers
            .get("x-litellm-response-cost")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<f64>().ok())
            .filter(|cost| cost.is_finite() && *cost >= 0.0);
        if let Some(cost) = cost {
            record
                .usage
                .get_or_insert_with(Usage::default)
                .provider_cost = Some(cost);
        }
    }

    /// Merges cumulative snapshots without adding already observed token counts.
    pub(crate) fn observe_usage(&mut self, usage: Usage, usage_final: bool) {
        if usage != Usage::default()
            && let Some(PendingAttempt { record, .. }) = &mut self.pending
        {
            self.usage.observe_usage(usage);
            record.usage_final |= usage_final;
        }
    }

    pub(crate) fn observe_raw_usage(
        &mut self,
        body: &serde_json::Value,
        format: WireFormat,
        usage_final: bool,
    ) -> bool {
        if !self.is_enabled() || !self.usage.observe(body, format) {
            return false;
        }
        if let Some(PendingAttempt { record, .. }) = &mut self.pending {
            record.usage_final |= usage_final;
        }
        true
    }

    /// Captures raw usage before semantic failures can stop stream consumption.
    pub(crate) fn observe_event(&mut self, event: &LlmResponseStreamEvent, format: WireFormat) {
        if !self.is_enabled() {
            return;
        }
        let preserved = event.preservation();
        let usage_final = preserved.map_or(format != WireFormat::OpenAiChat, |preserved| {
            is_final_usage_event(preserved.raw(), format)
        });
        if let Some(preserved) = preserved {
            let observed = self.observe_raw_usage(preserved.raw(), format, usage_final);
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
                LlmResponseChunk::Usage(usage) if preserved.is_none() => {
                    self.observe_usage(usage.clone(), usage_final);
                }
                LlmResponseChunk::DecodeError { .. } | LlmResponseChunk::StreamError { .. } => {
                    self.mark_error();
                }
                _ => {}
            }
        }
        if let Some(preserved) = preserved
            && STREAM_CODECS.codec(format).is_ok_and(|codec| {
                codec.stops_at_terminal_event() && codec.is_terminal_event(preserved.raw())
            })
        {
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

    /// Retains an in-band provider or decoding failure if the stream is then dropped.
    fn mark_error(&mut self) {
        if let Some(PendingAttempt { record, .. }) = &mut self.pending {
            record.outcome = AttemptOutcome::Error;
        }
    }

    /// Delivers the terminal record; subsequent finishes and drops are inert.
    pub(crate) fn finish(&mut self, outcome: AttemptOutcome) {
        if let Some(PendingAttempt {
            context,
            mut record,
        }) = self.pending.take()
        {
            if record.outcome != AttemptOutcome::Error {
                record.outcome = outcome;
            }
            let mut usage = std::mem::take(&mut self.usage).into_usage();
            usage.provider_cost = usage
                .provider_cost
                .or(record.usage.and_then(|usage| usage.provider_cost));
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

/// Keeps reporting alive even when the returned stream has never been polled.
pub(crate) fn observe_attempt_stream(
    chunks: LlmResponseStream,
    guard: AttemptUsageGuard,
    format: WireFormat,
) -> LlmResponseStream {
    if !guard.is_enabled() {
        return chunks;
    }
    Box::pin(AttemptUsageStream {
        chunks,
        guard,
        format,
    })
}

/// Owns the guard outside async generator bodies so dropping an unpolled stream reports it.
struct AttemptUsageStream {
    chunks: LlmResponseStream,
    guard: AttemptUsageGuard,
    format: WireFormat,
}

impl Stream for AttemptUsageStream {
    type Item = Result<LlmResponseStreamEvent, switchyard_protocol::LlmClientError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.chunks.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(event))) => {
                this.guard.observe_event(&event, this.format);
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
