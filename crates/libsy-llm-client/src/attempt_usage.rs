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
    context: Option<CallUsageContext>,
    record: Option<AttemptUsage>,
    started: Instant,
    has_body_usage: bool,
    raw_usage: UsageAccumulator,
    chat_usage_is_latest: bool,
}

impl AttemptUsageGuard {
    /// Starts reporting after the HTTP request has been built and before dispatch.
    pub(crate) fn new(context: Option<CallUsageContext>) -> Self {
        let record = context.as_ref().map(CallUsageContext::attempt);
        Self {
            context,
            record,
            started: Instant::now(),
            has_body_usage: false,
            raw_usage: UsageAccumulator::default(),
            chat_usage_is_latest: false,
        }
    }

    /// Whether this attempt has an active observer.
    pub(crate) fn is_enabled(&self) -> bool {
        self.record.is_some()
    }

    /// Records the HTTP status once response headers arrive.
    pub(crate) fn set_status(&mut self, status: u16) {
        if let Some(record) = &mut self.record {
            record.status_code = Some(status);
        }
    }

    /// Uses a gateway's charge only until a response body supplies its own cost.
    pub(crate) fn capture_headers(&mut self, headers: &HeaderMap) {
        if !self.is_enabled() {
            return;
        }
        let cost = headers
            .get("x-litellm-response-cost")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<f64>().ok())
            .filter(|cost| cost.is_finite() && *cost >= 0.0);
        if let Some(cost) = cost
            && let Some(record) = &mut self.record
        {
            record
                .usage
                .get_or_insert_with(Usage::default)
                .provider_cost = Some(cost);
        }
    }

    /// Merges cumulative snapshots without adding already observed token counts.
    pub(crate) fn observe_usage(&mut self, usage: &Usage, usage_final: bool) {
        if !self.is_enabled() || *usage == Usage::default() {
            return;
        }
        self.has_body_usage = true;
        if let Some(record) = &mut self.record {
            let current = record.usage.get_or_insert_with(Usage::default);
            current.input_tokens = usage.input_tokens.or(current.input_tokens);
            current.output_tokens = usage.output_tokens.or(current.output_tokens);
            current.total_tokens = usage.total_tokens.or(current.total_tokens);
            current.reasoning_tokens = usage.reasoning_tokens.or(current.reasoning_tokens);
            if let Some(cost) = usage
                .provider_cost
                .filter(|cost| cost.is_finite() && *cost >= 0.0)
            {
                current.provider_cost = Some(cost);
            }
            if let Some(details) = &usage.cost_details
                && let Some(cost) = details.upstream_inference_cost
            {
                current.set_upstream_inference_cost(cost);
            }
            if let Some(cache) = &usage.cache {
                let current = current.cache.get_or_insert_with(Default::default);
                if cache.cached_input_tokens.is_some() {
                    current.cached_input_tokens = cache.cached_input_tokens;
                }
                if cache.cache_creation_input_tokens.is_some() {
                    current.cache_creation_input_tokens = cache.cache_creation_input_tokens;
                }
                if cache.cache_creation_1h_input_tokens.is_some() {
                    current.cache_creation_1h_input_tokens = cache.cache_creation_1h_input_tokens;
                }
            }
            record.usage_final |= usage_final;
        }
    }

    /// Keeps provider-specific snapshot normalization in the translation layer.
    pub(crate) fn observe_raw_usage(
        &mut self,
        body: &serde_json::Value,
        format: WireFormat,
        usage_final: bool,
    ) -> bool {
        if !self.is_enabled() || !self.raw_usage.observe(body, format) {
            return false;
        }
        let usage = self.raw_usage.usage().clone();
        self.observe_usage(&usage, usage_final);
        if let Some(current) = self
            .record
            .as_mut()
            .and_then(|record| record.usage.as_mut())
        {
            current.total_tokens = usage.total_tokens;
        }
        true
    }

    /// Captures raw usage before semantic failures can stop stream consumption.
    pub(crate) fn observe_event(
        &mut self,
        event: &LlmResponseStreamEvent,
        format: WireFormat,
    ) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let usage_final = event
            .preservation()
            .map_or(format != WireFormat::OpenAiChat, |preserved| {
                is_final_usage_event(preserved.raw(), format)
            });
        if let Some(preserved) = event.preservation() {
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
        let mut failed = false;
        for chunk in event.normalized() {
            match chunk {
                LlmResponseChunk::Usage(usage) if event.preservation().is_none() => {
                    self.observe_usage(usage, usage_final);
                }
                LlmResponseChunk::DecodeError { .. } | LlmResponseChunk::StreamError { .. } => {
                    failed = true;
                    self.mark_error();
                }
                _ => {}
            }
        }
        if let Some(preserved) = event.preservation()
            && STREAM_CODECS.codec(format).is_ok_and(|codec| {
                codec.stops_at_terminal_event() && codec.is_terminal_event(preserved.raw())
            })
        {
            let failed = failed
                || self
                    .record
                    .as_ref()
                    .is_some_and(|record| record.outcome == AttemptOutcome::Error);
            self.finish(if failed {
                AttemptOutcome::Error
            } else {
                AttemptOutcome::Success
            });
        }
        failed
    }

    /// A clean Chat EOF confirms the last usage snapshot when no dedicated final frame exists.
    fn finalize_body_usage(&mut self) {
        if self.has_body_usage
            && self.chat_usage_is_latest
            && let Some(record) = &mut self.record
        {
            record.usage_final = true;
        }
    }

    /// Retains an in-band provider or decoding failure if the stream is then dropped.
    fn mark_error(&mut self) {
        if let Some(record) = &mut self.record {
            record.outcome = AttemptOutcome::Error;
        }
    }

    /// Delivers the terminal record; subsequent finishes and drops are inert.
    pub(crate) fn finish(&mut self, outcome: AttemptOutcome) {
        if let Some(mut record) = self.record.take()
            && let Some(context) = &self.context
        {
            record.outcome = outcome;
            record.duration_ms = self.started.elapsed().as_secs_f64() * 1000.0;
            context.report(record);
        }
    }
}

impl Drop for AttemptUsageGuard {
    fn drop(&mut self) {
        let outcome = self
            .record
            .as_ref()
            .map(|record| record.outcome)
            .unwrap_or(AttemptOutcome::Cancelled);
        self.finish(outcome);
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
        failed: false,
    })
}

/// Owns the guard outside async generator bodies so dropping an unpolled stream reports it.
struct AttemptUsageStream {
    chunks: LlmResponseStream,
    guard: AttemptUsageGuard,
    format: WireFormat,
    failed: bool,
}

impl Stream for AttemptUsageStream {
    type Item = Result<LlmResponseStreamEvent, switchyard_protocol::LlmClientError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.chunks.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(event))) => {
                this.failed |= this.guard.observe_event(&event, this.format);
                Poll::Ready(Some(Ok(event)))
            }
            Poll::Ready(Some(Err(error))) => {
                this.failed = true;
                this.guard.finish(AttemptOutcome::Error);
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                if !this.failed && this.format == WireFormat::OpenAiChat {
                    this.guard.finalize_body_usage();
                }
                this.guard.finish(if this.failed {
                    AttemptOutcome::Error
                } else {
                    AttemptOutcome::Success
                });
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}
