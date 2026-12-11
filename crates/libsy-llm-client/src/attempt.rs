// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accounting retained until an HTTP attempt's response is consumed or abandoned.

use std::pin::Pin;
use std::sync::LazyLock;
use std::task::{Context, Poll};

use futures::Stream;
use http::HeaderMap;
use switchyard_protocol::{
    LlmClientError, LlmResponseChunk, LlmResponseStream, LlmResponseStreamEvent, ModelId, Usage,
    WireFormat,
};
use tracing::Span;

use crate::accounting::{Guard, Outcome, Unit};
use switchyard_translation::StreamCodecRegistry;

pub(crate) struct AttemptGuard {
    span: Span,
    leaf: Option<Guard>,
    usage: Usage,
    final_usage: bool,
}

impl AttemptGuard {
    pub(crate) fn new(
        target: &ModelId,
        model: &ModelId,
        format: WireFormat,
        ordinal: u64,
        max_attempts: u64,
        logical_id: Option<&str>,
    ) -> Self {
        let span = tracing::debug_span!(target: "libsy", "libsy.upstream_attempt",
            model = %target, wire_format = %format, attempt = ordinal, max_attempts, retry = ordinal > 1,
            openinference.span.kind = "CHAIN", outcome = tracing::field::Empty, status_code = tracing::field::Empty,
            will_retry = tracing::field::Empty, retry_delay_ms = tracing::field::Empty);
        let leaf = logical_id.and_then(|id| {
            Guard::issue(
                Unit::CompletionAttempt,
                target,
                model,
                Some(id.to_owned()),
                Some(ordinal),
            )
        });
        Self {
            span,
            leaf,
            usage: Usage::default(),
            final_usage: false,
        }
    }
    pub(crate) fn enabled(&self) -> bool {
        self.leaf.is_some()
    }

    pub(crate) fn span(&self) -> &Span {
        &self.span
    }

    pub(crate) fn headers(&mut self, headers: &HeaderMap) {
        if let Some(cost) = headers
            .get("x-litellm-response-cost")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<f64>().ok())
            .filter(|value| value.is_finite() && *value >= 0.0)
        {
            self.usage.provider_cost = Some(cost);
        }
    }

    pub(crate) fn record_usage(&mut self, usage: &Usage, final_report: bool) {
        macro_rules! update {
            ($($field:ident),+ $(,)?) => {$(if usage.$field.is_some() { self.usage.$field = usage.$field; })+};
        }
        update!(input_tokens, output_tokens, total_tokens, reasoning_tokens);
        if let Some(cache) = &usage.cache {
            let target = self.usage.cache.get_or_insert_with(Default::default);
            if cache.cached_input_tokens.is_some() {
                target.cached_input_tokens = cache.cached_input_tokens;
            }
            if cache.cache_creation_input_tokens.is_some() {
                target.cache_creation_input_tokens = cache.cache_creation_input_tokens;
            }
            if cache.cache_creation_1h_input_tokens.is_some() {
                target.cache_creation_1h_input_tokens = cache.cache_creation_1h_input_tokens;
            }
        }
        if let Some(cost) = usage
            .provider_cost
            .filter(|value| value.is_finite() && *value >= 0.0)
        {
            self.usage.provider_cost = Some(cost);
        }
        if let Some(cost) = usage.upstream_inference_cost() {
            self.usage.set_upstream_inference_cost(cost);
        }
        self.final_usage |= final_report;
    }

    pub(crate) fn response(&mut self, body: &serde_json::Value, format: WireFormat) {
        if self.leaf.is_some() {
            self.record_usage(&switchyard_translation::response_usage(body, format), true);
        }
    }
    pub(crate) fn error(&mut self) {
        self.finish(Outcome::Error);
    }
    pub(crate) fn success(&mut self) {
        self.finish(Outcome::Success);
    }
    fn finish(&mut self, outcome: Outcome) {
        self.span.record(
            "outcome",
            match outcome {
                Outcome::Error => "error",
                Outcome::Success => "ok",
                Outcome::Cancelled => "cancelled",
            },
        );
        if let Some(mut leaf) = self.leaf.take() {
            leaf.record.outcome = Some(outcome);
            leaf.record.usage_final = self.final_usage;
            if self.usage != Usage::default() {
                leaf.record.usage = Some(std::mem::take(&mut self.usage));
            }
        }
    }
    fn observe(&mut self, item: &Result<LlmResponseStreamEvent, LlmClientError>) -> bool {
        let Ok(event) = item else {
            self.finish(Outcome::Error);
            return true;
        };
        static CODECS: LazyLock<StreamCodecRegistry> =
            LazyLock::new(StreamCodecRegistry::with_builtins);
        let terminal = event.preservation().is_some_and(|raw| {
            if raw.source().as_str() == WireFormat::AnthropicMessages.as_str()
                && raw.raw()["type"].as_str() == Some("message_start")
                && let Some(message) = raw.raw().get("message")
            {
                let mut usage =
                    switchyard_translation::response_usage(message, WireFormat::AnthropicMessages);
                // Output can grow in later deltas, so a total derived at start would go stale.
                usage.total_tokens = None;
                self.record_usage(&usage, false);
            }
            CODECS.codec(raw.source().clone()).is_ok_and(|codec| {
                codec.stops_at_terminal_event() && codec.is_terminal_event(raw.raw())
            })
        });
        for chunk in event.normalized() {
            if let LlmResponseChunk::Usage(usage) = chunk {
                self.record_usage(usage, terminal);
            }
        }
        if event.normalized().iter().any(|chunk| {
            matches!(
                chunk,
                LlmResponseChunk::StreamError { .. } | LlmResponseChunk::DecodeError { .. }
            )
        }) {
            self.finish(Outcome::Error);
            return true;
        }
        if terminal {
            self.final_usage = true;
            self.success();
        }
        terminal
    }
    pub(crate) fn wrap(mut self, stream: LlmResponseStream) -> LlmResponseStream {
        if !self.enabled() {
            self.success();
            return stream;
        }
        Box::pin(AttemptStream {
            inner: stream,
            guard: Some(self),
            dispatch: tracing::dispatcher::get_default(Clone::clone),
        })
    }
}

impl Drop for AttemptGuard {
    fn drop(&mut self) {
        if self.leaf.is_some() {
            self.finish(Outcome::Cancelled);
        }
    }
}
struct AttemptStream {
    inner: LlmResponseStream,
    guard: Option<AttemptGuard>,
    dispatch: tracing::Dispatch,
}

impl Stream for AttemptStream {
    type Item = Result<LlmResponseStreamEvent, LlmClientError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let Self {
            inner,
            guard,
            dispatch,
        } = self.get_mut();
        tracing::dispatcher::with_default(dispatch, || match inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(item)) => {
                if guard.as_mut().is_some_and(|guard| guard.observe(&item)) {
                    guard.take();
                }
                Poll::Ready(Some(item))
            }
            Poll::Ready(None) => {
                if let Some(mut guard) = guard.take() {
                    guard.final_usage = true;
                    guard.success();
                }
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        })
    }
}

impl Drop for AttemptStream {
    fn drop(&mut self) {
        let Self {
            inner,
            guard,
            dispatch,
        } = self;
        // Registry parent references can close recursively when the last child
        // drops. Keep that close on the subscriber that owns the response.
        tracing::dispatcher::with_default(dispatch, || {
            drop(guard.take());
            drop(std::mem::replace(inner, Box::pin(futures::stream::empty())));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accounting;
    use parking_lot::Mutex;
    use std::sync::Arc;

    #[tokio::test]
    async fn conflicting_terminal_snapshot_retains_usage_on_error() {
        use switchyard_translation::{StreamTranslationState, TranslationEngine};

        let records = Arc::new(Mutex::new(Vec::new()));
        let captured = records.clone();
        accounting::observe(Arc::new(move |record| captured.lock().push(record.clone())), async {
            let format = WireFormat::OpenAiResponses;
            let mut guard = AttemptGuard::new(&"alias".into(), &"model".into(), format, 1, 1, Some("call"));
            let engine = TranslationEngine::default();
            let mut state = StreamTranslationState::new(format, format);
            for frame in [
                serde_json::json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"hello"}),
                serde_json::json!({"type":"response.completed","response":{"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"goodbye"}]}],"usage":{"input_tokens":11,"output_tokens":3}}}),
            ] {
                let event = engine.decode_stream_event(&mut state, format, frame).unwrap();
                guard.observe(&Ok(event));
            }
        }).await;
        let records = records.lock();
        assert_eq!(records.len(), 2);
        assert_eq!(records[1].outcome, Some(Outcome::Error));
        assert_eq!(records[1].usage.as_ref().unwrap().total_tokens, Some(14));
        assert!(records[1].usage_final);
    }

    #[tokio::test]
    async fn dropping_anthropic_stream_after_start_retains_partial_usage() {
        use futures::StreamExt;
        use switchyard_translation::{StreamTranslationState, TranslationEngine};

        let records = Arc::new(Mutex::new(Vec::new()));
        let captured = records.clone();
        accounting::observe(Arc::new(move |record| captured.lock().push(record.clone())), async {
            let format = WireFormat::AnthropicMessages;
            let frame = serde_json::json!({"type":"message_start","message":{"usage":{
                "input_tokens":5,"cache_read_input_tokens":7,"cache_creation_input_tokens":2,"output_tokens":0
            }}});
            let event = TranslationEngine::default().decode_stream_event(
                &mut StreamTranslationState::new(format, format), format, frame
            ).unwrap();
            let guard = AttemptGuard::new(&"alias".into(), &"model".into(), format, 1, 1, Some("call"));
            let mut stream = guard.wrap(Box::pin(futures::stream::iter([Ok(event)])));
            stream.next().await.unwrap().unwrap();
        }).await;
        let records = records.lock();
        assert_eq!(records.len(), 2);
        assert_eq!(records[1].outcome, Some(Outcome::Cancelled));
        assert!(!records[1].usage_final);
        let usage = records[1].usage.as_ref().unwrap();
        assert_eq!(usage.input_tokens, Some(5));
        assert_eq!(usage.cached_input_tokens(), Some(7));
        assert_eq!(usage.cache_creation_input_tokens(), Some(2));
        assert_eq!(usage.output_tokens, Some(0));
    }

    #[tokio::test]
    async fn dropping_stream_preserves_partial_usage_and_provider_zero() {
        let records = Arc::new(Mutex::new(Vec::new()));
        let captured = records.clone();
        let stream = accounting::observe(
            Arc::new(move |record| captured.lock().push(record.clone())),
            async {
                let mut guard = AttemptGuard::new(
                    &"alias".into(),
                    &"model".into(),
                    WireFormat::OpenAiChat,
                    1,
                    1,
                    Some("call"),
                );
                guard.record_usage(
                    &Usage {
                        input_tokens: Some(5),
                        output_tokens: Some(2),
                        provider_cost: Some(0.0),
                        ..Usage::default()
                    },
                    false,
                );
                guard.wrap(Box::pin(futures::stream::pending()))
            },
        )
        .await;
        drop(stream);
        let records = records.lock();
        assert_eq!(records.len(), 2);
        assert_eq!(records[1].outcome, Some(Outcome::Cancelled));
        assert_eq!(records[1].usage.as_ref().unwrap().provider_cost, Some(0.0));
        assert!(!records[1].usage_final);
    }
}
