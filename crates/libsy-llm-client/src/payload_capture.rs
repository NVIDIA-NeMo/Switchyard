// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit opt-in for capturing HTTP payloads in telemetry.

use std::fmt;
use std::future::Future;
use std::io::{self, Write};
use std::sync::Arc;

use serde_json::Value;
use tracing::Span;
use tracing_opentelemetry::OpenTelemetrySpanExt;

tokio::task_local! {
    static CAPTURE_ENABLED: ();
    static TRACE_CONTENT_REDACTOR: TraceContentRedactor;
}

pub(crate) type TraceContentRedactor = Arc<dyn Fn(String) -> String + Send + Sync>;

/// Enables raw HTTP body events while polling `future` on the current task.
///
/// The host must install a subscriber for `switchyard.payload` and apply its
/// own filtering, size limits, and redaction. Spawned tasks do not inherit capture.
pub async fn with_payload_capture<T>(future: impl Future<Output = T>) -> T {
    CAPTURE_ENABLED.scope((), future).await
}

pub(crate) fn record<D: fmt::Display>(phase: &'static str, body: impl FnOnce() -> D) {
    if CAPTURE_ENABLED.try_with(|_| ()).is_ok() {
        tracing::trace!(target: "switchyard.payload", phase, body = %body());
    }
}

/// Enables capture of OpenAI Responses inputs and outputs on model-call spans.
/// `redact_json` receives serialized JSON and must return valid JSON. This does not
/// enable raw payload events in logs.
pub async fn with_trace_content<T>(
    future: impl Future<Output = T>,
    redact_json: impl Fn(String) -> String + Send + Sync + 'static,
) -> T {
    TRACE_CONTENT_REDACTOR
        .scope(Arc::new(redact_json), future)
        .await
}

pub(crate) fn trace_content_redactor() -> Option<TraceContentRedactor> {
    TRACE_CONTENT_REDACTOR.try_with(Arc::clone).ok()
}

const MAX_CONTENT_BYTES: usize = 128 * 1024;

pub(crate) fn record_trace_json(
    span: &Span,
    field: &'static str,
    body: &Value,
    redact_json: &TraceContentRedactor,
) {
    if let Some(content) = bounded_json(body) {
        let content = redact_json(content);
        if content.len() <= MAX_CONTENT_BYTES {
            span.set_attribute(field, content);
            return;
        }
    }
    span.set_attribute(format!("switchyard.{field}.omitted"), "size_limit");
}

pub(crate) fn record_trace_output(span: &Span, output: &Value, redact_json: &TraceContentRedactor) {
    // Check the wire size before copying or parsing any encoded arguments.
    if bounded_json(output).is_none() {
        span.set_attribute("switchyard.output.value.omitted", "size_limit");
        return;
    }
    let mut output = output.clone();
    let Some(items) = output.as_array_mut() else {
        return;
    };
    let mut remaining = MAX_CONTENT_BYTES;
    for fields in items.iter_mut().filter_map(Value::as_object_mut) {
        if fields.get("type").and_then(Value::as_str) != Some("function_call") {
            continue;
        }
        if let Some(Value::String(arguments)) = fields.remove("arguments")
            && let Ok(Value::Object(arguments)) = serde_json::from_str(&arguments)
        {
            // Canonicalize inner escapes before applying the host's JSON redactor.
            let safe = redact_json(Value::Object(arguments).to_string());
            let Some(left) = remaining.checked_sub(safe.len()) else {
                span.set_attribute("switchyard.output.value.omitted", "size_limit");
                return;
            };
            remaining = left;
            if matches!(serde_json::from_str(&safe), Ok(Value::Object(_))) {
                fields.insert("arguments".into(), Value::String(safe));
            }
        }
    }
    record_trace_json(span, "output.value", &output, redact_json);
}

fn bounded_json(body: &Value) -> Option<String> {
    let mut content = BoundedJson(Vec::new());
    serde_json::to_writer(&mut content, body).ok()?;
    Some(String::from_utf8(content.0).expect("JSON is UTF-8"))
}

// Keep exported attributes bounded and avoid storing partial, invalid JSON.
struct BoundedJson(Vec<u8>);

impl Write for BoundedJson {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > MAX_CONTENT_BYTES - self.0.len() {
            return Err(io::Error::other("trace content size limit exceeded"));
        }
        self.0.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use parking_lot::Mutex;
    use tracing::field::Field;
    use tracing::instrument::WithSubscriber;
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::{Context, SubscriberExt};

    use super::*;

    struct Recorder(Arc<Mutex<Vec<String>>>);

    impl<S: tracing::Subscriber> Layer<S> for Recorder {
        fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
            event.record(&mut |field: &Field, value: &dyn fmt::Debug| {
                if field.name() == "body" {
                    self.0.lock().push(format!("{value:?}"));
                }
            });
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn capture_requires_opt_in_and_does_not_leak_between_tasks_or_after_cancellation() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(Recorder(Arc::clone(&events)));
        async {
            record("request", || -> &str {
                panic!("disabled capture must not evaluate the body")
            });
            tokio::join!(
                with_payload_capture(async {
                    tokio::spawn(
                        async {
                            record("request", || "spawned");
                        }
                        .with_current_subscriber(),
                    )
                    .await
                    .unwrap();
                    tokio::task::yield_now().await;
                    record("request", || "enabled");
                }),
                async {
                    tokio::task::yield_now().await;
                    record("request", || "other-task");
                },
            );
            let mut pending = Box::pin(with_payload_capture(std::future::pending::<()>()));
            assert!(futures::poll!(&mut pending).is_pending());
            drop(pending);
            record("response", || "after-cancellation");
        }
        .with_subscriber(subscriber)
        .await;
        assert_eq!(*events.lock(), ["enabled"]);
    }
}
