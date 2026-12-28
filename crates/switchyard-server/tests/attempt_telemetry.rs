// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checks native attempt accounting through an actual OTLP HTTP collector.

use std::collections::HashSet;
use std::convert::Infallible;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use futures_util::StreamExt as _;
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::any_value;
use opentelemetry_proto::tonic::trace::v1::{Span, span};
use parking_lot::Mutex;
use prost::Message as _;
use serde_json::{Value, json};
use tokio::net::TcpListener;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn collect(State(spans): State<Arc<Mutex<Vec<Span>>>>, body: Bytes) -> StatusCode {
    let Ok(batch) = ExportTraceServiceRequest::decode(body) else {
        return StatusCode::BAD_REQUEST;
    };
    spans.lock().extend(
        batch
            .resource_spans
            .into_iter()
            .flat_map(|resource| resource.scope_spans)
            .flat_map(|scope| scope.spans),
    );
    StatusCode::OK
}

async fn upstream(State(answers): State<Arc<AtomicUsize>>, Json(body): Json<Value>) -> Response {
    let model = body["model"].as_str().expect("model");
    if body["stream"] == true {
        let first = json!({"id":"partial", "object":"chat.completion.chunk", "model":model,
            "choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}],
            "usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}});
        let stream = futures_util::stream::once(async move {
            Ok::<_, Infallible>(Event::default().data(first.to_string()))
        })
        .chain(futures_util::stream::pending());
        return ([("x-litellm-response-cost", "0")], Sse::new(stream)).into_response();
    }
    if model == "answer" && answers.fetch_add(1, Ordering::Relaxed) == 0 {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            [("retry-after", "0"), ("x-litellm-response-cost", "0.002")],
            Json(json!({"error":{"message":"retry this attempt"}})),
        )
            .into_response();
    }
    let (content, cost) = if model == "classifier" {
        (
            r#"{"crux":"bounded task","primary_rule":"SUP-1","capability_boundary":"supported","p_solve":0.9}"#,
            0.001,
        )
    } else {
        ("fixed answer", 0.003)
    };
    Json(json!({"id":"bounded", "object":"chat.completion", "model":model,
        "choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"cost":cost}})).into_response()
}

fn attribute<'a>(span: &'a Span, key: &str) -> Option<&'a any_value::Value> {
    span.attributes
        .iter()
        .find(|attr| attr.key == key)?
        .value
        .as_ref()?
        .value
        .as_ref()
}

fn text<'a>(span: &'a Span, key: &str) -> Option<&'a str> {
    match attribute(span, key)? {
        any_value::Value::StringValue(value) => Some(value),
        _ => None,
    }
}

fn cost(span: &Span) -> f64 {
    match attribute(span, "switchyard.cost.usd") {
        Some(any_value::Value::DoubleValue(value)) => *value,
        other => panic!("missing attempt cost: {other:?}"),
    }
}

async fn wait_for_attempts(spans: &Mutex<Vec<Span>>, expected: usize) -> TestResult<Vec<Span>> {
    Ok(tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            {
                let captured = spans.lock();
                let attempts = || {
                    captured
                        .iter()
                        .filter(|span| span.name == "switchyard.provider_attempt")
                };
                if attempts().count() == expected
                    && attempts().all(|attempt| {
                        captured.iter().any(|span| {
                            span.name == "switchyard.request"
                                && span.span_id == attempt.parent_span_id
                        })
                    })
                {
                    return captured.clone();
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await?)
}

/// Trace-only deployments report retries; enabling the durable log preserves identical spend.
#[tokio::test]
async fn native_attempt_spans_match_dispatches_and_session_spend() -> TestResult {
    let spans = Arc::new(Mutex::new(Vec::<Span>::new()));
    let answers = Arc::new(AtomicUsize::new(0));
    let collector = TcpListener::bind("127.0.0.1:0").await?;
    let collector_addr = collector.local_addr()?;
    let collector_task = tokio::spawn(
        axum::serve(
            collector,
            Router::new()
                .route("/v1/traces", post(collect))
                .with_state(spans.clone()),
        )
        .into_future(),
    );
    let peer = TcpListener::bind("127.0.0.1:0").await?;
    let peer_addr = peer.local_addr()?;
    let peer_task = tokio::spawn(
        axum::serve(
            peer,
            Router::new()
                .route("/v1/chat/completions", post(upstream))
                .with_state(answers.clone()),
        )
        .into_future(),
    );
    let directory = tempfile::tempdir()?;
    let config = directory.path().join("routes.toml");
    std::fs::write(
        &config,
        format!(
            r#"schema_version = 1
[llm_clients.peer]
format = "openai_chat"
base_url = "http://{peer_addr}/v1"
max_retries = 1
failure_cooldown_ms = 0
[targets]
classifier = {{ id = "classifier", llm_client = "peer" }}
efficient = {{ id = "answer", llm_client = "peer" }}
capable = {{ id = "unused", llm_client = "peer" }}
[routes.pick]
id = "route"
type = "llm_classifier"
classifier_target = "classifier"
weak_target = "efficient"
strong_target = "capable"
base_threshold = 0.5
[routes.stream]
id = "stream-route"
type = "passthrough"
target = "efficient"
"#
        ),
    )?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()?;
    for logging in [false, true] {
        answers.store(0, Ordering::Relaxed);
        spans.lock().clear();
        let port = std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port();
        let stderr_path = directory.path().join(format!("server-{logging}.log"));
        let stderr = std::fs::File::create(&stderr_path)?;
        let mut command = Command::new(env!("CARGO_BIN_EXE_switchyard-server"));
        command
            .args([
                "--config",
                config.to_str().expect("config path"),
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--shutdown-timeout",
                "1s",
            ])
            .env_clear()
            .env("RUST_LOG", "info")
            .env("OTEL_METRICS_EXPORTER", "none")
            .env(
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
                format!("http://{collector_addr}/v1/traces"),
            )
            .env("OTEL_BSP_SCHEDULE_DELAY", "20")
            .stdout(Stdio::null())
            .stderr(stderr);
        if logging {
            command
                .arg("--routing-log-file")
                .arg(directory.path().join("routing.jsonl"));
        }
        let mut server = Server(command.spawn()?);
        let base = format!("http://127.0.0.1:{port}");
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                assert!(
                    server.0.try_wait()?.is_none(),
                    "server exited: {}",
                    std::fs::read_to_string(&stderr_path).unwrap_or_default()
                );
                if client
                    .get(format!("{base}/health"))
                    .send()
                    .await
                    .is_ok_and(|r| r.status().is_success())
                {
                    return Ok::<_, std::io::Error>(());
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await??;
        let response = client.post(format!("{base}/v1/chat/completions"))
            .header("traceparent", "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
            .header("x-switchyard-session-id", "telemetry-test")
            .json(&json!({"model":"route","messages":[{"role":"user","content":"private prompt must stay private"}]}))
            .send().await?.error_for_status()?.json::<Value>().await?;
        assert_eq!(response["choices"][0]["message"]["content"], "fixed answer");
        let captured = wait_for_attempts(&spans, 3).await?;
        let request = captured
            .iter()
            .find(|span| span.name == "switchyard.request")
            .expect("request span");
        let attempts = captured
            .iter()
            .filter(|span| span.name == "switchyard.provider_attempt")
            .collect::<Vec<_>>();
        assert_eq!(attempts.len(), 3);
        assert_eq!(answers.load(Ordering::Relaxed), 2);
        assert_eq!(
            request.trace_id,
            [
                0x4b, 0xf9, 0x2f, 0x35, 0x77, 0xb3, 0x4d, 0xa6, 0xa3, 0xce, 0x92, 0x9d, 0x0e, 0x0e,
                0x47, 0x36
            ]
        );
        let ids = attempts
            .iter()
            .map(|span| text(span, "switchyard.attempt_id").expect("attempt id"))
            .collect::<HashSet<_>>();
        assert_eq!(ids.len(), 3);
        let request_id = text(attempts[0], "switchyard.request_id").expect("request id");
        assert!(!request_id.is_empty());
        for span in &attempts {
            assert_eq!(span.trace_id, request.trace_id);
            assert_eq!(span.parent_span_id, request.span_id);
            assert_eq!(span.kind, span::SpanKind::Internal as i32);
            assert_eq!(text(span, "switchyard.request_id"), Some(request_id));
            for key in ["switchyard.logical_call_id", "switchyard.attempt_id"] {
                assert!(text(span, key).is_some_and(|id| !id.is_empty()), "{key}");
            }
            assert_eq!(
                text(span, "switchyard.cost.source"),
                Some("provider_reported")
            );
            assert_eq!(attribute(span, "openinference.span.kind"), None);
        }
        let retry = attempts
            .iter()
            .filter(|span| text(span, "switchyard.provider_model") == Some("answer"))
            .collect::<Vec<_>>();
        assert_eq!(retry.len(), 2);
        let classifier = attempts
            .iter()
            .find(|span| text(span, "switchyard.provider_model") == Some("classifier"))
            .expect("classifier span");
        assert_eq!(text(classifier, "switchyard.call_purpose"), Some("routing"));
        assert_ne!(
            text(classifier, "switchyard.logical_call_id"),
            text(retry[0], "switchyard.logical_call_id")
        );
        assert_eq!(
            text(retry[0], "switchyard.logical_call_id"),
            text(retry[1], "switchyard.logical_call_id")
        );
        assert!(retry.iter().any(
            |span| text(span, "switchyard.attempt_outcome") == Some("error")
                && (cost(span) - 0.002).abs() < 1e-12
        ));
        assert_eq!(
            attempts
                .iter()
                .filter(|span| text(span, "switchyard.attempt_outcome") == Some("success"))
                .count(),
            2
        );
        let total = attempts.iter().map(|span| cost(span)).sum::<f64>();
        assert!((total - 0.006).abs() < 1e-12);
        assert!(!format!("{attempts:?}").contains("private prompt"));
        let mut stream = client
            .post(format!("{base}/v1/chat/completions"))
            .header(
                "traceparent",
                "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01",
            )
            .header("x-switchyard-session-id", "telemetry-test")
            .json(&json!({"model":"stream-route", "stream":true,
                "messages":[{"role":"user","content":"partial stream"}]}))
            .send()
            .await?
            .error_for_status()?;
        assert!(stream.chunk().await?.is_some());
        drop(stream);
        let captured = wait_for_attempts(&spans, 4).await?;
        let cancelled = captured
            .iter()
            .find(|span| {
                span.name == "switchyard.provider_attempt"
                    && text(span, "switchyard.attempt_outcome") == Some("cancelled")
            })
            .expect("cancelled span");
        assert_eq!(cancelled.trace_id, [0xaa; 16]);
        assert!(
            captured.iter().any(|span| span.name == "switchyard.request"
                && span.span_id == cancelled.parent_span_id)
        );
        assert_eq!(
            attribute(cancelled, "switchyard.usage_final"),
            Some(&any_value::Value::BoolValue(false))
        );
        assert_eq!(
            attribute(cancelled, "switchyard.usage.input_tokens"),
            Some(&any_value::Value::IntValue(3))
        );
        assert_eq!(cost(cancelled), 0.0);
        assert_eq!(
            text(cancelled, "switchyard.cost.source"),
            Some("provider_reported")
        );
        let session = client
            .get(format!(
                "{base}/v1/routing/session-stats?session_id=telemetry-test"
            ))
            .send()
            .await?;
        if logging {
            let session = tokio::time::timeout(Duration::from_secs(10), async {
                let mut session = session.error_for_status()?.json::<Value>().await?;
                loop {
                    if session["attempts"]["total_attempts"] == 4 {
                        return Ok::<_, reqwest::Error>(session);
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    session = client
                        .get(format!(
                            "{base}/v1/routing/session-stats?session_id=telemetry-test"
                        ))
                        .send()
                        .await?
                        .error_for_status()?
                        .json::<Value>()
                        .await?;
                }
            })
            .await??;
            assert!(
                (session["cost"]["total_usd"]
                    .as_f64()
                    .expect("session spend")
                    - total)
                    .abs()
                    < 1e-12
            );
        } else {
            assert_eq!(session.status(), StatusCode::NOT_FOUND);
        }
    }
    collector_task.abort();
    peer_task.abort();
    Ok(())
}
