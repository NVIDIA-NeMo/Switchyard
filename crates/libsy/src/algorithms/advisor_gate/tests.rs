// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behavior tests for the advisor review gate.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use switchyard_protocol::{ResponseOutput, ToolCall, ToolResult, completion_text};

use futures::StreamExt;
use switchyard_protocol::{
    AggLlmResponse, LlmClientError, LlmResponse, LlmResponseChunk, LlmResponseStreamEvent, ModelId,
    Response, StopReason,
};

use super::transcript::{NO_TEXT_PLACEHOLDER, TRUNCATION_MARKER, middle_drop};
use super::*;
use crate::core::testing::{Serve, reply, serve_decision, test_drive_with_models};
use crate::{Call, RuntimeModels};

const EXECUTOR: &str = "executor";
const ADVISOR: &str = "advisor";
const EXECUTOR_FALLBACK: &str = "executor-fallback";
const ADVISOR_FALLBACK: &str = "advisor-fallback";

fn target(name: &str) -> ModelId {
    ModelId::new(name)
}

fn gate(config: AdvisorGateConfig) -> Arc<dyn Algorithm> {
    Arc::new(AdvisorGate::new(config).expect("test config is valid"))
}

fn runtime_models() -> HashMap<Category, Vec<ModelId>> {
    [
        (Category::Efficient, vec![target(EXECUTOR)]),
        (Category::Judge, vec![target(ADVISOR)]),
    ]
    .into()
}

async fn test_drive(
    algorithm: Arc<dyn Algorithm>,
    request: Request,
    serve: impl Serve,
) -> Result<(ModelId, Response)> {
    test_drive_with_models(algorithm, request, runtime_models(), serve).await
}

fn request(messages: Vec<Message>) -> Request {
    Request {
        llm_request: LlmRequest {
            model: Some("gated".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: None,
    }
}

fn task_request() -> Request {
    request(vec![Message::text(Role::User, "build X")])
}

fn with_bench_header(mut request: Request, id: &str) -> Request {
    let mut headers = http::HeaderMap::new();
    headers.insert(BENCH_SESSION_HEADER, id.parse().expect("header value"));
    let mut metadata = request.metadata.unwrap_or_default();
    metadata.http_headers = Some(headers);
    request.metadata = Some(metadata);
    request
}

fn with_session_id(mut request: Request, id: &str) -> Request {
    let mut metadata = request.metadata.unwrap_or_default();
    metadata.session_id = Some(id.to_string());
    request.metadata = Some(metadata);
    request
}

fn tool_call_turn() -> Response {
    Response {
        llm_response: LlmResponse::Agg(AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall(ToolCall {
                    id: "t1".to_string(),
                    name: "bash".to_string(),
                    arguments: serde_json::json!({}),
                })],
                url_citations: Vec::new(),
                stop_reason: None,
            }],
            ..AggLlmResponse::default()
        }),
        metadata: None,
        upstream_headers: http::HeaderMap::new(),
    }
}

fn tool_use_stop_turn() -> Response {
    Response {
        llm_response: LlmResponse::Agg(AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content: vec![ContentBlock::Text {
                    text: "calling a tool".to_string(),
                }],
                url_citations: Vec::new(),
                stop_reason: Some(StopReason::ToolUse),
            }],
            ..AggLlmResponse::default()
        }),
        metadata: None,
        upstream_headers: http::HeaderMap::new(),
    }
}

fn reasoning_only_turn() -> Response {
    Response {
        llm_response: LlmResponse::Agg(AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content: vec![ContentBlock::Reasoning {
                    text: "thinking about it".to_string(),
                    signature: None,
                    details: Vec::new(),
                }],
                url_citations: Vec::new(),
                stop_reason: None,
            }],
            ..AggLlmResponse::default()
        }),
        metadata: None,
        upstream_headers: http::HeaderMap::new(),
    }
}

fn empty_turn() -> Response {
    Response {
        llm_response: LlmResponse::Agg(AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content: Vec::new(),
                url_citations: Vec::new(),
                stop_reason: None,
            }],
            ..AggLlmResponse::default()
        }),
        metadata: None,
        upstream_headers: http::HeaderMap::new(),
    }
}

fn streamed(events: Vec<LlmResponseStreamEvent>) -> Response {
    Response {
        llm_response: LlmResponse::Stream(Box::pin(futures::stream::iter(
            events.into_iter().map(Ok),
        ))),
        metadata: None,
        upstream_headers: http::HeaderMap::new(),
    }
}

fn text_stream_events(text: &str) -> Vec<LlmResponseStreamEvent> {
    vec![
        LlmResponseStreamEvent::preserved(
            "anthropic_messages",
            serde_json::json!({"type": "message_start"}),
            vec![LlmResponseChunk::MessageStart {
                id: Some("m1".to_string()),
                model: Some("exec-upstream".to_string()),
            }],
        ),
        LlmResponseStreamEvent::preserved(
            "anthropic_messages",
            serde_json::json!({"type": "content_block_delta", "text": text}),
            vec![LlmResponseChunk::TextDelta {
                index: 0,
                text: text.to_string(),
            }],
        ),
        LlmResponseStreamEvent::preserved(
            "anthropic_messages",
            serde_json::json!({"type": "message_stop"}),
            vec![LlmResponseChunk::MessageStop {
                reason: Some("end_turn".to_string()),
            }],
        ),
    ]
}

/// Serve that answers the advisor with a fixed verdict and the executor
/// from a per-call script, recording every call.
struct Script {
    calls: Arc<parking_lot::Mutex<Vec<(String, Request)>>>,
    executor_calls: Arc<AtomicUsize>,
}

impl Script {
    fn new() -> Self {
        Self {
            calls: Arc::new(parking_lot::Mutex::new(Vec::new())),
            executor_calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn models(&self) -> Vec<String> {
        self.calls
            .lock()
            .iter()
            .map(|(model, _)| model.clone())
            .collect()
    }

    fn advisor_consults(&self) -> usize {
        self.calls
            .lock()
            .iter()
            .filter(|(model, _)| model == ADVISOR)
            .count()
    }

    fn call(&self, index: usize) -> Request {
        self.calls.lock()[index].1.clone()
    }

    /// Serve executor turns from `executor` (indexed per executor call)
    /// and advisor consults with `verdict`.
    fn serve(
        &self,
        verdict: &str,
        executor: impl Fn(usize) -> Response + Send + Sync + 'static,
    ) -> impl Fn(
        ModelId,
        Request,
    ) -> futures::future::BoxFuture<
        'static,
        std::result::Result<Response, LlmClientError>,
    > + Send
    + Sync
    + 'static {
        let calls = Arc::clone(&self.calls);
        let executor_calls = Arc::clone(&self.executor_calls);
        let verdict = verdict.to_string();
        let executor = Arc::new(executor);
        move |model: ModelId, request: Request| {
            let calls = Arc::clone(&calls);
            let executor_calls = Arc::clone(&executor_calls);
            let verdict = verdict.clone();
            let executor = Arc::clone(&executor);
            Box::pin(async move {
                let model = model.to_string();
                calls.lock().push((model.clone(), request));
                if model == ADVISOR {
                    Ok(reply(verdict))
                } else {
                    let index = executor_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(executor(index))
                }
            })
        }
    }
}

async fn agg_of(response: Response) -> AggLlmResponse {
    response
        .llm_response
        .into_agg()
        .await
        .expect("test response aggregates")
}

// ── Gate behavior ───────────────────────────────────────────────────────

#[tokio::test]
async fn tool_call_turn_replays_without_review() {
    for turn in [tool_call_turn(), tool_use_stop_turn()] {
        let script = Script::new();
        let gate = gate(AdvisorGateConfig::default());
        let serve = script.serve("APPROVE", {
            let turn = parking_lot::Mutex::new(Some(turn));
            move |_| turn.lock().take().expect("one executor call")
        });
        let (_, response) = test_drive(gate, task_request(), serve)
            .await
            .expect("routes");
        assert_eq!(script.models(), vec![EXECUTOR.to_string()]);
        assert!(has_tool_use(&agg_of(response).await));
    }
}

#[tokio::test]
async fn approved_terminal_turn_returns_buffered_body() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let serve = script.serve("APPROVE", |_| {
        let mut response = reply("all done");
        response.upstream_headers.insert(
            "x-upstream-trace",
            "trace-123".parse().expect("valid test header"),
        );
        response
    });
    let (selected_model, response) = test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    assert_eq!(
        script.models(),
        vec![EXECUTOR.to_string(), ADVISOR.to_string()]
    );
    assert_eq!(
        response
            .upstream_headers
            .get("x-upstream-trace")
            .and_then(|value| value.to_str().ok()),
        Some("trace-123")
    );
    assert_eq!(completion_text(&agg_of(response).await), "all done");
    assert_eq!(selected_model, EXECUTOR);
}

#[tokio::test]
async fn calls_preserve_candidates_and_attribute_the_serving_executor() {
    let gate = gate(AdvisorGateConfig::default());
    let models = RuntimeModels::new(
        [
            (
                Category::Efficient,
                vec![target(EXECUTOR), target(EXECUTOR_FALLBACK)],
            ),
            (
                Category::Judge,
                vec![target(ADVISOR), target(ADVISOR_FALLBACK)],
            ),
        ]
        .into(),
    );
    let calls = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let observed = Arc::clone(&calls);
    let outcome = crate::drive(gate, task_request(), Arc::new(models), move |call| {
        let observed = Arc::clone(&observed);
        async move {
            let call = match call {
                Call::Model(call) => *call,
                Call::Decision(call) => return serve_decision(*call).await,
            };
            let candidates = call.models.clone();
            observed.lock().push(candidates.clone());
            let (text, served) = if candidates[0] == target(EXECUTOR) {
                ("all done", target(EXECUTOR_FALLBACK))
            } else {
                ("APPROVE", target(ADVISOR_FALLBACK))
            };
            let mut response = reply(text);
            response.set_served_model(&served);
            call.respond(std::future::ready(Ok(response))).await
        }
    })
    .await
    .expect("routes");

    assert_eq!(
        *calls.lock(),
        vec![
            vec![target(EXECUTOR), target(EXECUTOR_FALLBACK)],
            vec![target(ADVISOR), target(ADVISOR_FALLBACK)],
        ]
    );
    assert_eq!(
        outcome.selected_model_id().expect("selected model"),
        &target(EXECUTOR_FALLBACK)
    );
    assert_eq!(
        outcome.request.model_id().as_deref(),
        Some(EXECUTOR_FALLBACK)
    );
}

#[tokio::test]
async fn redo_appends_echo_and_feedback_then_reinvokes() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let serve = script.serve("REDO: run the tests", |index| {
        if index == 0 {
            reply("first attempt")
        } else {
            reply("continued")
        }
    });
    let (_, response) = test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    assert_eq!(
        script.models(),
        vec![
            EXECUTOR.to_string(),
            ADVISOR.to_string(),
            EXECUTOR.to_string()
        ]
    );
    assert_eq!(completion_text(&agg_of(response).await), "continued");
    let redo = script.call(2);
    let messages = &redo.llm_request.messages;
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[1].role, Role::Assistant);
    assert_eq!(
        messages[1].text_content("\n").as_deref(),
        Some("first attempt")
    );
    assert_eq!(messages[2].role, Role::User);
    let feedback = messages[2].text_content("\n").expect("feedback text");
    assert!(feedback.starts_with(REDO_FEEDBACK_PREFIX));
    assert!(feedback.ends_with("run the tests"));
    assert!(redo.llm_request.preservation.requests.is_empty());
}

#[tokio::test]
async fn redo_feedback_defers_to_the_requested_deliverable() {
    // A REDO on a plan-only request must not read as authorization to start
    // implementing: the default prefix scopes "keep working" to whatever the
    // original request asked for.
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let serve = script.serve("REDO: the rollout step is missing", |index| {
        if index == 0 {
            reply("plan: 1. ship it")
        } else {
            reply("plan: 1. stage it 2. ship it")
        }
    });
    test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    let redo = script.call(2);
    let feedback = redo.llm_request.messages[2]
        .text_content("\n")
        .expect("feedback text");
    assert!(feedback.contains("does NOT yet satisfy the original request"));
    assert!(feedback.contains("revise the plan if a plan was requested"));
    // The old unconditional completion claim must be gone.
    assert!(!feedback.contains("the task is NOT yet complete"));
}

#[tokio::test]
async fn over_cap_consult_flags_truncation_to_the_reviewer() {
    // When the serialized conversation exceeds `transcript_max_chars`, the
    // transcript carries the truncation marker AND the reviewer contract
    // must describe it — the advisor may not treat absent middle evidence
    // as evidence of absence.
    let script = Script::new();
    let gate = gate(AdvisorGateConfig {
        transcript_max_chars: 256,
        ..AdvisorGateConfig::default()
    });
    let serve = script.serve("APPROVE", |_| reply("done"));
    let long_task = format!("build X. context: {}", "y".repeat(2_000));
    test_drive(
        gate,
        request(vec![Message::text(Role::User, long_task)]),
        serve,
    )
    .await
    .expect("routes");
    let consult = script.call(1);
    let transcript = consult.llm_request.messages[0]
        .text_content("\n")
        .expect("transcript text");
    assert!(transcript.contains(TRUNCATION_MARKER.trim()));
    let contract: String = consult.llm_request.instructions[0]
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert!(contract.contains("truncated in the middle"));
    assert!(contract.contains(TRUNCATION_MARKER.trim()));
}

#[tokio::test]
async fn budget_consumed_once_per_scope() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let serve = script.serve("APPROVE", |_| reply("done"));
    test_drive(Arc::clone(&gate), task_request(), serve)
        .await
        .expect("first run");
    let serve = script.serve("APPROVE", |_| reply("done again"));
    let (_, response) = test_drive(gate, task_request(), serve)
        .await
        .expect("second run");
    // Headerless requests share the instance scope: exactly one consult.
    assert_eq!(script.advisor_consults(), 1);
    assert_eq!(completion_text(&agg_of(response).await), "done again");
}

#[tokio::test]
async fn budget_keyed_by_bench_header_not_conversation() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    for turn in ["build X", "now build Y", "and Z"] {
        let serve = script.serve("APPROVE", |_| reply("done"));
        let request = with_bench_header(request(vec![Message::text(Role::User, turn)]), "eval-1");
        test_drive(Arc::clone(&gate), request, serve)
            .await
            .expect("routes");
    }
    assert_eq!(script.advisor_consults(), 1);
}

#[tokio::test]
async fn scope_precedence_header_over_session_id() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    // Same bench header, different host session ids: one scope.
    for session in ["s1", "s2"] {
        let serve = script.serve("APPROVE", |_| reply("done"));
        let request = with_bench_header(with_session_id(task_request(), session), "eval-1");
        test_drive(Arc::clone(&gate), request, serve)
            .await
            .expect("routes");
    }
    assert_eq!(script.advisor_consults(), 1);
    // Distinct session ids without the header: distinct scopes.
    for session in ["s3", "s4"] {
        let serve = script.serve("APPROVE", |_| reply("done"));
        test_drive(
            Arc::clone(&gate),
            with_session_id(task_request(), session),
            serve,
        )
        .await
        .expect("routes");
    }
    assert_eq!(script.advisor_consults(), 3);
}

#[tokio::test]
async fn max_reviews_two_reviews_then_passthrough() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig {
        max_reviews: 2,
        ..AdvisorGateConfig::default()
    });
    for _ in 0..3 {
        let serve = script.serve("APPROVE", |_| reply("done"));
        test_drive(Arc::clone(&gate), task_request(), serve)
            .await
            .expect("routes");
    }
    assert_eq!(script.advisor_consults(), 2);
}

#[tokio::test]
async fn exhausted_scope_passes_live_stream_through() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let serve = script.serve("APPROVE", |_| reply("done"));
    test_drive(Arc::clone(&gate), task_request(), serve)
        .await
        .expect("spends budget");
    // Post-budget turns pass through as the live stream, events verbatim.
    let events = text_stream_events("streamed continuation");
    let expected = serde_json::to_value(&events).expect("events serialize");
    let serve = script.serve("APPROVE", {
        let events = parking_lot::Mutex::new(Some(events));
        move |_| streamed(events.lock().take().expect("one executor call"))
    });
    let (_, response) = test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    let LlmResponse::Stream(stream) = response.llm_response else {
        panic!("expected a live stream");
    };
    let replayed: Vec<LlmResponseStreamEvent> = stream
        .map(|item| item.expect("stream item"))
        .collect()
        .await;
    assert_eq!(
        serde_json::to_value(&replayed).expect("serialize"),
        expected
    );
    assert_eq!(script.advisor_consults(), 1);
}

// ── Failure paths ───────────────────────────────────────────────────────

fn failing_advisor(
    script: &Script,
    executor_reply: &'static str,
) -> impl Fn(
    ModelId,
    Request,
) -> futures::future::BoxFuture<'static, std::result::Result<Response, LlmClientError>>
+ Send
+ Sync
+ 'static {
    let calls = Arc::clone(&script.calls);
    move |model: ModelId, request: Request| {
        let calls = Arc::clone(&calls);
        Box::pin(async move {
            let model = model.to_string();
            calls.lock().push((model.clone(), request));
            if model == ADVISOR {
                Err(LlmClientError::General("advisor down".to_string()))
            } else {
                Ok(reply(executor_reply))
            }
        })
    }
}

#[tokio::test]
async fn fail_open_returns_turn_refunds_and_caps_failures() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    // Three failed consults: each returns the turn and refunds the budget.
    for _ in 0..3 {
        let (_, response) = test_drive(
            Arc::clone(&gate),
            task_request(),
            failing_advisor(&script, "done"),
        )
        .await
        .expect("fail-open run");
        assert_eq!(completion_text(&agg_of(response).await), "done");
    }
    assert_eq!(script.advisor_consults(), 3);
    // The failure cap now stops consulting entirely.
    test_drive(
        Arc::clone(&gate),
        task_request(),
        failing_advisor(&script, "done"),
    )
    .await
    .expect("passthrough run");
    assert_eq!(script.advisor_consults(), 3);
    // A recovered advisor is never consulted again in this scope.
    let serve = script.serve("APPROVE", |_| reply("done"));
    test_drive(gate, task_request(), serve)
        .await
        .expect("still passthrough");
    assert_eq!(script.advisor_consults(), 3);
}

#[tokio::test]
async fn fail_closed_propagates_refunds_and_counts() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig {
        fail_open: false,
        ..AdvisorGateConfig::default()
    });
    let serve = failing_advisor(&script, "done");
    // Preserve the host error policy instead of the fake client's forced recovery.
    let run = || {
        crate::drive(
            Arc::clone(&gate),
            task_request(),
            Arc::new(runtime_models().into()),
            |call| async {
                let call = match call {
                    Call::Model(call) => *call,
                    Call::Decision(call) => return serve_decision(*call).await,
                };
                let model = call.models[0].clone();
                let response = serve
                    .serve(model.clone(), call.request.clone())
                    .await
                    .map_err(|source| LibsyError::client_call(model, source));
                call.respond(std::future::ready(response)).await
            },
        )
    };
    for _ in 0..3 {
        let error = run().await.err().expect("advisor failure");
        // Wrapped as an algorithm failure so the host renders a 5xx, not
        // the advisor's own (possibly context-window-shaped) client error.
        assert!(matches!(error, LibsyError::AlgorithmError { .. }));
        assert!(error.to_string().contains("advisor consult failed"));
        assert!(!error.to_string().contains("advisor down"));
    }
    assert_eq!(script.advisor_consults(), 3);
    // The failure cap bounds fail-closed too: the scope stops consulting
    // and the executor turn flows again.
    let outcome = run().await.expect("post-cap passthrough");
    assert_eq!(script.advisor_consults(), 3);
    assert_eq!(outcome.selected_model_ids, vec![target(EXECUTOR)]);
    assert!(outcome.response.is_none());
}

/// Collects everything the `fmt` subscriber renders, so assertions can run
/// against the final log sink rather than a field mid-pipeline.
#[derive(Clone, Default)]
struct LogCapture(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for LogCapture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn fail_open_logs_redact_the_upstream_error_body() {
    // A target name unique to this test keys the captured warn line and audit
    // record to this drive: the process-wide capture also sees parallel
    // advisor-gate tests' events.
    const ADVISOR_TARGET: &str = "advisor-redaction-probe";
    const MARKER: &str = "SECRET-UPSTREAM-QUOTE-the-user-prompt";
    let gate = gate(AdvisorGateConfig::default());
    let models: HashMap<Category, Vec<ModelId>> = [
        (Category::Efficient, vec![target(EXECUTOR)]),
        (Category::Judge, vec![target(ADVISOR_TARGET)]),
    ]
    .into();
    let serve = move |model: ModelId, _request: Request| {
        Box::pin(async move {
            let model = model.to_string();
            if model == ADVISOR_TARGET {
                // UpstreamHttp's Display interpolates the raw body, which is
                // exactly the content that must not reach a sink.
                Err(LlmClientError::UpstreamHttp {
                    status: http::StatusCode::INTERNAL_SERVER_ERROR,
                    body: format!("{MARKER}: validation failed"),
                    headers: Box::default(),
                })
            } else {
                Ok(reply("done"))
            }
        })
    };

    // Installed as the process default so the capture sees events from every
    // thread the drive touches: the suite runs tests in parallel, and a
    // thread-local default does not cover them all.
    let capture = LogCapture::default();
    let writer = capture.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing_subscriber::filter::LevelFilter::INFO)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::set_global_default(subscriber).expect("unused global subscriber");

    let (_, response) = test_drive_with_models(gate, task_request(), models, serve)
        .await
        .expect("fail-open run");
    assert_eq!(completion_text(&agg_of(response).await), "done");

    let logs = String::from_utf8(capture.0.lock().unwrap().clone()).expect("logs are utf-8");
    assert!(
        !logs.contains(MARKER),
        "the upstream error body reached a log sink: {logs}"
    );
    // Only this drive's decision target names the redacted summary, so its
    // presence proves this drive's warn rendered with the safe summary.
    let summary = r#"client call to target "advisor-redaction-probe" failed: upstream HTTP 500"#;
    assert!(logs.contains(summary), "{logs}");
    // The audit record still renders, keyed to this drive's target, with the
    // redacted summary rather than the body.
    let audit = logs
        .lines()
        .find(|line| line.contains("advisor_review=") && line.contains(ADVISOR_TARGET));
    assert!(audit.is_some(), "{logs}");
}

#[tokio::test]
async fn unparseable_verdict_refunds_and_approves() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let serve = script.serve("I cannot approve this — REDO: run the tests", |_| {
        reply("done")
    });
    let (_, response) = test_drive(Arc::clone(&gate), task_request(), serve)
        .await
        .expect("unparseable run");
    assert_eq!(completion_text(&agg_of(response).await), "done");
    // The refunded budget admits another review.
    let serve = script.serve("APPROVE", |_| reply("done"));
    test_drive(gate, task_request(), serve)
        .await
        .expect("second run");
    assert_eq!(script.advisor_consults(), 2);
}

#[tokio::test]
async fn context_window_error_propagates() {
    let gate = gate(AdvisorGateConfig::default());
    let serve = |_model: ModelId, _request: Request| async move {
        Err(LlmClientError::ContextWindowExceeded {
            model: "exec-upstream".into(),
            message: "prompt is too long".to_string(),
        })
    };
    let error = match test_drive(gate, task_request(), serve).await {
        Err(error) => error,
        Ok(_) => panic!("context-window error propagates"),
    };
    assert!(matches!(
        error,
        LibsyError::ClientCall {
            source: LlmClientError::ContextWindowExceeded { .. },
            ..
        }
    ));
}

#[tokio::test]
async fn mid_stream_error_propagates_while_buffering() {
    let gate = gate(AdvisorGateConfig::default());
    let serve = |_model: ModelId, _request: Request| async move {
        Ok(streamed(vec![
            LlmResponseStreamEvent::new(vec![LlmResponseChunk::TextDelta {
                index: 0,
                text: "partial".to_string(),
            }]),
            LlmResponseStreamEvent::new(vec![LlmResponseChunk::StreamError {
                message: "upstream reset".to_string(),
            }]),
        ]))
    };
    let error = match test_drive(gate, task_request(), serve).await {
        Err(error) => error,
        Ok(_) => panic!("mid-stream error propagates"),
    };
    match error {
        LibsyError::ClientCall {
            source: LlmClientError::UpstreamHttp { status, .. },
            ..
        } => assert_eq!(status, http::StatusCode::BAD_GATEWAY),
        other => panic!("mid-stream error surfaced as {other:?}"),
    }
}

// ── Streaming ───────────────────────────────────────────────────────────

#[tokio::test]
async fn streamed_approval_replays_preserved_events_verbatim() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let events = text_stream_events("the answer");
    let expected = serde_json::to_value(&events).expect("events serialize");
    let serve = script.serve("APPROVE", {
        let events = parking_lot::Mutex::new(Some(events));
        move |_| streamed(events.lock().take().expect("one executor call"))
    });
    let (_, response) = test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    assert_eq!(script.advisor_consults(), 1);
    let LlmResponse::Stream(stream) = response.llm_response else {
        panic!("expected replayed stream");
    };
    let replayed: Vec<LlmResponseStreamEvent> = stream
        .map(|item| item.expect("stream item"))
        .collect()
        .await;
    assert_eq!(
        serde_json::to_value(&replayed).expect("serialize"),
        expected
    );
}

#[tokio::test]
async fn streamed_tool_call_turn_replays_without_review() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let events = vec![LlmResponseStreamEvent::new(vec![
        LlmResponseChunk::ToolCallDelta {
            index: 0,
            id: Some("t1".to_string()),
            name: Some("bash".to_string()),
            arguments_delta: Some("{}".to_string()),
        },
    ])];
    let serve = script.serve("APPROVE", {
        let events = parking_lot::Mutex::new(Some(events));
        move |_| streamed(events.lock().take().expect("one executor call"))
    });
    test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    assert_eq!(script.models(), vec![EXECUTOR.to_string()]);
}

// ── Triggers ────────────────────────────────────────────────────────────

fn pattern_config() -> AdvisorGateConfig {
    AdvisorGateConfig {
        gate_trigger: GateTrigger::Pattern(r#"task_complete["\s>:]*true"#.to_string()),
        ..AdvisorGateConfig::default()
    }
}

#[tokio::test]
async fn pattern_trigger_gates_matching_text_only() {
    let script = Script::new();
    let gate = gate(pattern_config());
    // Non-matching turns pass through without a consult.
    let serve = script.serve("APPROVE", |_| reply("still working"));
    test_drive(Arc::clone(&gate), task_request(), serve)
        .await
        .expect("routes");
    assert_eq!(script.advisor_consults(), 0);
    // The declared completion gates.
    let serve = script.serve("APPROVE", |_| reply("task_complete: true"));
    test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    assert_eq!(script.advisor_consults(), 1);
}

#[tokio::test]
async fn pattern_trigger_matches_on_tool_call_turns() {
    // The pattern trigger reads text only; tool use does not exempt a turn.
    let script = Script::new();
    let gate = gate(pattern_config());
    let turn = Response {
        llm_response: LlmResponse::Agg(AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::Text {
                        text: "task_complete: true".to_string(),
                    },
                    ContentBlock::ToolCall(ToolCall {
                        id: "t1".to_string(),
                        name: "bash".to_string(),
                        arguments: serde_json::json!({}),
                    }),
                ],
                url_citations: Vec::new(),
                stop_reason: Some(StopReason::ToolUse),
            }],
            ..AggLlmResponse::default()
        }),
        metadata: None,
        upstream_headers: http::HeaderMap::new(),
    };
    let serve = script.serve("APPROVE", {
        let turn = parking_lot::Mutex::new(Some(turn));
        move |_| turn.lock().take().expect("one executor call")
    });
    test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    assert_eq!(script.advisor_consults(), 1);
}

#[tokio::test]
async fn min_tool_results_defers_gate() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig {
        gate_min_tool_results: 1,
        ..AdvisorGateConfig::default()
    });
    // Terminal turn before any tool result: passes through unreviewed.
    let serve = script.serve("APPROVE", |_| reply("plan: do X"));
    test_drive(Arc::clone(&gate), task_request(), serve)
        .await
        .expect("routes");
    assert_eq!(script.advisor_consults(), 0);
    // Once the conversation carries a tool result, the gate fires.
    let with_result = request(vec![
        Message::text(Role::User, "build X"),
        Message::new(
            Role::User,
            vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: "t1".to_string(),
                content: vec![ContentBlock::Text {
                    text: "ok".to_string(),
                }],
                is_error: None,
            })],
        ),
    ]);
    let serve = script.serve("APPROVE", |_| reply("done"));
    test_drive(gate, with_result, serve).await.expect("routes");
    assert_eq!(script.advisor_consults(), 1);
}

#[tokio::test]
async fn min_tool_results_counts_batched_result_blocks() {
    // Anthropic batches several tool_result blocks into one user message;
    // the guard counts blocks, not messages.
    let script = Script::new();
    let gate = gate(AdvisorGateConfig {
        gate_min_tool_results: 2,
        ..AdvisorGateConfig::default()
    });
    let tool_result = |id: &str| {
        ContentBlock::ToolResult(ToolResult {
            tool_call_id: id.to_string(),
            content: vec![ContentBlock::Text {
                text: "ok".to_string(),
            }],
            is_error: None,
        })
    };
    let batched = request(vec![
        Message::text(Role::User, "build X"),
        Message::new(Role::User, vec![tool_result("t1"), tool_result("t2")]),
    ]);
    let serve = script.serve("APPROVE", |_| reply("done"));
    test_drive(gate, batched, serve).await.expect("routes");
    assert_eq!(script.advisor_consults(), 1);
}

#[tokio::test]
async fn stall_checkpoint_reviews_mid_task_once() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig {
        gate_stall_turns: 2,
        max_reviews: 2,
        ..AdvisorGateConfig::default()
    });
    let grinding = || {
        request(vec![
            Message::text(Role::User, "build X"),
            Message::text(Role::Assistant, "step 1"),
            Message::text(Role::Assistant, "step 2"),
        ])
    };
    // A tool-call turn is not terminal, but the stall checkpoint reviews it.
    let serve = script.serve("APPROVE", {
        let turn = parking_lot::Mutex::new(Some(tool_call_turn()));
        move |_| turn.lock().take().expect("one executor call")
    });
    test_drive(Arc::clone(&gate), grinding(), serve)
        .await
        .expect("routes");
    assert_eq!(script.advisor_consults(), 1);
    // The latch keeps the same conversation from stalling twice.
    let serve = script.serve("APPROVE", {
        let turn = parking_lot::Mutex::new(Some(tool_call_turn()));
        move |_| turn.lock().take().expect("one executor call")
    });
    test_drive(gate, grinding(), serve).await.expect("routes");
    assert_eq!(script.advisor_consults(), 1);
}

/// Serve that answers the executor with a tool-call turn — keeping the
/// terminal trigger quiet so only the stall checkpoint can fire — and the
/// advisor with `verdict` (`Err` = advisor down), recording every call.
fn stalled_serve(
    script: &Script,
    verdict: std::result::Result<&'static str, ()>,
) -> impl Fn(
    ModelId,
    Request,
) -> futures::future::BoxFuture<'static, std::result::Result<Response, LlmClientError>>
+ Send
+ Sync
+ 'static {
    let calls = Arc::clone(&script.calls);
    move |model: ModelId, request: Request| {
        let calls = Arc::clone(&calls);
        Box::pin(async move {
            let model = model.to_string();
            calls.lock().push((model.clone(), request));
            if model != ADVISOR {
                Ok(tool_call_turn())
            } else if let Ok(verdict) = verdict {
                Ok(reply(verdict))
            } else {
                Err(LlmClientError::General("advisor down".to_string()))
            }
        })
    }
}

#[tokio::test]
async fn refunded_stall_review_rearms_the_checkpoint() {
    // A stall review that is refunded — unparseable verdict, fail-open error,
    // or fail-closed error — must re-arm the conversation's stall latch too;
    // otherwise every later eligible turn silently bypasses the advisor.
    let config = |fail_open| AdvisorGateConfig {
        gate_stall_turns: 1,
        max_reviews: 2,
        fail_open,
        ..AdvisorGateConfig::default()
    };
    let grinding = || {
        request(vec![
            Message::text(Role::User, "build X"),
            Message::text(Role::Assistant, "step 1"),
        ])
    };

    // Fail-open gate: an unparseable verdict, then an advisor error.
    let script = Script::new();
    let open_gate = gate(config(true));
    test_drive(
        Arc::clone(&open_gate),
        grinding(),
        stalled_serve(&script, Ok("MAYBE")),
    )
    .await
    .expect("routes");
    assert_eq!(script.advisor_consults(), 1);
    test_drive(
        Arc::clone(&open_gate),
        grinding(),
        stalled_serve(&script, Err(())),
    )
    .await
    .expect("fail-open run");
    assert_eq!(script.advisor_consults(), 2);
    // Each refund re-armed the checkpoint: the next eligible turn is reviewed.
    test_drive(
        Arc::clone(&open_gate),
        grinding(),
        stalled_serve(&script, Ok("APPROVE")),
    )
    .await
    .expect("routes");
    assert_eq!(script.advisor_consults(), 3);
    // A completed review latches the checkpoint as before.
    test_drive(open_gate, grinding(), stalled_serve(&script, Ok("APPROVE")))
        .await
        .expect("routes");
    assert_eq!(script.advisor_consults(), 3);

    // Fail-closed gate: the error propagates, and the checkpoint re-arms.
    let script = Script::new();
    let closed_gate = gate(config(false));
    let result = test_drive(
        Arc::clone(&closed_gate),
        grinding(),
        stalled_serve(&script, Err(())),
    )
    .await;
    assert!(result.is_err(), "fail-closed surfaces the advisor error");
    assert_eq!(script.advisor_consults(), 1);
    test_drive(
        closed_gate,
        grinding(),
        stalled_serve(&script, Ok("APPROVE")),
    )
    .await
    .expect("routes");
    assert_eq!(script.advisor_consults(), 2);
}

#[tokio::test]
async fn simultaneous_trigger_does_not_latch_stall() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig {
        gate_stall_turns: 1,
        max_reviews: 2,
        ..AdvisorGateConfig::default()
    });
    let conversation = || {
        request(vec![
            Message::text(Role::User, "build X"),
            Message::text(Role::Assistant, "step 1"),
        ])
    };
    // Terminal turn and stall coincide: the trigger review runs, the
    // stall does not latch.
    let serve = script.serve("APPROVE", |_| reply("done"));
    test_drive(Arc::clone(&gate), conversation(), serve)
        .await
        .expect("routes");
    assert_eq!(script.advisor_consults(), 1);
    // The unlatched stall still fires later on a tool-call turn.
    let serve = script.serve("APPROVE", {
        let turn = parking_lot::Mutex::new(Some(tool_call_turn()));
        move |_| turn.lock().take().expect("one executor call")
    });
    test_drive(gate, conversation(), serve)
        .await
        .expect("routes");
    assert_eq!(script.advisor_consults(), 2);
}

#[tokio::test]
async fn stall_counts_assistant_turns_not_messages() {
    // Three messages but one assistant turn: below the threshold, so the
    // checkpoint stays quiet — the stall clock is assistant turns, not
    // conversation length.
    let script = Script::new();
    let gate = gate(AdvisorGateConfig {
        gate_stall_turns: 2,
        ..AdvisorGateConfig::default()
    });
    let conversation = request(vec![
        Message::text(Role::User, "build X"),
        Message::text(Role::Assistant, "step 1"),
        Message::text(Role::User, "keep going"),
    ]);
    let serve = script.serve("APPROVE", {
        let turn = parking_lot::Mutex::new(Some(tool_call_turn()));
        move |_| turn.lock().take().expect("one executor call")
    });
    test_drive(gate, conversation, serve).await.expect("routes");
    assert_eq!(script.advisor_consults(), 0);
}

// ── Reasoning-only and empty turns ──────────────────────────────────────

#[tokio::test]
async fn reasoning_only_turn_reviewed_and_echoed() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let serve = script.serve("REDO: verify the output", {
        let turn = parking_lot::Mutex::new(Some(reasoning_only_turn()));
        move |index| {
            if index == 0 {
                turn.lock().take().expect("one gated turn")
            } else {
                reply("continued")
            }
        }
    });
    test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    // The consult saw the labeled reasoning as the terminal evidence.
    let consult = script.call(1);
    let transcript = consult.llm_request.messages[0]
        .text_content("\n")
        .expect("transcript text");
    assert!(transcript.contains(REASONING_TAIL_LABEL.trim_end()));
    assert!(transcript.contains("thinking about it"));
    // The REDO echo prefers the reasoning over an empty string.
    let redo = script.call(2);
    assert_eq!(
        redo.llm_request.messages[1].text_content("\n").as_deref(),
        Some("thinking about it")
    );
}

#[tokio::test]
async fn empty_turn_redo_echo_uses_placeholder() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let serve = script.serve("REDO: produce output", {
        let turn = parking_lot::Mutex::new(Some(empty_turn()));
        move |index| {
            if index == 0 {
                turn.lock().take().expect("one gated turn")
            } else {
                reply("continued")
            }
        }
    });
    test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    let redo = script.call(2);
    assert_eq!(
        redo.llm_request.messages[1].text_content("\n").as_deref(),
        Some(EMPTY_ECHO_PLACEHOLDER)
    );
}

// ── Consult request shape ───────────────────────────────────────────────

#[tokio::test]
async fn consult_request_shape() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig {
        advisor_temperature: Some(0.2),
        ..AdvisorGateConfig::default()
    });
    let serve = script.serve("APPROVE", |_| reply("done"));
    test_drive(gate, task_request(), serve)
        .await
        .expect("routes");
    let consult = script.call(1).llm_request;
    assert_eq!(consult.instructions.len(), 1);
    assert_eq!(
        consult.instructions[0].content,
        vec![ContentBlock::Text {
            text: REVIEWER_SYSTEM_PROMPT.to_string()
        }]
    );
    assert_eq!(consult.messages.len(), 1);
    assert_eq!(consult.messages[0].role, Role::User);
    assert_eq!(consult.output.max_output_tokens, Some(2048));
    assert_eq!(consult.output.response_format, None);
    assert_eq!(consult.sampling.temperature, Some(0.2));
    assert!(consult.tools.is_empty());
    assert!(!consult.stream);
    let transcript = consult.messages[0].text_content("\n").expect("transcript");
    assert!(transcript.starts_with("Conversation so far (JSON):"));
    assert!(transcript.contains("The executor's latest turn"));
    assert!(transcript.ends_with("done"));
}

#[tokio::test]
async fn consult_transcript_includes_system_instructions() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let serve = script.serve("APPROVE", |_| reply("done"));
    let mut gated = task_request();
    gated.llm_request.instructions = vec![InstructionBlock {
        role: Role::System,
        content: vec![ContentBlock::Text {
            text: "the deliverable must be a CSV".to_string(),
        }],
    }];
    test_drive(gate, gated, serve).await.expect("routes");
    // System content is normalized out of `messages`; the advisor still
    // sees it, leading the serialized transcript.
    let transcript = script.call(1).llm_request.messages[0]
        .text_content("\n")
        .expect("transcript text");
    assert!(transcript.contains("the deliverable must be a CSV"));
    let task = transcript.find("build X").expect("task present");
    let system = transcript
        .find("the deliverable must be a CSV")
        .expect("system present");
    assert!(system < task);
}

// ── Sessions ────────────────────────────────────────────────────────────

#[tokio::test]
async fn session_final_evicts_scope() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let serve = script.serve("APPROVE", |_| reply("done"));
    let mut closing = with_session_id(task_request(), "s1");
    if let Some(metadata) = closing.metadata.as_mut() {
        metadata.session_final = Some(true);
    }
    test_drive(Arc::clone(&gate), closing, serve)
        .await
        .expect("routes");
    // The evicted scope re-arms: the same session id is reviewed again.
    let serve = script.serve("APPROVE", |_| reply("done"));
    test_drive(gate, with_session_id(task_request(), "s1"), serve)
        .await
        .expect("routes");
    assert_eq!(script.advisor_consults(), 2);
}

#[tokio::test]
async fn concurrent_same_scope_requests_consult_once() {
    let script = Script::new();
    let gate = gate(AdvisorGateConfig::default());
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let calls = Arc::clone(&script.calls);
    let serve = {
        let barrier = Arc::clone(&barrier);
        move |model: ModelId, request: Request| {
            let barrier = Arc::clone(&barrier);
            let calls = Arc::clone(&calls);
            Box::pin(async move {
                let model = model.to_string();
                calls.lock().push((model.clone(), request));
                if model == ADVISOR {
                    Ok(reply("APPROVE"))
                } else {
                    // Hold both executor turns until each has generated,
                    // so both runs race for the single review slot.
                    barrier.wait().await;
                    Ok(reply("done"))
                }
            })
                as futures::future::BoxFuture<
                    'static,
                    std::result::Result<Response, LlmClientError>,
                >
        }
    };
    let (first, second) = tokio::join!(
        test_drive(Arc::clone(&gate), task_request(), serve.clone()),
        test_drive(Arc::clone(&gate), task_request(), serve)
    );
    first.expect("first run");
    second.expect("second run");
    assert_eq!(script.advisor_consults(), 1);
}

// ── Pure functions ──────────────────────────────────────────────────────

#[test]
fn verdict_parser_table() {
    let re = regex::Regex::new(VERDICT_PATTERN).expect("pattern compiles");
    let approve = |reply: &str| matches!(parse_verdict(&re, reply), Some(Verdict::Approve));
    let redo_plan = |reply: &str| match parse_verdict(&re, reply) {
        Some(Verdict::Redo { plan }) => Some(plan),
        _ => None,
    };
    assert!(approve("APPROVE"));
    assert!(approve("approve"));
    assert!(approve("  **APPROVE**"));
    assert!(approve("> approve"));
    assert!(approve("Final verdict: APPROVE"));
    assert!(approve("verdict: APPROVE"));
    assert_eq!(
        redo_plan("REDO: run the tests").as_deref(),
        Some("run the tests")
    );
    assert_eq!(redo_plan("REDO\n- fix x").as_deref(), Some("fix x"));
    assert_eq!(
        redo_plan("**Verdict:** REDO fix y").as_deref(),
        Some("fix y")
    );
    // An empty plan falls back to the whole reply.
    assert_eq!(redo_plan("REDO").as_deref(), Some("REDO"));
    // Word boundary: REDOING is not a verdict.
    assert!(parse_verdict(&re, "REDOING the work").is_none());
    // Prose-first replies are not trusted as verdicts.
    assert!(parse_verdict(&re, "I cannot approve this — REDO: run the tests").is_none());
    assert!(parse_verdict(&re, "").is_none());
}

#[test]
fn transcript_middle_drop() {
    assert_eq!(middle_drop("short".to_string(), 256), "short");
    let long: String = "a".repeat(300) + &"b".repeat(300);
    let capped = middle_drop(long, 400);
    assert_eq!(
        capped,
        format!("{}{TRUNCATION_MARKER}{}", "a".repeat(100), "b".repeat(300))
    );
    // Multi-byte characters never split.
    let unicode: String = "é".repeat(600);
    let capped = middle_drop(unicode, 400);
    assert_eq!(
        capped,
        format!("{}{TRUNCATION_MARKER}{}", "é".repeat(100), "é".repeat(300))
    );
    assert_eq!(
        middle_drop("x".to_string(), 256),
        "x",
        "under-cap text passes through"
    );
    let framed = review_transcript(&[Message::text(Role::User, "task")], None, 256);
    assert!(framed.ends_with(NO_TEXT_PLACEHOLDER));
}

#[test]
fn new_validation_errors() {
    let invalid = |config: AdvisorGateConfig, needle: &str| {
        let error = AdvisorGate::new(config).err().expect("config rejected");
        assert!(error.to_string().contains(needle), "{error}");
    };
    invalid(
        AdvisorGateConfig {
            max_reviews: 0,
            ..AdvisorGateConfig::default()
        },
        "max_reviews",
    );
    invalid(
        AdvisorGateConfig {
            advisor_max_tokens: 0,
            ..AdvisorGateConfig::default()
        },
        "advisor_max_tokens",
    );
    invalid(
        AdvisorGateConfig {
            transcript_max_chars: 255,
            ..AdvisorGateConfig::default()
        },
        "transcript_max_chars",
    );
    invalid(
        AdvisorGateConfig {
            gate_trigger: GateTrigger::Pattern(String::new()),
            ..AdvisorGateConfig::default()
        },
        "non-empty gate_trigger_pattern",
    );
    invalid(
        AdvisorGateConfig {
            gate_trigger: GateTrigger::Pattern("(unclosed".to_string()),
            ..AdvisorGateConfig::default()
        },
        "not a valid regex",
    );
}

#[tokio::test]
async fn late_failure_preserves_the_reused_budget() -> Result<()> {
    let algorithm = gate(AdvisorGateConfig {
        max_reviews: 1,
        fail_open: false,
        gate_min_tool_results: 0,
        ..AdvisorGateConfig::default()
    });
    let old_entered = Arc::new(tokio::sync::Semaphore::new(0));
    let release_old = Arc::new(tokio::sync::Semaphore::new(0));
    let advisor_calls = Arc::new(AtomicUsize::new(0));

    let make_req = |tag: &str, final_turn: bool| {
        let mut req = with_bench_header(request(vec![Message::text(Role::User, tag)]), "A");
        if let Some(meta) = req.metadata.as_mut() {
            meta.session_final = Some(final_turn);
        }
        req
    };
    let serve = || {
        let old_entered = Arc::clone(&old_entered);
        let release_old = Arc::clone(&release_old);
        let advisor_calls = Arc::clone(&advisor_calls);
        move |model: ModelId, req: Request| {
            let old_entered = Arc::clone(&old_entered);
            let release_old = Arc::clone(&release_old);
            let advisor_calls = Arc::clone(&advisor_calls);
            async move {
                if model.as_str() != ADVISOR {
                    return Ok(reply("EXECUTOR_ANSWER"));
                }
                advisor_calls.fetch_add(1, Ordering::SeqCst);
                let is_old = req
                    .llm_request
                    .messages
                    .iter()
                    .any(|m| m.text_content("\n").unwrap_or_default().contains("OLD"));
                if is_old {
                    old_entered.add_permits(1);
                    let _ = release_old.acquire().await;
                    return Err(LlmClientError::General("old review failed".to_string()));
                }
                Ok(reply("APPROVE"))
            }
        }
    };

    let old_task = tokio::spawn(test_drive(
        Arc::clone(&algorithm),
        make_req("OLD", false),
        serve(),
    ));
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), old_entered.acquire())
        .await
        .expect("old consult entered");

    // Finalize the scope while the first review is in flight, then reuse it.
    test_drive(Arc::clone(&algorithm), make_req("FINAL", true), serve()).await?;
    test_drive(Arc::clone(&algorithm), make_req("NEW", false), serve()).await?;
    assert_eq!(advisor_calls.load(Ordering::SeqCst), 2);

    // The old consult fails after the scope was reused; the new budget remains spent.
    release_old.add_permits(1);
    let old_err = old_task
        .await
        .expect("join")
        .err()
        .expect("old review fails");
    assert!(
        matches!(
            &old_err,
            LibsyError::AlgorithmError { message }
                if message.contains("advisor consult failed (fail_open = false)")
        ),
        "unexpected error: {old_err:?}"
    );

    test_drive(algorithm, make_req("AFTER", false), serve()).await?;
    assert_eq!(advisor_calls.load(Ordering::SeqCst), 2);
    Ok(())
}

#[tokio::test]
async fn failed_stall_review_releases_its_latch_after_scope_eviction() -> Result<()> {
    let algorithm = gate(AdvisorGateConfig {
        gate_stall_turns: 1,
        max_reviews: 2,
        fail_open: false,
        ..AdvisorGateConfig::default()
    });
    let old_entered = Arc::new(tokio::sync::Semaphore::new(0));
    let release_old = Arc::new(tokio::sync::Semaphore::new(0));
    let fail_first = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let advisor_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let stalled_req = |session_id: &str, session_final: bool| Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages: vec![
                Message::text(Role::User, "same opening prompt"),
                Message::text(Role::Assistant, "step 1"),
            ],
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(switchyard_protocol::Metadata {
            session_id: Some(session_id.to_string()),
            session_final: Some(session_final),
            ..switchyard_protocol::Metadata::default()
        }),
    };
    let serve = || {
        let old_entered = Arc::clone(&old_entered);
        let release_old = Arc::clone(&release_old);
        let fail_first = Arc::clone(&fail_first);
        let advisor_calls = Arc::clone(&advisor_calls);
        move |model: ModelId, _req: Request| {
            let old_entered = Arc::clone(&old_entered);
            let release_old = Arc::clone(&release_old);
            let fail_first = Arc::clone(&fail_first);
            let advisor_calls = Arc::clone(&advisor_calls);
            async move {
                if model.as_str() != ADVISOR {
                    return Ok(tool_call_turn());
                }
                advisor_calls.fetch_add(1, Ordering::SeqCst);
                if fail_first.swap(false, Ordering::SeqCst) {
                    old_entered.add_permits(1);
                    let _ = release_old.acquire().await;
                    return Err(LlmClientError::General("advisor down".to_string()));
                }
                Ok(reply("APPROVE"))
            }
        }
    };

    let first = tokio::spawn(test_drive(
        Arc::clone(&algorithm),
        stalled_req("s-evicted", false),
        serve(),
    ));
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), old_entered.acquire())
        .await
        .expect("stall consult entered");

    test_drive(
        Arc::clone(&algorithm),
        stalled_req("s-evicted", true),
        serve(),
    )
    .await?;
    release_old.add_permits(1);
    assert!(first.await.expect("join").is_err());

    test_drive(algorithm, stalled_req("s-fresh", false), serve()).await?;
    assert_eq!(advisor_calls.load(Ordering::SeqCst), 2);
    Ok(())
}

#[tokio::test]
async fn cancelled_consult_releases_instance_budget_and_stall_latch() -> Result<()> {
    let algorithm = gate(AdvisorGateConfig {
        gate_stall_turns: 1,
        max_reviews: 1,
        ..AdvisorGateConfig::default()
    });
    let entered = Arc::new(tokio::sync::Semaphore::new(0));
    let hang_first = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let advisor_calls = Arc::new(AtomicUsize::new(0));

    let unkeyed_stall = || {
        request(vec![
            Message::text(Role::User, "unkeyed task"),
            Message::text(Role::Assistant, "step 1"),
        ])
    };
    let serve = || {
        let entered = Arc::clone(&entered);
        let hang_first = Arc::clone(&hang_first);
        let advisor_calls = Arc::clone(&advisor_calls);
        move |model: ModelId, _req: Request| {
            let entered = Arc::clone(&entered);
            let hang_first = Arc::clone(&hang_first);
            let advisor_calls = Arc::clone(&advisor_calls);
            async move {
                if model.as_str() != ADVISOR {
                    return Ok(tool_call_turn());
                }
                advisor_calls.fetch_add(1, Ordering::SeqCst);
                if hang_first.swap(false, Ordering::SeqCst) {
                    entered.add_permits(1);
                    std::future::pending::<()>().await;
                }
                Ok(reply("APPROVE"))
            }
        }
    };

    let aborted = tokio::spawn(test_drive(Arc::clone(&algorithm), unkeyed_stall(), serve()));
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), entered.acquire())
        .await
        .expect("consult entered");
    aborted.abort();
    let _ = aborted.await;
    tokio::task::yield_now().await;

    test_drive(algorithm, unkeyed_stall(), serve()).await?;
    assert_eq!(advisor_calls.load(Ordering::SeqCst), 2);
    Ok(())
}

#[tokio::test]
async fn cancelled_final_request_preserves_spent_session_budget_for_retry() -> Result<()> {
    let algorithm = gate(AdvisorGateConfig {
        max_reviews: 1,
        ..AdvisorGateConfig::default()
    });
    let final_entered = Arc::new(tokio::sync::Semaphore::new(0));
    let advisor_calls = Arc::new(AtomicUsize::new(0));

    let session_turn = |prompt: &str, session_final: bool| Request {
        llm_request: LlmRequest {
            model: Some("gated".to_string()),
            messages: vec![Message::text(Role::User, prompt)],
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(switchyard_protocol::Metadata {
            session_id: Some("sess-cancel-final".to_string()),
            session_final: Some(session_final),
            ..switchyard_protocol::Metadata::default()
        }),
    };

    let serve = || {
        let final_entered = Arc::clone(&final_entered);
        let advisor_calls = Arc::clone(&advisor_calls);
        move |model: ModelId, req: Request| {
            let final_entered = Arc::clone(&final_entered);
            let advisor_calls = Arc::clone(&advisor_calls);
            async move {
                if model.as_str() == ADVISOR {
                    advisor_calls.fetch_add(1, Ordering::SeqCst);
                    return Ok(reply("APPROVE"));
                }
                let text = req.llm_request.messages[0]
                    .text_content("\n")
                    .unwrap_or_default();
                if text == "hang-final" {
                    final_entered.add_permits(1);
                    std::future::pending::<()>().await;
                }
                if text == "fail-final" {
                    return Err(switchyard_protocol::LlmClientError::UpstreamHttp {
                        status: http::StatusCode::SERVICE_UNAVAILABLE,
                        body: "unavailable".into(),
                        headers: Box::default(),
                    });
                }
                Ok(reply("done"))
            }
        }
    };

    let aborted = tokio::spawn(test_drive(
        Arc::clone(&algorithm),
        session_turn("hang-final", true),
        serve(),
    ));
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), final_entered.acquire())
        .await
        .expect("final executor entered")
        .expect("semaphore open");

    test_drive(
        Arc::clone(&algorithm),
        session_turn("ordinary-turn", false),
        serve(),
    )
    .await?;
    assert_eq!(advisor_calls.load(Ordering::SeqCst), 1);

    aborted.abort();
    let _ = aborted.await;
    tokio::task::yield_now().await;

    test_drive(
        Arc::clone(&algorithm),
        session_turn("retry-final", true),
        serve(),
    )
    .await?;
    assert_eq!(advisor_calls.load(Ordering::SeqCst), 1);

    test_drive(algorithm, session_turn("next-task", false), serve()).await?;
    assert_eq!(advisor_calls.load(Ordering::SeqCst), 2);
    Ok(())
}

#[tokio::test]
async fn failed_or_unidentifiable_final_preserves_spent_reviews() -> Result<()> {
    let algorithm = gate(AdvisorGateConfig {
        max_reviews: 2,
        ..AdvisorGateConfig::default()
    });
    let advisor_calls = Arc::new(AtomicUsize::new(0));
    let session_turn = |prompt: &str, session_final: bool| Request {
        llm_request: LlmRequest {
            model: Some("gated".to_string()),
            messages: vec![Message::text(Role::User, prompt)],
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(switchyard_protocol::Metadata {
            session_id: Some("sess-err-final".to_string()),
            session_final: Some(session_final),
            ..switchyard_protocol::Metadata::default()
        }),
    };
    let serve = || {
        let advisor_calls = Arc::clone(&advisor_calls);
        move |model: ModelId, req: Request| {
            let advisor_calls = Arc::clone(&advisor_calls);
            async move {
                if model.as_str() == ADVISOR {
                    advisor_calls.fetch_add(1, Ordering::SeqCst);
                    return Ok(reply("APPROVE"));
                }
                let text = req.llm_request.messages[0]
                    .text_content("\n")
                    .unwrap_or_default();
                if text == "fail-final" {
                    return Err(switchyard_protocol::LlmClientError::UpstreamHttp {
                        status: http::StatusCode::SERVICE_UNAVAILABLE,
                        body: "unavailable".into(),
                        headers: Box::default(),
                    });
                }
                Ok(reply("done"))
            }
        }
    };

    test_drive(
        Arc::clone(&algorithm),
        session_turn("first-turn", false),
        serve(),
    )
    .await?;
    assert_eq!(advisor_calls.load(Ordering::SeqCst), 1);

    assert!(
        test_drive(
            Arc::clone(&algorithm),
            session_turn("fail-final", true),
            serve()
        )
        .await
        .is_err()
    );

    let mut unid_child = session_turn("child-final", true);
    if let Some(meta) = &mut unid_child.metadata {
        meta.is_subagent = true;
        meta.agent_id = Some("   ".to_string());
    }
    test_drive(Arc::clone(&algorithm), unid_child, serve()).await?;
    assert_eq!(advisor_calls.load(Ordering::SeqCst), 2);

    test_drive(
        Arc::clone(&algorithm),
        session_turn("still-exhausted", false),
        serve(),
    )
    .await?;
    assert_eq!(advisor_calls.load(Ordering::SeqCst), 2);
    Ok(())
}
