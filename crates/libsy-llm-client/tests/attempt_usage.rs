// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider-attempt accounting across retries, semantic errors, and stream lifecycles.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use std::time::Duration;

use parking_lot::Mutex;

use futures_util::StreamExt;
use serde_json::{Value, json};
use switchyard_llm_client::{
    AuxiliaryOperation, Backend, HttpBackendConfig, LlmClientError, ModelConfig,
    TranslatingLlmClient,
};
use switchyard_protocol::{
    AttemptOutcome, AttemptUsage, CallPurpose, CallUsageContext, LlmResponse, Request,
    RequestUsageContext, Response, RoutedLlmClient, text_request,
};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;
type Reports = Arc<Mutex<Vec<AttemptUsage>>>;

fn context(purpose: CallPurpose) -> (CallUsageContext, Reports) {
    let reports = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&reports);
    let request = RequestUsageContext::new(Arc::new(move |usage| sink.lock().push(usage)));
    (
        request.call("route".into(), "provider".into(), purpose),
        reports,
    )
}

fn request(streaming: bool) -> Request {
    let mut llm_request = text_request(Some("route".into()), "hello");
    llm_request.stream = streaming;
    Request {
        llm_request,
        metadata: None,
        raw_request: None,
    }
}

fn config(url: String, retries: u32) -> HttpBackendConfig {
    HttpBackendConfig {
        base_url: url,
        api_key: None,
        forward_auth: false,
        extra_headers: BTreeMap::new(),
        extra_body: BTreeMap::new(),
        omit_body_fields: BTreeSet::new(),
        reasoning_effort: None,
        max_retries: retries,
        failure_cooldown: Duration::ZERO,
        timeout: None,
    }
}

fn client(backend: Backend) -> switchyard_llm_client::Result<TranslatingLlmClient> {
    TranslatingLlmClient::new(&[
        ModelConfig::new("route", backend, None).with_provider_model("provider")
    ])
}

fn chat_response(usage: Value) -> Value {
    json!({
        "id":"chat-1", "model":"provider", "choices":[{
            "index":0, "message":{"role":"assistant","content":"hello"}, "finish_reason":"stop"
        }], "usage":usage
    })
}

async fn observed(
    client: &TranslatingLlmClient,
    streaming: bool,
) -> Result<(Response, Reports), Box<dyn std::error::Error + Send + Sync>> {
    let (context, reports) = context(CallPurpose::Answer);
    let response = client
        .call_with_usage_observer(request(streaming), Some(context))
        .await?;
    Ok((response, reports))
}

fn single_report(reports: &Reports) -> AttemptUsage {
    let reports = reports.lock();
    assert_eq!(reports.len(), 1, "one terminal report per dispatch");
    reports[0].clone()
}

fn anthropic_start() -> Value {
    json!({"type":"message_start","message":{
        "id":"message-1","type":"message","role":"assistant","model":"provider","content":[],
        "usage":{"input_tokens":10,"cache_read_input_tokens":3}
    }})
}

fn chat_chunk(content: &str, usage: Value) -> Value {
    json!({"choices":[{"index":0,"delta":{"content":content},"finish_reason":null}],"usage":usage})
}

fn sse(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

async fn mount_stream(server: &MockServer, events: &[Value]) {
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .insert_header("x-litellm-response-cost", "0.4")
                .set_body_string(format!("{}data: [DONE]\n\n", sse(events))),
        )
        .expect(1)
        .mount(server)
        .await;
}

#[tokio::test]
async fn direct_stream_drop_keeps_partial_usage_without_a_full_estimate() -> TestResult {
    let server = MockServer::start().await;
    mount_stream(
        &server,
        &[anthropic_start(), json!({"type":"message_stop"})],
    )
    .await;
    let client = client(Backend::Anthropic(config(server.uri(), 0)))?;
    drop(client.call(request(true)).await?);
    let stats = client.usage_stats().snapshot().ok_or("missing counters")?;
    assert_eq!(stats.total.cancelled, 1);
    assert_eq!(stats.total.uncached_input.known, 10);
    assert_eq!(stats.total.output.observations, 0);
    assert_eq!(stats.total.estimated.total_usd, None);
    Ok(())
}

/// Billed failures remain separate from the successful retry, including explicit zero cost.
#[tokio::test]
async fn retry_reports_billed_failure_and_success_with_shared_logical_identity() -> TestResult {
    let server = MockServer::start().await;
    let calls = Arc::new(AtomicUsize::new(0));
    Mock::given(method("POST"))
        .respond_with(move |_: &wiremock::Request| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                ResponseTemplate::new(503)
                    .insert_header("retry-after", "0")
                    .insert_header("x-litellm-response-cost", "0.8")
                    .set_body_json(json!({"error":{"message":"busy"}, "usage":{
                        "prompt_tokens":2,"completion_tokens":1,"cost":0.2
                    }}))
            } else {
                ResponseTemplate::new(200)
                    .insert_header("x-litellm-response-cost", "0.9")
                    .set_body_json(chat_response(json!({
                        "prompt_tokens":8,"prompt_tokens_details":{"cached_tokens":3},
                        "completion_tokens":2,"total_tokens":10,"cost":0.0
                    })))
            }
        })
        .mount(&server)
        .await;
    let client = client(Backend::OpenAiChat(config(server.uri(), 1)))?;
    let (context, reports) = context(CallPurpose::Routing);
    let request_id = context.request_id.clone();
    let response = client
        .call_with_usage_observer(request(false), Some(context))
        .await?;
    assert_eq!(
        response.llm_response.as_agg().unwrap().usage.provider_cost,
        Some(0.0)
    );
    let reports = reports.lock();
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[0].outcome, AttemptOutcome::Error);
    assert_eq!(reports[0].status_code, Some(503));
    assert_eq!(reports[0].usage.as_ref().unwrap().provider_cost, Some(0.2));
    assert_eq!(reports[1].outcome, AttemptOutcome::Success);
    assert_eq!(reports[1].usage.as_ref().unwrap().provider_cost, Some(0.0));
    assert_eq!(reports[1].usage.as_ref().unwrap().input_tokens, Some(5));
    assert_eq!(
        reports[1].usage.as_ref().unwrap().cached_input_tokens(),
        Some(3)
    );
    assert_eq!(reports[0].logical_call_id, reports[1].logical_call_id);
    assert_ne!(reports[0].attempt_id, reports[1].attempt_id);
    assert!(!reports[0].retry);
    assert!(reports[1].retry);
    for report in reports.iter() {
        assert_eq!(report.request_id, request_id);
        assert_eq!(
            report.target.as_ref().map(|model| model.as_str()),
            Some("route")
        );
        assert_eq!(report.provider_model.as_ref(), "provider");
        assert_eq!(report.purpose, CallPurpose::Routing);
        assert!(report.usage_final);
    }
    Ok(())
}

/// Failed generation status under HTTP 200 still retains provider usage.
#[tokio::test]
async fn buffered_semantic_failure_retains_usage() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id":"response-1", "status":"failed", "error":{"code":"failed","message":"failed"},
            "usage":{"input_tokens":4,"output_tokens":2,"total_tokens":6,"cost":0.3}
        })))
        .mount(&server)
        .await;
    let client = client(Backend::OpenAiResponses(config(server.uri(), 0)))?;
    let (context, reports) = context(CallPurpose::Answer);
    assert!(matches!(
        client
            .call_with_usage_observer(request(false), Some(context))
            .await,
        Err(LlmClientError::UpstreamHttp { status, .. })
            if status == reqwest::StatusCode::BAD_GATEWAY
    ));
    let report = single_report(&reports);
    assert_eq!(report.outcome, AttemptOutcome::Error);
    assert_eq!(report.status_code, Some(200));
    assert_eq!(report.usage.as_ref().unwrap().total_tokens, Some(6));
    assert_eq!(report.usage.as_ref().unwrap().provider_cost, Some(0.3));
    assert!(report.usage_final);
    Ok(())
}

/// Failures before dispatch and cooldown skips never manufacture provider attempts.
#[tokio::test]
async fn predispatch_failure_and_cooldown_skip_have_no_attempt() -> TestResult {
    let invalid = client(Backend::OpenAiChat(config("http://[invalid".into(), 0)))?;
    let (usage_context, reports) = context(CallPurpose::Answer);
    assert!(
        invalid
            .call_with_usage_observer(request(false), Some(usage_context))
            .await
            .is_err()
    );
    assert!(reports.lock().is_empty());

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(503).insert_header("x-litellm-response-cost", "0.2"))
        .expect(1)
        .mount(&server)
        .await;
    let mut backend = config(server.uri(), 0);
    backend.failure_cooldown = Duration::from_secs(60);
    let client = client(Backend::OpenAiChat(backend))?;
    let (usage_context, reports) = context(CallPurpose::Answer);
    assert!(
        client
            .call_with_usage_observer(request(false), Some(usage_context.clone()))
            .await
            .is_err()
    );
    assert!(matches!(
        client
            .call_with_usage_observer(request(false), Some(usage_context))
            .await,
        Err(LlmClientError::TemporarilyUnavailable)
    ));
    let report = single_report(&reports);
    assert_eq!(report.usage.as_ref().unwrap().provider_cost, Some(0.2));
    assert!(!report.usage_final);
    Ok(())
}

/// Model-bearing auxiliary calls share the same actual-dispatch accounting.
#[tokio::test]
async fn auxiliary_call_reports_success() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-litellm-response-cost", "0.1")
                .set_body_json(json!({"input_tokens":10})),
        )
        .mount(&server)
        .await;
    let client = client(Backend::Anthropic(config(server.uri(), 0)))?;
    let (context, reports) = context(CallPurpose::Auxiliary);
    let response = client
        .call_auxiliary_with_usage_observer(
            &"route".into(),
            request(false),
            AuxiliaryOperation::AnthropicCountTokens,
            Some(context),
        )
        .await?;
    assert_eq!(response["input_tokens"], 10);
    let report = single_report(&reports);
    assert_eq!(report.outcome, AttemptOutcome::Success);
    assert_eq!(report.purpose, CallPurpose::Auxiliary);
    assert_eq!(report.usage.as_ref().unwrap().provider_cost, Some(0.1));
    Ok(())
}

/// Every native format retains existing responses when reporting is enabled.
#[tokio::test]
async fn buffered_formats_preserve_response_usage_with_and_without_observer() -> TestResult {
    for format in 0..4 {
        let server = MockServer::start().await;
        let config = config(server.uri(), 0);
        let (backend, body) = match format {
            0 => (
                Backend::OpenAiChat(config),
                chat_response(json!({
                    "prompt_tokens":8,"prompt_tokens_details":{"cached_tokens":3},
                    "completion_tokens":2,"total_tokens":10
                })),
            ),
            1 => (
                Backend::OpenAiResponses(config),
                json!({
                    "id":"response-1","status":"completed","model":"provider","output":[{
                        "type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]
                    }],"usage":{"input_tokens":8,"input_tokens_details":{"cached_tokens":3},"output_tokens":2,"total_tokens":10}
                }),
            ),
            2 => (
                Backend::Anthropic(config),
                json!({
                    "id":"message-1","type":"message","role":"assistant","model":"provider",
                    "content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn",
                    "usage":{"input_tokens":5,"cache_read_input_tokens":3,"output_tokens":2}
                }),
            ),
            _ => (
                Backend::AmazonConverse(config),
                json!({
                    "output":{"message":{"role":"assistant","content":[{"text":"hello"}]}},
                    "stopReason":"end_turn","usage":{"inputTokens":5,"cacheReadInputTokens":3,"outputTokens":2,"totalTokens":10}
                }),
            ),
        };
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-litellm-response-cost", "0.3")
                    .set_body_json(body),
            )
            .expect(2)
            .mount(&server)
            .await;
        let client = client(backend)?;
        let original = client
            .call(request(false))
            .await?
            .llm_response
            .into_agg()
            .await?;
        let (context, reports) = context(CallPurpose::Answer);
        let observed = client
            .call_with_usage_observer(request(false), Some(context))
            .await?
            .llm_response
            .into_agg()
            .await?;
        assert_eq!(original.usage, observed.usage);
        let report = single_report(&reports);
        assert_eq!(report.outcome, AttemptOutcome::Success);
        assert_eq!(report.usage.as_ref().unwrap(), &observed.usage);
        assert_eq!(observed.usage.input_tokens, Some(5));
        assert_eq!(observed.usage.cached_input_tokens(), Some(3));
        assert_eq!(observed.usage.total_tokens, Some(10));
        assert!(report.usage_final);
    }
    Ok(())
}

/// Billing follows a model reinstated through extra_body after omission of the configured model.
#[tokio::test]
async fn attempt_model_matches_final_outgoing_body_override() -> TestResult {
    use wiremock::matchers::body_partial_json;

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(body_partial_json(json!({"model":"alternate-provider"})))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(chat_response(json!({
                "prompt_tokens":8,"completion_tokens":2,"total_tokens":10
            }))),
        )
        .expect(1)
        .mount(&server)
        .await;
    let mut backend = config(server.uri(), 0);
    backend.omit_body_fields.insert("model".into());
    backend
        .extra_body
        .insert("model".into(), json!("alternate-provider"));
    let client = client(Backend::OpenAiChat(backend))?;
    let (context, reports) = context(CallPurpose::Answer);
    client
        .call_with_usage_observer(request(false), Some(context))
        .await?;
    let report = single_report(&reports);
    assert_eq!(report.provider_model.as_str(), "alternate-provider");
    assert_eq!(
        report.target.as_ref().map(|target| target.as_str()),
        Some("route")
    );
    Ok(())
}

/// An upstream deadline is an error; dropping the caller is cancellation.
#[tokio::test]
async fn dispatched_timeout_and_cancellation_report_once() -> TestResult {
    for cancel in [false, true] {
        let server = MockServer::start().await;
        let dispatched = Arc::new(tokio::sync::Notify::new());
        let signal = Arc::clone(&dispatched);
        Mock::given(method("POST"))
            .respond_with(move |_: &wiremock::Request| {
                signal.notify_one();
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(5))
                    .set_body_json(chat_response(json!({})))
            })
            .expect(1)
            .mount(&server)
            .await;
        let mut backend = config(server.uri(), 2);
        if !cancel {
            backend.timeout = Some(Duration::from_millis(500));
        }
        let client = client(Backend::OpenAiChat(backend))?;
        let (context, reports) = context(CallPurpose::Answer);
        let mut call = Box::pin(client.call_with_usage_observer(request(false), Some(context)));
        if cancel {
            tokio::select! {
                _ = dispatched.notified() => {},
                _ = &mut call => panic!("call finished before cancellation"),
                _ = tokio::time::sleep(Duration::from_secs(2)) => panic!("provider dispatch never arrived"),
            }
            drop(call);
        } else {
            assert!(matches!(call.await, Err(LlmClientError::Timeout { .. })));
        }
        let report = single_report(&reports);
        assert_eq!(
            report.outcome,
            if cancel {
                AttemptOutcome::Cancelled
            } else {
                AttemptOutcome::Error
            }
        );
        assert_eq!(report.status_code, None);
        assert_eq!(report.usage, None);
    }
    Ok(())
}

enum Consume {
    Drop,
    Drain,
    Error,
    StopAt(&'static str),
    Prefetched,
}

struct StreamCase {
    name: &'static str,
    backend: fn(HttpBackendConfig) -> Backend,
    frames: Vec<Value>,
    consume: Consume,
    outcome: AttemptOutcome,
    usage_final: bool,
    // Input, cached input, output, and total token counts.
    expected_counts: [Option<u64>; 4],
    expected_charge: f64,
}

/// These cases differ in when observation ends, not in HTTP setup.
#[tokio::test]
async fn stream_lifecycle_preserves_usage_and_reports_once() -> TestResult {
    use AttemptOutcome::{Cancelled, Error, Success};
    use Consume::{Drain, Drop, Prefetched, StopAt};
    let cases = [
        StreamCase {
            name: "unpolled Anthropic",
            backend: Backend::Anthropic as fn(HttpBackendConfig) -> Backend,
            frames: vec![anthropic_start(), json!({"type":"message_stop"})],
            consume: Drop,
            outcome: Cancelled,
            usage_final: false,
            expected_counts: [Some(10), Some(3), None, None],
            expected_charge: 0.4,
        },
        StreamCase {
            name: "Anthropic terminal",
            backend: Backend::Anthropic,
            frames: vec![
                anthropic_start(),
                json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}),
                json!({"type":"message_stop"}),
            ],
            consume: StopAt("message_stop"),
            outcome: Success,
            usage_final: true,
            expected_counts: [Some(10), Some(3), Some(2), Some(15)],
            expected_charge: 0.4,
        },
        StreamCase {
            name: "Anthropic error",
            backend: Backend::Anthropic,
            frames: vec![
                anthropic_start(),
                json!({"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}),
            ],
            consume: Consume::Error,
            outcome: Error,
            usage_final: false,
            expected_counts: [Some(10), Some(3), None, None],
            expected_charge: 0.4,
        },
        StreamCase {
            name: "Responses terminal",
            backend: Backend::OpenAiResponses,
            frames: vec![
                json!({"type":"response.created","response":{"id":"response-1","model":"provider","status":"in_progress"}}),
                json!({"type":"response.completed","response":{"id":"response-1","model":"provider","status":"completed","output":[],"usage":{"input_tokens":8,"output_tokens":2,"total_tokens":10,"cost":0.0}}}),
            ],
            consume: StopAt("response.completed"),
            outcome: Success,
            usage_final: true,
            expected_counts: [Some(8), None, Some(2), Some(10)],
            expected_charge: 0.0,
        },
        StreamCase {
            name: "interim Chat dropped",
            backend: Backend::OpenAiChat,
            frames: vec![chat_chunk(
                "partial",
                json!({"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}),
            )],
            consume: Drop,
            outcome: Cancelled,
            usage_final: false,
            expected_counts: [Some(8), None, Some(1), Some(9)],
            expected_charge: 0.4,
        },
        StreamCase {
            name: "interim Chat error",
            backend: Backend::OpenAiChat,
            frames: vec![
                chat_chunk(
                    "partial",
                    json!({"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}),
                ),
                json!({"error":{"message":"interrupted","type":"upstream_error"}}),
            ],
            consume: Consume::Error,
            outcome: Error,
            usage_final: false,
            expected_counts: [Some(8), None, Some(1), Some(9)],
            expected_charge: 0.4,
        },
        StreamCase {
            name: "latest Chat usage at EOF",
            backend: Backend::OpenAiChat,
            frames: vec![chat_chunk(
                "answer",
                json!({"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}),
            )],
            consume: Drain,
            outcome: Success,
            usage_final: true,
            expected_counts: [Some(8), None, Some(2), Some(10)],
            expected_charge: 0.4,
        },
        StreamCase {
            name: "stale Chat usage at EOF",
            backend: Backend::OpenAiChat,
            frames: vec![
                chat_chunk("early", json!({"prompt_tokens":8,"completion_tokens":1})),
                chat_chunk("later", Value::Null),
            ],
            consume: Drain,
            outcome: Success,
            usage_final: false,
            expected_counts: [Some(8), None, Some(1), Some(9)],
            expected_charge: 0.4,
        },
        StreamCase {
            name: "Chat usage frame before drop",
            backend: Backend::OpenAiChat,
            frames: vec![
                chat_chunk("answer", Value::Null),
                json!({"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}}),
            ],
            consume: StopAt("usage"),
            outcome: Cancelled,
            usage_final: true,
            expected_counts: [Some(8), None, Some(2), Some(10)],
            expected_charge: 0.4,
        },
        StreamCase {
            name: "prefetched Responses terminal",
            backend: Backend::OpenAiResponses,
            frames: vec![
                json!({"type":"response.completed","response":{"id":"response-1","model":"provider","status":"completed","output":[],"usage":{"input_tokens":8,"output_tokens":2,"total_tokens":10}}}),
            ],
            consume: Prefetched,
            outcome: Success,
            usage_final: true,
            expected_counts: [Some(8), None, Some(2), Some(10)],
            expected_charge: 0.4,
        },
        StreamCase {
            name: "empty Chat",
            backend: Backend::OpenAiChat,
            frames: vec![],
            consume: Prefetched,
            outcome: Success,
            usage_final: false,
            expected_counts: [None, None, None, None],
            expected_charge: 0.4,
        },
    ];
    for StreamCase {
        name,
        backend,
        frames,
        consume,
        outcome,
        usage_final,
        expected_counts,
        expected_charge,
    } in cases
    {
        let server = MockServer::start().await;
        mount_stream(&server, &frames).await;
        let client = client(backend(config(server.uri(), 0)))?;
        let (response, reports) = observed(&client, true).await?;
        match consume {
            Drop => {
                assert!(reports.lock().is_empty(), "{name}");
                drop(response);
            }
            Prefetched => {
                assert_eq!(reports.lock().len(), 1, "{name}");
                drop(response);
            }
            Drain => {
                response.llm_response.into_agg().await?;
            }
            Consume::Error => {
                assert!(response.llm_response.into_agg().await.is_err(), "{name}");
            }
            StopAt(terminal) => {
                let LlmResponse::Stream(mut stream) = response.llm_response else {
                    panic!("expected stream: {name}")
                };
                let mut seen = false;
                while let Some(event) = stream.next().await {
                    if event?.preservation().is_some_and(|frame| {
                        frame.raw()["type"] == terminal
                            || (terminal == "usage" && frame.raw()["choices"] == json!([]))
                    }) {
                        seen = true;
                        break;
                    }
                }
                assert!(seen, "missing terminal frame: {name}");
                assert_eq!(
                    reports.lock().len(),
                    usize::from(outcome == Success),
                    "report before EOF/drop: {name}"
                );
                drop(stream);
            }
        }
        let report = single_report(&reports);
        assert_eq!(report.outcome, outcome, "{name}");
        assert_eq!(report.status_code, Some(200), "{name}");
        assert_eq!(report.usage_final, usage_final, "{name}");
        let usage = report.usage.unwrap();
        assert_eq!(
            [
                usage.input_tokens,
                usage.cached_input_tokens(),
                usage.output_tokens,
                usage.total_tokens
            ],
            expected_counts,
            "{name}"
        );
        assert_eq!(usage.provider_cost, Some(expected_charge), "{name}");
    }
    Ok(())
}

/// Sparse usage merges aggregate input before subtracting retained cache counts.
#[tokio::test]
async fn sparse_stream_snapshots_preserve_cache_totals_and_overflow() -> TestResult {
    let mut cases = vec![
        (
            Backend::OpenAiChat as fn(HttpBackendConfig) -> Backend,
            vec![
                chat_chunk(
                    "answer",
                    json!({"prompt_tokens":8,"prompt_tokens_details":{"cached_tokens":3}}),
                ),
                json!({"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}),
            ],
            Some(7),
            Some(3),
            Some(12),
        ),
        (
            Backend::OpenAiResponses,
            vec![
                json!({"type":"response.created","response":{"id":"response-1","model":"provider","status":"in_progress","usage":{"input_tokens":8,"input_tokens_details":{"cached_tokens":3}}}}),
                json!({"type":"response.completed","response":{"id":"response-1","model":"provider","status":"completed","output":[],"usage":{"input_tokens":10,"output_tokens":2}}}),
            ],
            Some(7),
            Some(3),
            Some(12),
        ),
    ];
    for total in [0, 10] {
        cases.push((
            Backend::OpenAiChat,
            vec![
                chat_chunk("early", json!({"prompt_tokens":8,"total_tokens":total})),
                json!({"choices":[],"usage":{"prompt_tokens_details":{"cached_tokens":3}}}),
            ],
            Some(5),
            Some(3),
            Some(total),
        ));
    }
    cases.push((
        Backend::OpenAiChat,
        vec![json!({"choices":[],"usage":{"prompt_tokens":u64::MAX,"completion_tokens":1}})],
        Some(u64::MAX),
        None,
        None,
    ));
    for (backend, frames, input, cached, total) in cases {
        let server = MockServer::start().await;
        mount_stream(&server, &frames).await;
        let client = client(backend(config(server.uri(), 0)))?;
        let (response, reports) = observed(&client, true).await?;
        // Drain events directly: aggregating an overflowing provider total is a separate concern.
        let LlmResponse::Stream(mut stream) = response.llm_response else {
            panic!("expected stream")
        };
        while let Some(event) = stream.next().await {
            event?;
        }
        let report = single_report(&reports);
        assert_eq!(report.outcome, AttemptOutcome::Success);
        assert!(report.usage_final);
        let usage = report.usage.unwrap();
        assert_eq!(usage.input_tokens, input);
        assert_eq!(usage.cached_input_tokens(), cached);
        assert_eq!(usage.total_tokens, total);
    }
    Ok(())
}
