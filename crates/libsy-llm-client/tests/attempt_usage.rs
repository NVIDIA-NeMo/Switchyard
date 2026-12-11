// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider-attempt accounting across retries, semantic errors, and stream lifecycles.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use std::time::Duration;

use futures_util::StreamExt;
use serde_json::{Value, json};
use switchyard_llm_client::{
    AuxiliaryOperation, Backend, HttpBackendConfig, ModelConfig, TranslatingLlmClient,
};
use switchyard_protocol::{
    AttemptOutcome, AttemptUsage, CallPurpose, CallUsageContext, LlmResponse, Request,
    RequestUsageContext, RoutedLlmClient, text_request,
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
    assert!(
        client
            .call_with_usage_observer(request(false), Some(context))
            .await
            .is_err()
    );
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Error);
    assert_eq!(reports[0].status_code, Some(200));
    assert_eq!(reports[0].usage.as_ref().unwrap().total_tokens, Some(6));
    assert_eq!(reports[0].usage.as_ref().unwrap().provider_cost, Some(0.3));
    assert!(reports[0].usage_final);
    Ok(())
}

fn anthropic_start() -> Value {
    json!({"type":"message_start","message":{
        "id":"message-1","type":"message","role":"assistant","model":"provider","content":[],
        "usage":{"input_tokens":10,"cache_read_input_tokens":3}
    }})
}

fn sse(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

/// Returning a stream has no terminal report; even an unpolled stream owns its partial evidence.
#[tokio::test]
async fn unpolled_stream_drop_reports_cancelled_with_partial_usage_and_header_charge() -> TestResult
{
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .insert_header("x-litellm-response-cost", "0.4")
                .set_body_string(sse(&[anthropic_start(), json!({"type":"message_stop"})])),
        )
        .mount(&server)
        .await;
    let client = client(Backend::Anthropic(config(server.uri(), 0)))?;
    let (context, reports) = context(CallPurpose::Answer);
    let response = client
        .call_with_usage_observer(request(true), Some(context))
        .await?;
    assert!(reports.lock().is_empty());
    drop(response);
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Cancelled);
    assert_eq!(reports[0].status_code, Some(200));
    let usage = reports[0].usage.as_ref().unwrap();
    assert_eq!(usage.input_tokens, Some(10));
    assert_eq!(usage.cached_input_tokens(), Some(3));
    assert_eq!(usage.output_tokens, None);
    assert_eq!(usage.provider_cost, Some(0.4));
    assert!(!reports[0].usage_final);
    Ok(())
}

/// Final usage snapshots replace prior values, and consuming the terminal event is sufficient.
#[tokio::test]
async fn terminal_event_reports_success_before_stream_is_dropped() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(sse(&[
                anthropic_start(),
                json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}),
                json!({"type":"message_stop"}),
            ])))
        .mount(&server).await;
    let client = client(Backend::Anthropic(config(server.uri(), 0)))?;
    let (context, reports) = context(CallPurpose::Answer);
    let response = client
        .call_with_usage_observer(request(true), Some(context))
        .await?;
    let LlmResponse::Stream(mut stream) = response.llm_response else {
        panic!("expected stream")
    };
    while let Some(event) = stream.next().await {
        if event?
            .preservation()
            .is_some_and(|event| event.raw()["type"] == "message_stop")
        {
            break;
        }
    }
    assert_eq!(reports.lock().len(), 1);
    drop(stream);
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Success);
    let usage = reports[0].usage.as_ref().unwrap();
    assert_eq!(usage.input_tokens, Some(10));
    assert_eq!(usage.cached_input_tokens(), Some(3));
    assert_eq!(usage.output_tokens, Some(2));
    assert_eq!(usage.total_tokens, Some(15));
    assert!(reports[0].usage_final);
    Ok(())
}

/// A semantic streaming failure retains initial usage even when no final snapshot arrives.
#[tokio::test]
async fn stream_error_retains_partial_usage() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(sse(&[
                anthropic_start(),
                json!({"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}),
            ])))
        .mount(&server).await;
    let client = client(Backend::Anthropic(config(server.uri(), 0)))?;
    let (context, reports) = context(CallPurpose::Answer);
    let response = client
        .call_with_usage_observer(request(true), Some(context))
        .await?;
    assert!(response.llm_response.into_agg().await.is_err());
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Error);
    assert_eq!(reports[0].usage.as_ref().unwrap().input_tokens, Some(10));
    assert!(!reports[0].usage_final);
    Ok(())
}

/// Transport deadlines fail the dispatched attempt rather than classifying cancellation.
#[tokio::test]
async fn timeout_reports_one_error_attempt() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(Duration::from_millis(100))
                .set_body_json(chat_response(json!({}))),
        )
        .mount(&server)
        .await;
    let mut backend = config(server.uri(), 2);
    backend.timeout = Some(Duration::from_millis(20));
    let client = client(Backend::OpenAiChat(backend))?;
    let (context, reports) = context(CallPurpose::Answer);
    assert!(
        client
            .call_with_usage_observer(request(false), Some(context))
            .await
            .is_err()
    );
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Error);
    assert_eq!(reports[0].status_code, None);
    assert_eq!(reports[0].usage, None);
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
    assert!(
        client
            .call_with_usage_observer(request(false), Some(usage_context))
            .await
            .is_err()
    );
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].usage.as_ref().unwrap().provider_cost, Some(0.2));
    assert!(!reports[0].usage_final);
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
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Success);
    assert_eq!(reports[0].purpose, CallPurpose::Auxiliary);
    assert_eq!(reports[0].usage.as_ref().unwrap().provider_cost, Some(0.1));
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
        let reports = reports.lock();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].outcome, AttemptOutcome::Success);
        assert_eq!(reports[0].usage.as_ref().unwrap(), &observed.usage);
        assert_eq!(observed.usage.input_tokens, Some(5));
        assert_eq!(observed.usage.cached_input_tokens(), Some(3));
        assert_eq!(observed.usage.total_tokens, Some(10));
        assert!(reports[0].usage_final);
    }
    Ok(())
}

/// Responses terminal events carry the final billing even if no EOF poll follows them.
#[tokio::test]
async fn responses_terminal_event_reports_before_drop() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(sse(&[
                json!({"type":"response.created","response":{"id":"response-1","model":"provider","status":"in_progress"}}),
                json!({"type":"response.completed","response":{
                    "id":"response-1","model":"provider","status":"completed","output":[],
                    "usage":{"input_tokens":8,"output_tokens":2,"total_tokens":10,"cost":0.0}
                }}),
            ])))
        .mount(&server).await;
    let client = client(Backend::OpenAiResponses(config(server.uri(), 0)))?;
    let (context, reports) = context(CallPurpose::Answer);
    let response = client
        .call_with_usage_observer(request(true), Some(context))
        .await?;
    let LlmResponse::Stream(mut stream) = response.llm_response else {
        panic!("expected stream")
    };
    while let Some(event) = stream.next().await {
        if event?
            .preservation()
            .is_some_and(|event| event.raw()["type"] == "response.completed")
        {
            break;
        }
    }
    assert_eq!(reports.lock().len(), 1);
    drop(stream);
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Success);
    assert_eq!(reports[0].usage.as_ref().unwrap().total_tokens, Some(10));
    assert_eq!(reports[0].usage.as_ref().unwrap().provider_cost, Some(0.0));
    assert!(reports[0].usage_final);
    Ok(())
}

/// Dropping a dispatched call before headers reports cancellation rather than a transport error.
#[tokio::test]
async fn cancelling_in_flight_call_reports_one_cancelled_attempt() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(Duration::from_millis(100))
                .set_body_json(chat_response(json!({}))),
        )
        .mount(&server)
        .await;
    let client = client(Backend::OpenAiChat(config(server.uri(), 0)))?;
    let (context, reports) = context(CallPurpose::Answer);
    let result = tokio::time::timeout(
        Duration::from_millis(20),
        client.call_with_usage_observer(request(false), Some(context)),
    )
    .await;
    assert!(result.is_err());
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Cancelled);
    assert_eq!(reports[0].status_code, None);
    assert_eq!(reports[0].usage, None);
    Ok(())
}

/// Content-bearing Chat snapshots remain partial if a later error or cancellation interrupts them.
#[tokio::test]
async fn interim_chat_usage_stays_partial_on_error_and_drop() -> TestResult {
    for fail in [false, true] {
        let server = MockServer::start().await;
        let mut events = vec![json!({
            "id":"chat-1","model":"provider","choices":[{
                "index":0,"delta":{"content":"partial"},"finish_reason":null
            }],"usage":{"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}
        })];
        if fail {
            events.push(json!({"error":{"message":"interrupted","type":"upstream_error"}}));
        }
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse(&events)),
            )
            .mount(&server)
            .await;
        let client = client(Backend::OpenAiChat(config(server.uri(), 0)))?;
        let (context, reports) = context(CallPurpose::Answer);
        let response = client
            .call_with_usage_observer(request(true), Some(context))
            .await?;
        if fail {
            assert!(response.llm_response.into_agg().await.is_err());
        } else {
            drop(response);
        }
        let reports = reports.lock();
        assert_eq!(reports.len(), 1);
        assert_eq!(
            reports[0].outcome,
            if fail {
                AttemptOutcome::Error
            } else {
                AttemptOutcome::Cancelled
            }
        );
        assert_eq!(reports[0].usage.as_ref().unwrap().input_tokens, Some(8));
        assert_eq!(reports[0].usage.as_ref().unwrap().output_tokens, Some(1));
        assert!(!reports[0].usage_final);
    }
    Ok(())
}

/// A clean Chat EOF finalizes the latest snapshot even when no usage-only frame was sent.
#[tokio::test]
async fn clean_chat_eof_finalizes_latest_usage_snapshot() -> TestResult {
    let server = MockServer::start().await;
    let events = sse(&[json!({
        "id":"chat-1","model":"provider","choices":[{
            "index":0,"delta":{"content":"answer"},"finish_reason":"stop"
        }],"usage":{"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}
    })]);
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("{events}data: [DONE]\n\n")),
        )
        .mount(&server)
        .await;
    let client = client(Backend::OpenAiChat(config(server.uri(), 0)))?;
    let (context, reports) = context(CallPurpose::Answer);
    client
        .call_with_usage_observer(request(true), Some(context))
        .await?
        .llm_response
        .into_agg()
        .await?;
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Success);
    assert_eq!(reports[0].usage.as_ref().unwrap().total_tokens, Some(10));
    assert!(reports[0].usage_final);
    Ok(())
}

/// A usage-only Chat frame supplies final billing independently of a later stream drop.
#[tokio::test]
async fn usage_only_chat_frame_is_final_before_eof() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(sse(&[
                json!({"id":"chat-1","model":"provider","choices":[{
                    "index":0,"delta":{"content":"answer"},"finish_reason":"stop"
                }]}),
                json!({"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}}),
            ])))
        .mount(&server).await;
    let client = client(Backend::OpenAiChat(config(server.uri(), 0)))?;
    let (context, reports) = context(CallPurpose::Answer);
    let response = client
        .call_with_usage_observer(request(true), Some(context))
        .await?;
    let LlmResponse::Stream(mut stream) = response.llm_response else {
        panic!("expected stream")
    };
    while let Some(event) = stream.next().await {
        if event?
            .preservation()
            .is_some_and(|event| event.raw()["choices"] == json!([]))
        {
            break;
        }
    }
    drop(stream);
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Cancelled);
    assert_eq!(reports[0].usage.as_ref().unwrap().total_tokens, Some(10));
    assert!(reports[0].usage_final);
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
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].provider_model.as_str(), "alternate-provider");
    assert_eq!(
        reports[0].target.as_ref().map(|target| target.as_str()),
        Some("route")
    );
    Ok(())
}

/// Later aggregate input counts reuse known cache detail without charging those tokens twice.
#[tokio::test]
async fn openai_snapshots_merge_aggregate_input_before_subtracting_known_cache() -> TestResult {
    for responses in [false, true] {
        let server = MockServer::start().await;
        let backend_config = config(server.uri(), 0);
        let (backend, events) = if responses {
            (
                Backend::OpenAiResponses(backend_config),
                vec![
                    json!({"type":"response.created","response":{
                        "id":"response-1","model":"provider","status":"in_progress",
                        "usage":{"input_tokens":8,"input_tokens_details":{"cached_tokens":3}}
                    }}),
                    json!({"type":"response.completed","response":{
                        "id":"response-1","model":"provider","status":"completed","output":[],
                        "usage":{"input_tokens":10,"output_tokens":2}
                    }}),
                ],
            )
        } else {
            (
                Backend::OpenAiChat(backend_config),
                vec![
                    json!({"id":"chat-1","model":"provider","choices":[{
                    "index":0,"delta":{"content":"answer"},"finish_reason":"stop"
                }],"usage":{"prompt_tokens":8,"prompt_tokens_details":{"cached_tokens":3}}}),
                    json!({"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}),
                ],
            )
        };
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("{}data: [DONE]\n\n", sse(&events))),
            )
            .mount(&server)
            .await;
        let client = client(backend)?;
        let (context, reports) = context(CallPurpose::Answer);
        client
            .call_with_usage_observer(request(true), Some(context))
            .await?
            .llm_response
            .into_agg()
            .await?;
        let reports = reports.lock();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].outcome, AttemptOutcome::Success);
        let usage = reports[0].usage.as_ref().unwrap();
        assert_eq!(usage.input_tokens, Some(7));
        assert_eq!(usage.cached_input_tokens(), Some(3));
        assert_eq!(usage.output_tokens, Some(2));
        assert_eq!(usage.total_tokens, Some(12));
        assert!(reports[0].usage_final);
    }
    Ok(())
}

/// Prefetch can already observe a completed provider stream before its caller polls it.
#[tokio::test]
async fn prefetched_terminal_or_clean_empty_stream_reports_success_before_drop() -> TestResult {
    for responses in [false, true] {
        let server = MockServer::start().await;
        let body = if responses {
            sse(&[json!({"type":"response.completed","response":{
                "id":"response-1","model":"provider","status":"completed","output":[],
                "usage":{"input_tokens":8,"output_tokens":2,"total_tokens":10}
            }})])
        } else {
            "data: [DONE]\n\n".to_string()
        };
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(body),
            )
            .mount(&server)
            .await;
        let backend = if responses {
            Backend::OpenAiResponses(config(server.uri(), 0))
        } else {
            Backend::OpenAiChat(config(server.uri(), 0))
        };
        let client = client(backend)?;
        let (context, reports) = context(CallPurpose::Answer);
        let response = client
            .call_with_usage_observer(request(true), Some(context))
            .await?;
        assert_eq!(reports.lock().len(), 1);
        drop(response);
        let reports = reports.lock();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].outcome, AttemptOutcome::Success);
    }
    Ok(())
}

/// A later content frame cannot make an earlier interim usage snapshot final at EOF.
#[tokio::test]
async fn clean_chat_eof_keeps_stale_interim_usage_partial() -> TestResult {
    let server = MockServer::start().await;
    let body = sse(&[
        json!({"choices":[{"index":0,"delta":{"content":"early"},"finish_reason":null}],
            "usage":{"prompt_tokens":8,"completion_tokens":1}}),
        json!({"choices":[{"index":0,"delta":{"content":"later"},"finish_reason":"stop"}]}),
    ]);
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("{body}data: [DONE]\n\n")),
        )
        .mount(&server)
        .await;
    let client = client(Backend::OpenAiChat(config(server.uri(), 0)))?;
    let (context, reports) = context(CallPurpose::Answer);
    client
        .call_with_usage_observer(request(true), Some(context))
        .await?
        .llm_response
        .into_agg()
        .await?;
    let reports = reports.lock();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].outcome, AttemptOutcome::Success);
    assert_eq!(reports[0].usage.as_ref().unwrap().output_tokens, Some(1));
    assert!(!reports[0].usage_final);
    Ok(())
}

/// Explicit totals, including zero, survive sparse snapshots; unrepresentable derived totals stay unknown.
#[tokio::test]
async fn sparse_known_totals_and_overflow_survive_native_observation() -> TestResult {
    for total in [Some(0), Some(10), None] {
        let server = MockServer::start().await;
        let events = if let Some(total) = total {
            vec![
                json!({"choices":[{"index":0,"delta":{"content":"early"},"finish_reason":null}],
                    "usage":{"prompt_tokens":8,"total_tokens":total}}),
                json!({"choices":[],"usage":{"prompt_tokens_details":{"cached_tokens":3}}}),
            ]
        } else {
            vec![json!({"choices":[],"usage":{"prompt_tokens":u64::MAX,"completion_tokens":1}})]
        };
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("{}data: [DONE]\n\n", sse(&events))),
            )
            .mount(&server)
            .await;
        let client = client(Backend::OpenAiChat(config(server.uri(), 0)))?;
        let (context, reports) = context(CallPurpose::Answer);
        let response = client
            .call_with_usage_observer(request(true), Some(context))
            .await?;
        let LlmResponse::Stream(mut stream) = response.llm_response else {
            panic!("stream")
        };
        while let Some(event) = stream.next().await {
            event?;
        }
        let reports = reports.lock();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].usage.as_ref().unwrap().total_tokens, total);
    }
    Ok(())
}
