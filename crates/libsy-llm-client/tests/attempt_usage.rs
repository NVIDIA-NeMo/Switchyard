// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests provider attempt usage reporting across retries, errors, and streams.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use futures_util::StreamExt;
use parking_lot::Mutex;
use serde_json::{Value, json};
use switchyard_llm_client::{
    AuxiliaryOperation, Backend, HttpBackendConfig, LlmClientError, ModelConfig,
    TranslatingLlmClient,
};
use switchyard_protocol::{
    AttemptOutcome, AttemptUsage, CallPurpose, CallUsageContext, LlmResponse, Request,
    RequestUsageContext, RoutedLlmClient, text_request,
};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;
type Reports = Arc<Mutex<Vec<AttemptUsage>>>;

fn observer(purpose: CallPurpose) -> (CallUsageContext, Reports) {
    let reports = Arc::new(Mutex::new(Vec::new()));
    let out = Arc::clone(&reports);
    (
        RequestUsageContext::new(Arc::new(move |u| out.lock().push(u))).call(
            "route".into(),
            "provider".into(),
            purpose,
        ),
        reports,
    )
}

fn req(stream: bool) -> Request {
    let mut llm_request = text_request(Some("route".into()), "hello");
    llm_request.stream = stream;
    Request {
        llm_request,
        metadata: None,
        raw_request: None,
    }
}

fn cfg(base_url: String, max_retries: u32) -> HttpBackendConfig {
    HttpBackendConfig {
        base_url,
        api_key: None,
        forward_auth: false,
        extra_headers: BTreeMap::new(),
        extra_body: BTreeMap::new(),
        omit_body_fields: BTreeSet::new(),
        reasoning_effort: None,
        max_retries,
        failure_cooldown: Duration::ZERO,
        timeout: None,
    }
}

fn client(backend: Backend) -> switchyard_llm_client::Result<TranslatingLlmClient> {
    TranslatingLlmClient::new(&[
        ModelConfig::new("route", backend, None).with_provider_model("provider")
    ])
}

fn chat_body(usage: Value) -> Value {
    json!({"id":"c1","model":"provider","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":usage})
}

fn one(reports: &Reports) -> AttemptUsage {
    let [r] = &reports.lock()[..] else {
        panic!("expected 1 report")
    };
    r.clone()
}

async fn mount(server: &MockServer, response: ResponseTemplate) {
    server.reset().await;
    Mock::given(method("POST"))
        .respond_with(response)
        .expect(1)
        .mount(server)
        .await;
}

async fn call(
    backend: Backend,
    stream: bool,
) -> (
    switchyard_llm_client::Result<switchyard_protocol::Response>,
    Reports,
) {
    let (ctx, reports) = observer(CallPurpose::Answer);
    let res = client(backend)
        .unwrap()
        .call_with_usage_observer(req(stream), Some(ctx))
        .await;
    (res, reports)
}

#[tokio::test]
async fn retry_reports_billed_failure_and_success() -> TestResult {
    let server = MockServer::start().await;
    let calls = Arc::new(AtomicUsize::new(0));
    Mock::given(method("POST")).respond_with(move |_: &wiremock::Request| {
        if calls.fetch_add(1, Ordering::SeqCst) == 0 {
            ResponseTemplate::new(503).insert_header("retry-after", "0").insert_header("x-litellm-response-cost", "0.8")
                .set_body_json(json!({"error":{"message":"busy"},"usage":{"prompt_tokens":2,"completion_tokens":1,"cost":0.2}}))
        } else {
            ResponseTemplate::new(200).insert_header("x-litellm-response-cost", "0.9")
                .set_body_json(chat_body(json!({"prompt_tokens":8,"prompt_tokens_details":{"cached_tokens":3},"completion_tokens":2,"total_tokens":10,"cost":0.0})))
        }
    }).mount(&server).await;
    let (ctx, reports) = observer(CallPurpose::Routing);
    let req_id = ctx.request_id.clone();
    let res = client(Backend::OpenAiChat(cfg(server.uri(), 1)))?
        .call_with_usage_observer(req(false), Some(ctx))
        .await?;
    assert_eq!(
        res.llm_response.as_agg().unwrap().usage.provider_cost,
        Some(0.0)
    );
    let r = reports.lock();
    assert_eq!(r.len(), 2);
    assert_eq!(
        (
            r[0].outcome,
            r[0].status_code,
            r[0].retry,
            r[0].usage.as_ref().unwrap().provider_cost
        ),
        (AttemptOutcome::Error, Some(503), false, Some(0.2))
    );
    let u1 = r[1].usage.as_ref().unwrap();
    assert_eq!(
        (
            r[1].outcome,
            r[1].retry,
            u1.provider_cost,
            u1.input_tokens,
            u1.cached_input_tokens()
        ),
        (AttemptOutcome::Success, true, Some(0.0), Some(5), Some(3))
    );
    assert_eq!(r[0].logical_call_id, r[1].logical_call_id);
    assert_ne!(r[0].attempt_id, r[1].attempt_id);
    assert!(
        r.iter()
            .all(|a| a.request_id == req_id && a.purpose == CallPurpose::Routing && a.usage_final)
    );
    Ok(())
}

#[tokio::test]
async fn errors_skips_auxiliary_and_model_override() -> TestResult {
    let (res, reports) = call(Backend::OpenAiChat(cfg("http://[invalid".into(), 0)), false).await;
    assert!(res.is_err() && reports.lock().is_empty());

    let server = MockServer::start().await;
    mount(
        &server,
        ResponseTemplate::new(200).set_body_json(json!({
            "id":"r1","status":"failed","error":{"code":"failed","message":"failed"},
            "usage":{"input_tokens":4,"output_tokens":2,"total_tokens":6,"cost":0.3}
        })),
    )
    .await;
    let (err, reports) = call(Backend::OpenAiResponses(cfg(server.uri(), 0)), false).await;
    assert!(
        matches!(err, Err(LlmClientError::UpstreamHttp { status, .. }) if status == reqwest::StatusCode::BAD_GATEWAY)
    );
    let r = one(&reports);
    let u = r.usage.as_ref().unwrap();
    assert_eq!(
        (
            r.outcome,
            r.status_code,
            r.usage_final,
            u.total_tokens,
            u.provider_cost
        ),
        (AttemptOutcome::Error, Some(200), true, Some(6), Some(0.3))
    );

    mount(
        &server,
        ResponseTemplate::new(503).insert_header("x-litellm-response-cost", "0.2"),
    )
    .await;
    let mut backend = cfg(server.uri(), 0);
    backend.failure_cooldown = Duration::from_secs(60);
    let c = client(Backend::OpenAiChat(backend))?;
    let (ctx, reports) = observer(CallPurpose::Answer);
    assert!(
        c.call_with_usage_observer(req(false), Some(ctx.clone()))
            .await
            .is_err()
    );
    assert!(matches!(
        c.call_with_usage_observer(req(false), Some(ctx)).await,
        Err(LlmClientError::TemporarilyUnavailable)
    ));
    let r = one(&reports);
    assert_eq!(
        (r.usage.as_ref().unwrap().provider_cost, r.usage_final),
        (Some(0.2), false)
    );

    mount(
        &server,
        ResponseTemplate::new(200)
            .insert_header("x-litellm-response-cost", "0.1")
            .set_body_json(
                json!({"id":"c1","usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}),
            ),
    )
    .await;
    let compact = client(Backend::OpenAiResponses(cfg(server.uri(), 0)))?;
    compact
        .call_auxiliary(
            &"route".into(),
            req(false),
            AuxiliaryOperation::ResponsesCompact,
        )
        .await?;
    let s = compact.usage_stats().snapshot().ok_or("missing stats")?;
    assert_eq!(
        (
            s.total.attempts,
            s.total.uncached_input.known,
            s.total.output.known,
            s.total.reported.total_usd,
            s.purposes[&CallPurpose::Auxiliary].attempts
        ),
        (1, 10, 2, Some(0.1), 1)
    );

    mount(
        &server,
        ResponseTemplate::new(200).set_body_json(json!({"input_tokens":10})),
    )
    .await;
    let count = client(Backend::Anthropic(cfg(server.uri(), 0)))?;
    count
        .call_auxiliary(
            &"route".into(),
            req(false),
            AuxiliaryOperation::AnthropicCountTokens,
        )
        .await?;
    assert_eq!(
        count
            .usage_stats()
            .snapshot()
            .ok_or("missing stats")?
            .total
            .attempts,
        0
    );

    mount(
        &server,
        ResponseTemplate::new(200).set_body_json(chat_body(
            json!({"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}),
        )),
    )
    .await;
    let mut backend = cfg(server.uri(), 0);
    backend.omit_body_fields.insert("model".into());
    backend
        .extra_body
        .insert("model".into(), json!("alt-provider"));
    let (res, reports) = call(Backend::OpenAiChat(backend), false).await;
    res?;
    assert_eq!(one(&reports).provider_model.as_str(), "alt-provider");
    Ok(())
}

#[tokio::test]
async fn timeout_and_cancellation_report_once() -> TestResult {
    let server = MockServer::start().await;
    for cancel in [false, true] {
        server.reset().await;
        let dispatched = Arc::new(tokio::sync::Notify::new());
        let signal = Arc::clone(&dispatched);
        Mock::given(method("POST"))
            .respond_with(move |_: &wiremock::Request| {
                signal.notify_one();
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(5))
                    .set_body_json(chat_body(json!({})))
            })
            .expect(1)
            .mount(&server)
            .await;
        let mut backend = cfg(server.uri(), 2);
        backend.timeout = (!cancel).then(|| Duration::from_millis(50));
        let (ctx, reports) = observer(CallPurpose::Answer);
        let c = client(Backend::OpenAiChat(backend))?;
        let mut call = Box::pin(c.call_with_usage_observer(req(false), Some(ctx)));
        if cancel {
            tokio::select! { _ = dispatched.notified() => {} _ = &mut call => panic!("finished before cancel"), _ = tokio::time::sleep(Duration::from_secs(2)) => panic!("timed out") }
            drop(call);
        } else {
            assert!(matches!(call.await, Err(LlmClientError::Timeout { .. })));
        }
        let r = one(&reports);
        assert_eq!(
            (r.outcome, r.status_code, r.usage),
            (
                if cancel {
                    AttemptOutcome::Cancelled
                } else {
                    AttemptOutcome::Error
                },
                None,
                None
            )
        );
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

#[tokio::test]
async fn stream_lifecycles_report_once() -> TestResult {
    use AttemptOutcome::{Cancelled, Error, Success};
    use Consume::{Drain, Drop, Prefetched, StopAt};
    let a_start = json!({"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","model":"provider","content":[],"usage":{"input_tokens":10,"cache_read_input_tokens":3}}});
    let chunk = |t: &str, u: Value| json!({"choices":[{"index":0,"delta":{"content":t},"finish_reason":null}],"usage":u});
    let server = MockServer::start().await;
    let cases = [
        (
            "unpolled Anthropic",
            Backend::Anthropic as fn(_) -> Backend,
            vec![a_start.clone(), json!({"type":"message_stop"})],
            Drop,
            Cancelled,
            false,
            [Some(10), Some(3), None, None],
        ),
        (
            "Anthropic terminal",
            Backend::Anthropic,
            vec![
                a_start,
                json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}),
                json!({"type":"message_stop"}),
            ],
            StopAt("message_stop"),
            Success,
            true,
            [Some(10), Some(3), Some(2), Some(15)],
        ),
        (
            "Chat error",
            Backend::OpenAiChat,
            vec![
                chunk(
                    "a",
                    json!({"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}),
                ),
                json!({"error":{"message":"err","type":"upstream_error"}}),
            ],
            Consume::Error,
            Error,
            false,
            [Some(8), None, Some(1), Some(9)],
        ),
        (
            "Chat latest EOF",
            Backend::OpenAiChat,
            vec![chunk(
                "a",
                json!({"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}),
            )],
            Drain,
            Success,
            true,
            [Some(8), None, Some(2), Some(10)],
        ),
        (
            "Chat stale EOF",
            Backend::OpenAiChat,
            vec![
                chunk("a", json!({"prompt_tokens":8,"completion_tokens":1})),
                chunk("b", Value::Null),
            ],
            Drain,
            Success,
            false,
            [Some(8), None, Some(1), Some(9)],
        ),
        (
            "prefetched Responses",
            Backend::OpenAiResponses,
            vec![
                json!({"type":"response.completed","response":{"id":"r1","model":"provider","status":"completed","output":[],"usage":{"input_tokens":8,"output_tokens":2,"total_tokens":10}}}),
            ],
            Prefetched,
            Success,
            true,
            [Some(8), None, Some(2), Some(10)],
        ),
    ];
    for (name, backend, frames, consume, outcome, usage_final, counts) in cases {
        let body = frames
            .iter()
            .map(|e| format!("data: {e}\n\n"))
            .chain(["data: [DONE]\n\n".into()])
            .collect::<String>();
        mount(
            &server,
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .insert_header("x-litellm-response-cost", "0.4")
                .set_body_string(body),
        )
        .await;
        let (res, reports) = call(backend(cfg(server.uri(), 0)), true).await;
        let res = res?;
        match consume {
            Drop => {
                assert!(reports.lock().is_empty(), "{name}");
                drop(res);
            }
            Prefetched => {
                assert_eq!(reports.lock().len(), 1, "{name}");
                drop(res);
            }
            Drain => {
                res.llm_response.into_agg().await?;
            }
            Consume::Error => {
                assert!(res.llm_response.into_agg().await.is_err(), "{name}");
            }
            StopAt(tag) => {
                let LlmResponse::Stream(mut s) = res.llm_response else {
                    panic!("expected stream: {name}")
                };
                while let Some(ev) = s.next().await {
                    if ev?.preservation().is_some_and(|f| f.raw()["type"] == tag) {
                        break;
                    }
                }
                assert_eq!(
                    reports.lock().len(),
                    usize::from(outcome == Success),
                    "{name}"
                );
                drop(s);
            }
        }
        let r = one(&reports);
        let u = r.usage.unwrap();
        assert_eq!(
            (r.outcome, r.status_code, r.usage_final, u.provider_cost),
            (outcome, Some(200), usage_final, Some(0.4)),
            "{name}"
        );
        assert_eq!(
            [
                u.input_tokens,
                u.cached_input_tokens(),
                u.output_tokens,
                u.total_tokens
            ],
            counts,
            "{name}"
        );
    }
    Ok(())
}
