// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests decision adapter usage reporting across success, failure, and cancellation.

use std::{sync::Arc, time::Duration};

use parking_lot::Mutex;
use serde_json::{Value, json};
use switchyard_llm_client::{LlmClientError, OpenAiDecisionClient, SystemOneClient};
use switchyard_protocol::{
    AttemptOutcome, AttemptUsage, CallPurpose, CallUsageContext, DecisionRequest,
    RequestUsageContext, RoutedDecisionClient,
};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

fn adapter_client(
    system_one: bool,
    url: &str,
) -> switchyard_llm_client::Result<Box<dyn RoutedDecisionClient>> {
    let (ep, key, t) = (
        url.parse().expect("mock URL"),
        Some("k".into()),
        Duration::from_secs(2),
    );
    Ok(if system_one {
        Box::new(SystemOneClient::new(ep, key, t)?)
    } else {
        Box::new(OpenAiDecisionClient::new(ep, key, t)?)
    })
}

fn adapter_body(system_one: bool, cost: Option<f64>) -> Value {
    let (mut body, field) = if system_one {
        (
            json!({"model":"judge","answers":{"q":{"type":"noul","noul":0.7}},"usage":{"input_tokens":30,"cached_input_tokens":10,"cache_creation_input_tokens":2,"output_tokens":3,"total_tokens":45}}),
            "provider_cost",
        )
    } else {
        (
            json!({"model":"judge","answers":[{"name":"q","type":"predicate","probability":0.7}],"usage":{"input_tokens":42,"output_tokens":3,"total_tokens":45,"input_tokens_details":{"cached_tokens":10,"cache_write_tokens":2},"output_tokens_details":{"reasoning_tokens":0}}}),
            "cost",
        )
    };
    if let Some(c) = cost {
        body["usage"][field] = json!(c);
    }
    body
}

fn req(model: Option<&str>) -> DecisionRequest {
    serde_json::from_value(json!({"model":model,"input":"eval","questions":{"q":{"instructions":"safe?","kind":{"type":"boolean","data":{}}}}})).expect("valid")
}

fn observer() -> (CallUsageContext, Arc<Mutex<Vec<AttemptUsage>>>) {
    let records = Arc::new(Mutex::new(Vec::new()));
    let out = Arc::clone(&records);
    (
        RequestUsageContext::new(Arc::new(move |r| out.lock().push(r))).call(
            "target".into(),
            "judge".into(),
            CallPurpose::Decision,
        ),
        records,
    )
}

#[tokio::test]
async fn adapters_report_lifecycle_once() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    for system_one in [true, false] {
        for (status, body_cost, invalid) in [
            (200, Some(0.0), false),
            (200, None, false),
            (503, None, false),
            (200, Some(0.023), true),
        ] {
            server.reset().await;
            let unknown = status == 503;
            let mut body = if unknown {
                json!({"error":"down"})
            } else {
                adapter_body(system_one, body_cost)
            };
            if invalid {
                body["answers"] = Value::Null;
            }
            let mut tpl = ResponseTemplate::new(status).set_body_json(body);
            if !unknown {
                tpl = tpl.insert_header("x-litellm-response-cost", "0.09");
            }
            Mock::given(method("POST"))
                .respond_with(tpl)
                .expect(1)
                .mount(&server)
                .await;

            let (ctx, records) = observer();
            let res = adapter_client(system_one, &server.uri())?
                .call_with_usage_observer(req(Some("judge")), Some(ctx.clone()))
                .await;
            let outcome = if status == 200 && !invalid {
                assert!(res.is_ok());
                AttemptOutcome::Success
            } else {
                assert!(res.is_err());
                AttemptOutcome::Error
            };
            let list = records.lock();
            assert_eq!(list.len(), 1);
            let r = &list[0];
            assert_eq!(
                (
                    &r.request_id,
                    &r.logical_call_id,
                    r.purpose,
                    r.outcome,
                    r.status_code,
                    r.usage_final
                ),
                (
                    &ctx.request_id,
                    &ctx.logical_call_id,
                    CallPurpose::Decision,
                    outcome,
                    Some(status),
                    !unknown
                )
            );
            if unknown {
                assert_eq!(r.usage, None);
            } else {
                let u = r.usage.as_ref().expect("usage");
                assert_eq!(
                    (
                        u.provider_cost,
                        u.input_tokens,
                        u.cached_input_tokens(),
                        u.cache_creation_input_tokens(),
                        u.output_tokens
                    ),
                    (
                        Some(body_cost.unwrap_or(0.09)),
                        Some(30),
                        Some(10),
                        Some(2),
                        Some(3)
                    )
                );
            }
        }
        // Local validation errors skip dispatch; dropped in-flight calls report Cancelled.
        let (ctx, records) = observer();
        assert!(matches!(
            adapter_client(system_one, &server.uri())?
                .call_with_usage_observer(req(None), Some(ctx))
                .await,
            Err(LlmClientError::InvalidRequest { .. })
        ));
        assert!(records.lock().is_empty());

        server.reset().await;
        let dispatched = Arc::new(tokio::sync::Notify::new());
        let signal = Arc::clone(&dispatched);
        Mock::given(method("POST"))
            .respond_with(move |_: &wiremock::Request| {
                signal.notify_one();
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(1))
                    .set_body_json(adapter_body(system_one, Some(0.023)))
            })
            .expect(1)
            .mount(&server)
            .await;
        let (ctx, records) = observer();
        let client = adapter_client(system_one, &server.uri())?;
        let mut call = Box::pin(client.call_with_usage_observer(req(Some("judge")), Some(ctx)));
        tokio::select! { res = call.as_mut() => panic!("completed before cancel: {res:?}"), () = dispatched.notified() => {} () = tokio::time::sleep(Duration::from_secs(2)) => panic!("timed out") }
        drop(call);
        let list = records.lock();
        assert_eq!(
            (
                list.len(),
                list[0].outcome,
                list[0].status_code,
                &list[0].usage,
                list[0].usage_final
            ),
            (1, AttemptOutcome::Cancelled, None, &None, false)
        );
    }
    Ok(())
}
