// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Attempt observers belong to an execution, even when its route and clients are shared.

use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::json;
use switchyard_observability::{RequestAccounting, RunObservation};
use switchyard_protocol::{AttemptOutcome, CallPurpose, Request, RequestUsageContext};
use switchyard_runner::Runner;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{method, path},
};

#[tokio::test]
async fn shared_route_keeps_concurrent_request_observers_separate()
-> Result<(), Box<dyn std::error::Error>> {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "provider/model",
            "choices": [{"index":0, "message":{"role":"assistant", "content":"ok"}, "finish_reason":"stop"}],
            "usage": {"prompt_tokens":10, "completion_tokens":2, "total_tokens":12}
        })))
        .expect(3)
        .mount(&upstream)
        .await;
    let runner = Runner::from_toml(&format!(
        r#"
schema_version = 1
[llm_clients.local]
format = "openai_chat"
base_url = "{}/v1"
max_retries = 0
[targets.fast]
id = "provider/model"
llm_client = "local"
[routes.default]
id = "route"
type = "passthrough"
target = "fast"
"#,
        upstream.uri()
    ))?;
    let route = runner.route("route").ok_or("missing route")?;
    let left = Arc::new(Mutex::new(Vec::new()));
    let right = Arc::new(Mutex::new(Vec::new()));
    let context = |records: &Arc<Mutex<Vec<_>>>| {
        let records = Arc::clone(records);
        RequestUsageContext::new(Arc::new(move |record| records.lock().push(record)))
    };
    let left_context = context(&left);
    let right_context = context(&right);
    let left_id = left_context.request_id.clone();
    let right_id = right_context.request_id.clone();
    let session_calls = Arc::new(Mutex::new(Vec::new()));
    let captured_calls = Arc::clone(&session_calls);
    let observations = Arc::new(Mutex::new(Vec::new()));
    let captured_observations = Arc::clone(&observations);
    let (left_result, right_result) = tokio::join!(
        route.execute_with_session_observer(
            Request::default(),
            RequestAccounting {
                run: Some(Arc::new(move |event| captured_observations
                    .lock()
                    .push(event))),
                attempts: Some(left_context),
            },
            Some(Arc::new(move |call| captured_calls.lock().push(call))),
        ),
        route.execute(
            Request::default(),
            RequestAccounting {
                run: None,
                attempts: Some(right_context),
            }
        ),
    );
    left_result?;
    right_result?;
    // Using the original API must not retain either execution's callback.
    route.execute(Request::default(), None).await?;
    let usage = route.usage_stats().snapshot().ok_or("missing counters")?;
    assert_eq!(usage.total.attempts, 1);
    assert_eq!(usage.models["provider/model"].output.known, 2);
    assert_eq!(usage.total.reported.total_usd, None);
    assert_ne!(left_id, right_id);
    assert_eq!(session_calls.lock().len(), 1);
    let calls = observations.lock();
    let answer = calls
        .iter()
        .find_map(|event| match event {
            RunObservation::AnswerCall(call) => Some(call),
            _ => None,
        })
        .ok_or("no answer observation")?;
    assert_eq!(
        answer.logical_call_id.as_deref(),
        Some(left.lock()[0].logical_call_id.as_str())
    );
    assert_eq!(
        session_calls.lock()[0].observed.outcome.logical_call_id,
        answer.logical_call_id
    );
    for (records, expected_id) in [(&left, &left_id), (&right, &right_id)] {
        let records = records.lock();
        assert_eq!(records.len(), 1);
        let record = &records[0];
        assert_eq!(&record.request_id, expected_id);
        assert_eq!(
            record.target.as_ref().map(|target| target.as_str()),
            Some("fast")
        );
        assert_eq!(record.provider_model.as_str(), "provider/model");
        assert_eq!(record.purpose, CallPurpose::Answer);
        assert_eq!(record.outcome, AttemptOutcome::Success);
        assert_eq!(
            record.usage.as_ref().and_then(|usage| usage.input_tokens),
            Some(10)
        );
        assert!(record.usage_final);
    }
    Ok(())
}
