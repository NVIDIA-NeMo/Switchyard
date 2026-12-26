// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decision dispatch keys preserve a configured alias only when the lane identifies one.

use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::json;
use switchyard_observability::RequestAccounting;
use switchyard_protocol::{
    AttemptOutcome, CallPurpose, Request, RequestUsageContext, text_request,
};
use switchyard_runner::Runner;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

// Multiple configured aliases may intentionally share the same decision model and client.
#[tokio::test]
async fn reports_unique_decision_aliases_and_leaves_shared_keys_unknown()
-> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .and(body_partial_json(json!({"model": "provider-judge"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "provider-judge",
            "answers": {"route": {"type": "choice", "choice": "efficient",
                "probabilities": {"capable": 0.1, "efficient": 0.9}}},
            "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}
        })))
        .mount(&server)
        .await;
    let source = format!(
        r#"
schema_version = 1
[llm_clients.answers]
format = "openai_chat"
base_url = "{endpoint}/v1"
[targets]
strong = {{ id = "strong/model", llm_client = "answers" }}
weak = {{ id = "weak/model", llm_client = "answers" }}
[decision_clients.judge]
format = "system_one"
endpoint = "{endpoint}/v1/systemone"
api_key_env = "PATH"
timeout_ms = 2000
[decision_targets.primary]
id = "provider-judge"
decision_client = "judge"
[decision_targets.secondary]
id = "provider-judge"
decision_client = "judge"
[routes.unique]
id = "unique"
type = "llm_classifier"
classifier_target = "primary"
strong_target = "strong"
weak_target = "weak"
fail_open = false
[routes.unique.decision]
cutoff = 0.4
[routes.shared]
id = "shared"
type = "composite"
classifier = {{ target = "primary", classify_trigger = "user_turn", decision = {{ cutoff = 0.4 }} }}
stage = {{ capable_target = "strong", efficient_target = "weak", confidence_threshold = 0.5 }}
efficient = {{ classifier = {{ target = "secondary", decision = {{ cutoff = 0.4 }} }} }}
"#,
        endpoint = server.uri(),
    );
    let runner = Runner::from_toml(&source)?;
    for (route_id, expected_target) in [("unique", Some("primary")), ("shared", None)] {
        let calls_before = server.received_requests().await.unwrap().len();
        let records = Arc::new(Mutex::new(Vec::new()));
        let output = Arc::clone(&records);
        let context = RequestUsageContext::new(Arc::new(move |record| output.lock().push(record)));
        runner
            .route(route_id)
            .ok_or("missing route")?
            .decide_with_observer(
                Request {
                    llm_request: text_request(None, "Route this request"),
                    ..Request::default()
                },
                RequestAccounting {
                    run: None,
                    attempts: Some(context),
                },
            )
            .await?;
        let dispatched = server.received_requests().await.unwrap().len() - calls_before;
        let records = records.lock();
        assert_eq!(
            records.len(),
            dispatched,
            "one report per {route_id} dispatch"
        );
        assert!(
            !records.is_empty(),
            "{route_id} dispatched its decision judge"
        );
        for record in records.iter() {
            assert_eq!(record.purpose, CallPurpose::Decision);
            assert_eq!(record.outcome, AttemptOutcome::Success);
            assert_eq!(
                record.target.as_ref().map(|target| target.as_str()),
                expected_target
            );
            assert_eq!(record.provider_model.as_str(), "provider-judge");
        }
    }
    Ok(())
}
