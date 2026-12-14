// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::Duration;

use serde_json::json;
use switchyard_llm_client::{LlmClientError, OpenAiDecisionClient, SystemOneClient};
use switchyard_protocol::{DecisionRequest, RoutedDecisionClient};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

#[tokio::test]
async fn decision_charge_precedence_is_independent_of_the_outcome() {
    let server = MockServer::start().await;
    let endpoint = server.uri().parse::<reqwest::Url>().unwrap();
    let timeout = Duration::from_secs(2);
    let system_one = SystemOneClient::new(endpoint.clone(), "fixture".into(), timeout).unwrap();
    let openai = OpenAiDecisionClient::new(endpoint, "fixture".into(), timeout).unwrap();
    let request: DecisionRequest = serde_json::from_value(json!({
        "model": "judge", "input": "evaluate",
        "questions": {"q": {"instructions": "Is it safe?", "kind": {"type": "boolean", "data": {}}}}
    }))
    .unwrap();

    for (name, client, answers) in [
        (
            "system_one",
            &system_one as &dyn RoutedDecisionClient,
            json!({"q": {"type": "refusal"}}),
        ),
        ("openai", &openai, json!([{"name": "q", "type": "refusal"}])),
    ] {
        for (charges, header, expected) in [
            (json!({"provider_cost": 0.02}), Some("0.03"), Some(0.02)),
            (json!({"provider_cost": 0}), Some("0.03"), Some(0.0)),
            (json!({"provider_cost": 0.02}), None, Some(0.02)),
            (json!({"provider_cost": -1}), Some("0.03"), Some(0.03)),
            (json!({"provider_cost": -1}), None, None),
            (json!({"cost": 0.02}), Some("0.03"), Some(0.02)),
            (json!({"cost": 0}), Some("0.03"), Some(0.0)),
            (json!({"cost": "invalid"}), Some("0.03"), Some(0.03)),
            (
                json!({"provider_cost": -1, "cost": 0.02}),
                Some("0.03"),
                Some(0.02),
            ),
            (json!({}), Some("0"), Some(0.0)),
            (json!({}), Some("NaN"), None),
            (json!({}), None, None),
        ] {
            for outcome in ["success", "rejected", "http_error"] {
                let mut usage = json!({
                    "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
                    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0}
                });
                usage
                    .as_object_mut()
                    .unwrap()
                    .extend(charges.as_object().unwrap().clone());
                let answers = if outcome == "rejected" {
                    match name {
                        "system_one" => json!({"unexpected": {"type": "refusal"}}),
                        _ => json!([{"name": "unexpected", "type": "refusal"}]),
                    }
                } else {
                    answers.clone()
                };
                let mut template =
                    ResponseTemplate::new(if outcome == "http_error" { 503 } else { 200 })
                        .set_body_json(
                            json!({"model": "judge", "answers": answers, "usage": usage}),
                        );
                if let Some(header) = header {
                    template = template.insert_header("x-litellm-response-cost", header);
                }
                Mock::given(method("POST"))
                    .respond_with(template)
                    .expect(1)
                    .mount(&server)
                    .await;
                // Each call must replace any evidence left by an earlier call.
                let mut error_usage = Some(switchyard_protocol::Usage {
                    provider_cost: Some(99.0),
                    ..Default::default()
                });
                let result = client
                    .call_with_error_usage(request.clone(), &mut error_usage)
                    .await;
                let usage = match outcome {
                    "success" => {
                        assert!(error_usage.is_none());
                        result.unwrap().usage
                    }
                    "rejected" => {
                        assert!(matches!(
                            result,
                            Err(LlmClientError::ResponseTranslation(_))
                        ));
                        error_usage.unwrap()
                    }
                    _ => {
                        assert!(
                            matches!(result, Err(LlmClientError::UpstreamHttp { status, .. }) if status.as_u16() == 503)
                        );
                        error_usage.unwrap()
                    }
                };
                assert_eq!(
                    usage.provider_cost, expected,
                    "{name}: {outcome}, charges={charges}, header={header:?}"
                );
                assert_eq!(usage.input_tokens, Some(10));
                assert_eq!(usage.output_tokens, Some(2));
                server.verify().await;
                server.reset().await;
            }
        }
    }
}

#[tokio::test]
async fn decision_clients_retain_usage_without_changing_the_outcome() {
    let server = MockServer::start().await;
    let endpoint = server.uri().parse::<reqwest::Url>().unwrap();
    let timeout = Duration::from_secs(2);
    let system_one = SystemOneClient::new(endpoint.clone(), "fixture".into(), timeout).unwrap();
    let openai = OpenAiDecisionClient::new(endpoint, "fixture".into(), timeout).unwrap();
    let request: DecisionRequest = serde_json::from_value(json!({
        "model": "judge", "input": "evaluate",
        "questions": {"q": {"instructions": "Is it safe?", "kind": {"type": "boolean", "data": {}}}}
    }))
    .unwrap();
    let usage = json!({
        "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0}
    });

    for (client, answers) in [
        (
            &system_one as &dyn RoutedDecisionClient,
            json!({"q": {"type": "refusal"}}),
        ),
        (&openai, json!([{"name": "q", "type": "refusal"}])),
    ] {
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"model": "judge", "answers": answers, "usage": usage}))
                    .insert_header("x-litellm-response-cost", "0"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let response = client.call(request.clone()).await.unwrap();
        assert_eq!(response.usage.provider_cost, Some(0.0));
        assert_eq!(response.usage.input_tokens, Some(10));
        server.verify().await;
        server.reset().await;

        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(503)
                    .set_body_json(json!({"usage": {"provider_cost": 0.02, "input_tokens": 10}}))
                    .insert_header("x-litellm-response-cost", "0.03"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let mut error_usage = None;
        let error = client
            .call_with_error_usage(request.clone(), &mut error_usage)
            .await
            .unwrap_err();
        assert!(
            matches!(error, LlmClientError::UpstreamHttp { status, .. } if status.as_u16() == 503)
        );
        let usage = error_usage.unwrap();
        assert_eq!(usage.provider_cost, Some(0.02));
        assert_eq!(usage.input_tokens, Some(10));
        server.verify().await;
        server.reset().await;
    }
}
