// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use switchyard_protocol::text_request;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{method, path},
};

fn runtime(server: &MockServer, format: &str) -> SwitchyardRuntime {
    let catalog = tempfile::Builder::new().suffix(".toml").tempfile().unwrap();
    std::fs::write(
        catalog.path(),
        "[[prices]]\nmodels=['decision/model']\ninput=2\noutput=5\ncache_read=0\ncache_write=0\n",
    )
    .unwrap();
    let config = serde_json::from_value::<SwitchyardConfig>(serde_json::json!({
        "pricing_file": catalog.path(),
        "switchyard_config": {
            "schema_version": 1,
            "llm_clients": {"local": {"format": "openai_chat", "base_url": format!("{}/v1",server.uri())}},
            "targets": {"answer": {"id": "answer/model", "llm_client": "local"}, "other": {"id":"other/model","llm_client":"local"}},
            "decision_clients": {"judge": {"format":format, "endpoint":format!("{}/decisions",server.uri()), "api_key_env":"CARGO_PKG_NAME", "timeout_ms":1000}},
            "decision_targets": {"judge": {"id":"decision/model", "decision_client":"judge"}},
            "routes": {"default": {
                "id": "switchyard/default", "type": "llm_classifier", "classifier_target":"judge",
                "strong_target":"answer", "weak_target":"other", "fail_open":false,
                "decision": {"cutoff":0.5, "apply_cutoff_to":"capable_first", "choices":[{"id":"capable_first","description":"Capable"},{"id":"efficient_first","description":"Efficient"}], "instructions":"Choose"}
            }}
        }
    })).unwrap();
    SwitchyardRuntime::new(config).unwrap()
}

async fn run_decision(
    server: &MockServer,
    format: &str,
    status: u16,
    body: Json,
    header: Option<&'static str>,
) -> (Result<Json, String>, Json) {
    let mut response = ResponseTemplate::new(status).set_body_json(body);
    if let Some(value) = header {
        response = response.insert_header("x-litellm-response-cost", value);
    }
    Mock::given(method("POST"))
        .and(path("/decisions"))
        .respond_with(response)
        .expect(1)
        .mount(server)
        .await;
    let request = Request {
        llm_request: text_request(Some("switchyard/default".into()), "private prompt"),
        ..Default::default()
    };
    let output = runtime(server, format)
        .execute_buffered(WireFormat::OpenAiChat, request)
        .await;
    let mut marks = output.events.into_iter().filter_map(|event| match event {
        RoutingEvent::Mark(mark) if mark.name == "switchyard.routing.decision_call" => {
            Some(mark.data)
        }
        _ => None,
    });
    let mark = marks.next().expect("missing decision mark");
    assert!(marks.next().is_none(), "duplicate decision mark");
    (output.result, mark)
}

#[tokio::test]
async fn decision_cost_uses_configured_rates_and_preserves_reported_zero() {
    let tokens = json!({"input_tokens":10,"output_tokens":2,"total_tokens":12,
        "input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},
        "output_tokens_details":{"reasoning_tokens":0}});
    let both = &["system_one", "openai_decisions"][..];
    let system_one = &["system_one"][..];
    let openai = &["openai_decisions"][..];
    for (formats, usage, header, source, amount) in [
        (
            system_one,
            tokens.clone(),
            None,
            json!("estimated"),
            json!(0.00003),
        ),
        (
            system_one,
            json!({"provider_cost":0.0}),
            Some("0.03"),
            json!("provider_reported"),
            json!(0.0),
        ),
        (
            system_one,
            json!({"provider_cost":0.02}),
            Some("0.03"),
            json!("provider_reported"),
            json!(0.02),
        ),
        (system_one, json!({}), None, Json::Null, Json::Null),
        (
            both,
            tokens.clone(),
            Some("0.03"),
            json!("provider_reported"),
            json!(0.03),
        ),
        (
            both,
            tokens.clone(),
            Some("0"),
            json!("provider_reported"),
            json!(0.0),
        ),
        (
            openai,
            tokens,
            Some("NaN"),
            json!("estimated"),
            json!(0.00003),
        ),
    ] {
        for &format in formats {
            let server = MockServer::start().await;
            let answers = if format == "system_one" {
                json!({"route":{"type":"choice","choice":"capable_first","confidence":1.0,
                "probabilities":{"capable_first":1.0,"efficient_first":0.0}}})
            } else {
                json!([{"type":"choice","name":"route","choice":"capable_first","confidence":1.0,
                "probabilities":[{"value":"capable_first","probability":1.0},{"value":"efficient_first","probability":0.0}]}])
            };
            let body = json!({"model":"decision/model","answers":answers,"usage":usage});
            Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model":"answer/model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
        }))).mount(&server).await;
            let (result, mark) = run_decision(&server, format, 200, body, header).await;
            result.expect("successful classifier response");
            assert_eq!(mark["outcome"], "ok");
            assert_eq!(mark["selected_model"], "decision/model");
            assert_eq!(mark["cost"]["usd"], amount);
            assert_eq!(mark["cost"]["source"], source);
            assert!(!mark.to_string().contains("private prompt"));
        }
    }
}

#[tokio::test]
async fn failed_classifier_preserves_billing_evidence_on_one_decision_mark() {
    for format in ["system_one", "openai_decisions"] {
        for (status, body, header, expected, source) in [
            (
                503,
                json!({"usage":{"provider_cost":0.02}}),
                Some("0.09"),
                json!(0.02),
                json!("provider_reported"),
            ),
            (
                503,
                json!({"usage":{"provider_cost":0.0}}),
                Some("0.09"),
                json!(0.0),
                json!("provider_reported"),
            ),
            (
                503,
                json!({"error":"busy"}),
                Some("0.03"),
                json!(0.03),
                json!("provider_reported"),
            ),
            (
                200,
                json!({"answers":null,"usage":{"input_tokens":10,"output_tokens":2}}),
                None,
                json!(0.00003),
                json!("estimated"),
            ),
            (
                200,
                json!({"answers":null,"usage":{"cost":0.07}}),
                None,
                json!(0.07),
                json!("provider_reported"),
            ),
            (
                503,
                json!({"usage":{"input_tokens":10}}),
                Some("NaN"),
                Json::Null,
                Json::Null,
            ),
            (503, json!({"error":"busy"}), None, Json::Null, Json::Null),
        ] {
            let server = MockServer::start().await;
            let input = body.pointer("/usage/input_tokens").cloned();
            let (result, mark) = run_decision(&server, format, status, body, header).await;
            assert!(result.is_err());
            assert_eq!(mark["outcome"], "error");
            assert_eq!(mark["cost"]["usd"], expected, "{format} {status}");
            assert_eq!(mark["cost"]["source"], source);
            assert_eq!(mark["usage_final"], false);
            if let Some(input) = input {
                assert_eq!(mark["usage"]["input_tokens"], input);
            }
        }
    }
}
