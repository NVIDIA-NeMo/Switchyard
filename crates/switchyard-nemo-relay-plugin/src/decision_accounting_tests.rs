// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::sync::{Once, mpsc};
use switchyard_protocol::text_request;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{method, path},
};
fn runtime(server: &MockServer, catalog: &std::path::Path) -> SwitchyardRuntime {
    static KEY: Once = Once::new();
    KEY.call_once(|| unsafe {
        std::env::set_var(
            "SWITCHYARD_DECISION_ACCOUNTING_TEST_KEY",
            "synthetic-decision-key",
        )
    });
    let config = serde_json::from_value::<SwitchyardConfig>(serde_json::json!({
        "pricing_file": catalog,
        "switchyard_config": {
            "schema_version": 1,
            "llm_clients": {"local": {"format": "openai_chat", "base_url": format!("{}/v1",server.uri())}},
            "targets": {"answer": {"id": "answer/model", "llm_client": "local"}, "other": {"id":"other/model","llm_client":"local"}},
            "decision_clients": {"judge": {"format":"system_one", "endpoint":format!("{}/decisions",server.uri()), "api_key_env":"SWITCHYARD_DECISION_ACCOUNTING_TEST_KEY", "timeout_ms":1000}},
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

#[tokio::test]
async fn decision_cost_uses_configured_rates_and_preserves_reported_zero() {
    let catalog = tempfile::Builder::new().suffix(".toml").tempfile().unwrap();
    std::fs::write(
        catalog.path(),
        "[[prices]]\nmodels=['decision/model']\ninput=2\noutput=5\ncache_read=0\ncache_write=0\n",
    )
    .unwrap();
    for (usage, source, amount) in [
        (
            json!({"input_tokens":10,"output_tokens":2}),
            json!("estimated"),
            json!(0.00003),
        ),
        (
            json!({"provider_cost":0.0}),
            json!("provider_reported"),
            json!(0.0),
        ),
        (json!({}), Json::Null, Json::Null),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("POST")).and(path("/decisions")).respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "answers":{"route":{"type":"choice","choice":"capable_first","confidence":1.0,"probabilities":{"capable_first":1.0,"efficient_first":0.0}}},"usage":usage
        }))).expect(1).mount(&server).await;
        Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model":"answer/model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
        }))).mount(&server).await;
        let runtime = runtime(&server, catalog.path());
        let request = Request {
            llm_request: text_request(Some("switchyard/default".into()), "private prompt"),
            ..Default::default()
        };
        let (send, receive) = mpsc::channel();
        let observer =
            runtime.accounting_observer(&request, Arc::new(move |e| send.send(e).unwrap()));
        let output = switchyard_llm_client::accounting::observe(
            observer,
            runtime.execute_buffered(WireFormat::OpenAiChat, request),
        )
        .await;
        assert!(output.result.is_ok(), "{:?}", output.result);
        let decisions: Vec<_> = receive
            .try_iter()
            .filter_map(|event| match event {
                RoutingEvent::Mark(mark) if mark.data["record"]["unit"] == "decision" => {
                    Some(mark.data)
                }
                _ => None,
            })
            .collect();
        assert_eq!(decisions.len(), 2);
        assert_eq!(decisions[0]["record"]["id"], decisions[1]["record"]["id"]);
        assert_eq!(decisions[1]["record"]["provider_model"], "decision/model");
        assert_eq!(decisions[1]["cost"]["usd"], amount);
        assert_eq!(decisions[1]["cost"]["source"], source);
        assert!(!format!("{decisions:?}").contains("private prompt"));
    }
}
