// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use switchyard_protocol::text_request;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{method, path},
};

#[test]
fn decision_marks_copy_observed_usage_and_outcome() {
    let runtime = SwitchyardRuntime {
        runner: Runner::new(Vec::new()),
        translation: TranslationEngine::default(),
        redactor: Arc::default(),
    };
    let metadata = json!({"session_id":"session", "agent_id":"agent"});
    for (is_success, charge) in [
        (true, Some(0.0)),
        (false, Some(0.02)),
        (true, None),
        (false, None),
    ] {
        let usage = charge.map(|provider_cost| Usage {
            provider_cost: Some(provider_cost),
            input_tokens: Some(10),
            output_tokens: Some(2),
            total_tokens: Some(12),
            reasoning_tokens: Some(1),
            cache: Usage::cache_details(Some(3), Some(4)),
            ..Default::default()
        });
        let mut events = Vec::new();
        runtime.routing_call_events(
            &mut events,
            ModelCallObservation {
                selected_model: "decision/model".into(),
                is_success,
                duration: std::time::Duration::from_millis(25),
                usage: usage.clone(),
            },
            3,
            &metadata,
            "switchyard.routing.decision_call",
        );
        let marks = events
            .iter()
            .filter_map(|event| match event {
                RoutingEvent::Mark(mark) => Some(mark),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(marks.len(), 1);
        let mark = marks[0];
        assert_eq!(mark.name, "switchyard.routing.decision_call");
        assert_eq!(mark.data_schema().version, "1");
        assert!(matches!(mark.severity, Some(LogSeverity::Debug)));
        assert_eq!(mark.metadata, metadata);
        assert_eq!(
            mark.data,
            json!({
                "call_index":3, "call_role":"routing", "selected_model":"decision/model",
                "outcome":if is_success { "ok" } else { "error" }, "latency_ms":25.0,
                "usage":usage, "usage_final":is_success,
            })
        );
    }
}

fn runtime(server: &MockServer) -> SwitchyardRuntime {
    let config = serde_json::from_value::<SwitchyardConfig>(json!({
        "switchyard_config": {
            "schema_version": 1,
            "llm_clients": {"local": {"format": "openai_chat", "base_url": format!("{}/v1",server.uri())}},
            "targets": {"answer": {"id": "answer/model", "llm_client": "local"}, "other": {"id":"other/model","llm_client":"local"}},
            "decision_clients": {"judge": {"format":"system_one", "endpoint":format!("{}/decisions",server.uri()), "api_key_env":"CARGO_PKG_NAME", "timeout_ms":1000}},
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
async fn buffered_and_streaming_execution_emit_one_decision_mark() {
    for streaming in [false, true] {
        for fail in [false, true] {
            let server = MockServer::start().await;
            let usage = json!({"input_tokens":10,"output_tokens":2,"provider_cost":0.02});
            Mock::given(method("POST"))
                .and(path("/decisions"))
                .respond_with(
                    ResponseTemplate::new(if fail { 503 } else { 200 }).set_body_json(json!({
                        "model":"decision/model", "usage":usage,
                        "answers":{"route":{"type":"choice","choice":"capable_first",
                            "probabilities":{"capable_first":1.0,"efficient_first":0.0}}}
                    })),
                )
                .expect(1)
                .mount(&server)
                .await;
            if !fail {
                let answer = if streaming {
                    let chunk = json!({"id":"answer", "model":"answer/model", "choices":[{"index":0,
                        "delta":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":99,"completion_tokens":1,"total_tokens":100}});
                    ResponseTemplate::new(200).set_body_raw(
                        format!("data: {chunk}\n\ndata: [DONE]\n\n"),
                        "text/event-stream",
                    )
                } else {
                    ResponseTemplate::new(200).set_body_json(json!({
                        "model":"answer/model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":99,"completion_tokens":1,"total_tokens":100}
                    }))
                };
                Mock::given(method("POST"))
                    .and(path("/v1/chat/completions"))
                    .respond_with(answer)
                    .expect(1)
                    .mount(&server)
                    .await;
            }
            let mut request = Request {
                llm_request: text_request(Some("switchyard/default".into()), "private prompt"),
                ..Default::default()
            };
            request.llm_request.stream = streaming;
            let runtime = runtime(&server);
            let events = Arc::new(Mutex::new(Vec::new()));
            let captured = Arc::clone(&events);
            let emit: RoutingEventEmitter =
                Arc::new(move |event| captured.lock().unwrap().push(event));
            let succeeded = if streaming {
                let output = runtime
                    .execute_stream(WireFormat::OpenAiChat, request, Arc::clone(&emit))
                    .await;
                emit_events(&emit, output.events);
                match output.result {
                    Ok(stream) => stream
                        .collect::<Vec<_>>()
                        .await
                        .into_iter()
                        .collect::<Result<Vec<_>, _>>()
                        .is_ok(),
                    Err(_) => false,
                }
            } else {
                let output = runtime
                    .execute_buffered(WireFormat::OpenAiChat, request)
                    .await;
                emit_events(&emit, output.events);
                output.result.is_ok()
            };
            assert_eq!(succeeded, !fail);
            server.verify().await;
            let events = events.lock().unwrap();
            let marks = events
                .iter()
                .filter_map(|event| match event {
                    RoutingEvent::Mark(mark) if mark.name == "switchyard.routing.decision_call" => {
                        Some(mark)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(marks.len(), 1, "streaming={streaming}, fail={fail}");
            let mark = marks[0];
            assert_eq!(mark.data["selected_model"], "decision/model");
            assert_eq!(mark.data["usage"]["input_tokens"], 10);
            assert_eq!(mark.data["usage"]["provider_cost"], 0.02);
            assert_eq!(mark.data["outcome"], if fail { "error" } else { "ok" });
            assert_eq!(mark.data["usage_final"], !fail);
            assert!(!mark.data.to_string().contains("private prompt"));
        }
    }
}
