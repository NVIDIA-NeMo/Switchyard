// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};
use switchyard_protocol::{
    ContentBlock, Message, Metadata, Request, Role, ToolCall, ToolResult, text_request,
};
use switchyard_runner::Runner;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn config(endpoint: &str) -> String {
    format!(
        r#"
schema_version = 1
[llm_clients.answers]
format = "openai_chat"
base_url = "{endpoint}/v1"
[targets]
capable = {{ id = "capable/model", llm_client = "answers" }}
efficient = {{ id = "efficient/model", llm_client = "answers" }}
[decision_clients.d3]
format = "system_one"
endpoint = "{endpoint}/v1/systemone"
api_key_env = "SWITCHYARD_HANDOFF_TEST_KEY"
timeout_ms = 2000
[decision_targets.d3]
id = "d3-nano-lora-checkpoint-400"
decision_client = "d3"
[routes.handoff]
id = "switchyard/handoff"
type = "handoff"
capable_target = "capable"
efficient_target = "efficient"
judge_target = "d3"
"#
    )
}

fn request() -> Request {
    let mut request = Request {
        llm_request: text_request(None, "Fix the parser"),
        metadata: Some(Metadata {
            session_id: Some("session".into()),
            ..Default::default()
        }),
        ..Default::default()
    };
    request.llm_request.messages.extend([
        Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolCall(ToolCall {
                id: "call-1".into(),
                name: "bash".into(),
                arguments: json!({"command": "cat parser.py"}),
            })],
        ),
        Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: "call-1".into(),
                content: vec![ContentBlock::Text {
                    text: "parser code".into(),
                }],
                is_error: None,
            })],
        ),
    ]);
    request
}

fn answer(model: &str) -> Value {
    json!({"id":"answer", "object":"chat.completion", "model":model,
        "choices":[{"index":0,"message":{"role":"assistant","content":"Done"},"finish_reason":"stop"}]})
}

#[tokio::test]
async fn handoff_uses_existing_system_one_transport_and_preserves_actor_history()
-> Result<(), Box<dyn std::error::Error>> {
    // One test owns this variable; production configuration also uses a named secret.
    unsafe {
        std::env::set_var("SWITCHYARD_HANDOFF_TEST_KEY", "test-only");
    }
    for (case, object_state) in [
        ("ready", false),
        ("context", false),
        ("refusal", false),
        ("ready", true),
        ("tie", true),
        ("context", true),
        ("refusal", true),
    ] {
        let server = MockServer::start().await;
        let model = if object_state {
            "nemotron-lora-checkpoint-300"
        } else {
            "d3-nano-lora-checkpoint-400"
        };
        let mut source = config(&server.uri()).replace("d3-nano-lora-checkpoint-400", model);
        if object_state {
            source.push_str("state_format = \"json_object\"\n");
        }
        let runner = Runner::from_toml(&source)?;
        let response = match case {
            "tie" => ResponseTemplate::new(200)
                .set_body_json(json!({"answers":{"handoff":{"type":"noul","noul":0.5}}})),
            "context" => ResponseTemplate::new(400)
                .set_body_json(json!({"error":{"code":"context_length_exceeded"}})),
            "refusal" => ResponseTemplate::new(200)
                .set_body_json(json!({"answers":{"handoff":{"type":"refusal"}}})),
            _ => ResponseTemplate::new(200)
                .set_body_json(json!({"answers":{"handoff":{"type":"noul","noul":0.8}}})),
        };
        Mock::given(method("POST")).and(path("/v1/systemone"))
            .and(body_partial_json(json!({"model":model,
                "questions":{"handoff":{"type":"noul", "criteria":{
                    "false":"HANDOFF_NOT_READY: pivotal uncertainty remains.",
                    "true":"HANDOFF_READY: the grounded approach can be executed by a capable smaller agent."
                }}}})))
            .respond_with(response).expect(1).mount(&server).await;
        let target = if case == "ready" {
            "efficient/model"
        } else {
            "capable/model"
        };
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({"model":target})))
            .respond_with(ResponseTemplate::new(200).set_body_json(answer(target)))
            .expect(1)
            .mount(&server)
            .await;
        let result = runner
            .route("switchyard/handoff")
            .unwrap()
            .execute(request(), None)
            .await?;
        assert_eq!(
            runner
                .route("switchyard/handoff")
                .unwrap()
                .provider_model(&result.selected_model),
            target
        );
        let requests = server.received_requests().await.unwrap();
        let decision: Value = serde_json::from_slice(&requests[0].body)?;
        let state: Value = if object_state {
            assert!(decision["state"].is_object());
            let keys: Vec<_> = decision["state"]["history"][0]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(keys, ["role", "content"]);
            decision["state"].clone()
        } else {
            serde_json::from_str(decision["state"].as_str().unwrap())?
        };
        assert_eq!(
            decision["questions"]["handoff"]["instructions"],
            include_str!("../../libsy/src/prompts/handoff/instructions.txt").trim_end()
        );
        assert!(
            state["history"][0]["content"]
                .as_str()
                .unwrap()
                .contains("parser code")
        );
        let actor: Value = serde_json::from_slice(&requests[1].body)?;
        assert_eq!(actor["messages"][0]["content"], "Fix the parser");
        assert_eq!(actor["messages"][1]["tool_calls"][0]["id"], "call-1");
        assert_eq!(actor["messages"][2]["tool_call_id"], "call-1");
        assert_eq!(actor["messages"][2]["content"], "parser code");
        server.verify().await;
    }
    unsafe {
        std::env::remove_var("SWITCHYARD_HANDOFF_TEST_KEY");
    }
    Ok(())
}

#[tokio::test]
async fn efficient_context_overflow_retries_full_request_on_capable()
-> Result<(), Box<dyn std::error::Error>> {
    efficient_failure("context_length_exceeded", true).await
}

#[tokio::test]
async fn efficient_policy_refusal_does_not_retry_on_another_model()
-> Result<(), Box<dyn std::error::Error>> {
    efficient_failure("content_policy_violation", false).await
}

async fn efficient_failure(
    code: &str,
    should_fallback: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    // This separate name avoids changing another test's environment.
    let key = format!("SWITCHYARD_HANDOFF_FAILURE_TEST_{}", code.to_uppercase());
    let source = config(&server.uri()).replace("SWITCHYARD_HANDOFF_TEST_KEY", &key);
    unsafe {
        std::env::set_var(&key, "test-only");
    }
    let runner = Runner::from_toml(&source)?;
    unsafe {
        std::env::remove_var(&key);
    }
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"answers":{"handoff":{"type":"noul","noul":0.8}}})),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model":"efficient/model"})))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error":{"code":code}})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model":"capable/model"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(answer("capable/model")))
        .expect(if should_fallback { 1 } else { 0 })
        .mount(&server)
        .await;
    let result = runner
        .route("switchyard/handoff")
        .unwrap()
        .execute(request(), None)
        .await;
    if !should_fallback {
        assert!(result.is_err());
        server.verify().await;
        return Ok(());
    }
    result?;
    let requests = server.received_requests().await.unwrap();
    let efficient: Value = serde_json::from_slice(&requests[1].body)?;
    let capable: Value = serde_json::from_slice(&requests[2].body)?;
    assert_eq!(efficient["messages"], capable["messages"]);
    assert_eq!(capable["model"], "capable/model");
    server.verify().await;
    Ok(())
}
