// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests for N-target Stage pools with the generated categorical judge.

use serde_json::{Value, json};
use switchyard_protocol::{Request, text_request};
use switchyard_runner::Runner;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn chat_completion(model: &str, content: &str) -> Value {
    json!({
        "id": "response",
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop"
        }]
    })
}

fn config_for(base_url: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.local]
format = "openai_chat"
base_url = "{base_url}/v1"
max_retries = 0

[targets.small]
id = "small"
llm_client = "local"

[targets.medium_a]
id = "medium_a"
llm_client = "local"

[targets.medium_b]
id = "medium_b"
llm_client = "local"

[targets.large]
id = "large"
llm_client = "local"

[targets.judge]
id = "judge"
llm_client = "local"

[routes.agent]
id = "agent"
type = "stage_router"
efficient_target = "small"
capable_target = "large"
picker = "efficient_first"
confidence_threshold = 1.0
capable_hold_turns = 0

[routes.agent.pool]
targets = ["small", "medium_a", "medium_b", "large"]
positions = [0.0, 0.2, 0.8, 1.0]

[routes.agent.classifier]
target = "judge"
"#
    )
}

#[tokio::test]
async fn four_target_stage_pool_routes_valid_verdicts_and_falls_open_on_invalid_verdicts()
-> Result<(), Box<dyn std::error::Error>> {
    let cases = [
        (r#"{"target":"target_0","reason":"trivial"}"#, "small"),
        (r#"{"target":"target_1","reason":"simple"}"#, "medium_a"),
        (r#"{"target":"target_2","reason":"moderate"}"#, "medium_b"),
        (r#"{"target":"target_3","reason":"hard"}"#, "large"),
        // Invalid verdicts fall open to the efficient_first picker default (`small`).
        (r#"{"target":"unknown","reason":"bad enum"}"#, "small"),
        ("not json at all", "small"),
    ];

    for (verdict, expected_target) in cases {
        let server = MockServer::start().await;
        let runner = Runner::from_toml(&config_for(&server.uri()))?;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({ "model": "judge" })))
            .and(|request: &wiremock::Request| {
                let body: Value = request.body_json().expect("valid JSON judge request");
                body["response_format"]["json_schema"]["schema"]["properties"]["target"]["enum"]
                    == json!(["target_0", "target_1", "target_2", "target_3"])
            })
            .respond_with(
                ResponseTemplate::new(200).set_body_json(chat_completion("judge", verdict)),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({ "model": expected_target })))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(chat_completion(expected_target, expected_target)),
            )
            .expect(1)
            .mount(&server)
            .await;

        let route = runner.route("agent").expect("configured route");
        let outcome = route
            .execute(
                Request {
                    llm_request: text_request(None, "Help with the build"),
                    ..Default::default()
                },
                None,
            )
            .await?;

        assert_eq!(
            outcome.selected_model.as_str(),
            expected_target,
            "verdict={verdict}"
        );
        server.verify().await;
    }

    Ok(())
}
