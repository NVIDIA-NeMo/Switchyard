// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Caller-managed session state contracts on [`AlgorithmFactory`] handles.

use futures_util::StreamExt;
use libsy::{State, Step};
use switchyard_protocol::{
    ContentBlock, LlmRequest, Message, Metadata, ModelId, Request, Role, ToolCall, ToolResult,
    text_request,
};
use switchyard_runner::AlgorithmFactory;

const DEPLOYMENT: &str = r#"
schema_version = 1
[llm_clients.answers]
format = "openai_chat"
base_url = "https://example.test/v1"
api_key_env = "SWITCHYARD_FACTORY_TEST_KEY_THAT_IS_NOT_SET"
[targets]
fast = { id = "upstream/fast", llm_client = "answers" }
capable = { id = "upstream/capable", llm_client = "answers" }
[decision_clients.judge]
format = "openai_decisions"
endpoint = "https://example.test/v1/decisions"
api_key_env = "SWITCHYARD_FACTORY_TEST_KEY_THAT_IS_NOT_SET"
timeout_ms = 2000
[decision_targets.judge]
id = "upstream/judge"
decision_client = "judge"
[routes.parent]
id = "public/main"
type = "passthrough"
target = "fast"
[routes.parent.subagents]
type = "passthrough"
target = "capable"
"#;

#[tokio::test]
async fn configured_algorithm_carries_host_state_across_handles_and_rejects_cache_aware() {
    let toml = r#"
schema_version = 1

[llm_clients.standard]
format = "openai_chat"
base_url = "https://standard.invalid/v1"
api_key_env = "SWITCHYARD_FACTORY_UNUSED_KEY"

[targets]
fast = { id = "provider/fast", llm_client = "standard" }
balanced = { id = "provider/balanced", llm_client = "standard" }
capable = { id = "provider/capable", llm_client = "standard" }

[routes.pooled]
id = "switchyard/pooled"
type = "stage_router"
efficient_target = "fast"
capable_target = "capable"
picker = "efficient_first"
confidence_threshold = 0.5
hold_turns = 2

[routes.pooled.pool]
targets = ["fast", "balanced", "capable"]

[routes.cached]
id = "switchyard/cached"
type = "stage_router"
efficient_target = "fast"
capable_target = "capable"
picker = "efficient_first"
confidence_threshold = 0.5
cache_aware = true
"#;

    let mut pod_a = AlgorithmFactory::from_toml(toml)
        .expect("deployment should parse")
        .build_configured()
        .expect("configured handles should build");
    let mut pod_b = AlgorithmFactory::from_toml(toml)
        .expect("deployment should parse")
        .build_configured()
        .expect("configured handles should build");

    let cached = pod_a.remove("switchyard/cached").expect("cached route");
    assert!(!cached.supports_host_state());
    let mut rejected = cached
        .run_stream_with_host_state(Request::default(), State::default())
        .expect("eligibility check should pass before stream item");
    let err: libsy::LibsyError = match rejected.next().await {
        Some(Err(err)) => err,
        _ => panic!("cache_aware stage_router must reject caller-managed state"),
    };
    assert!(
        err.to_string().contains("tracks completed calls"),
        "unexpected error: {err}"
    );

    let pooled_a = pod_a.remove("switchyard/pooled").expect("pooled route");
    let pooled_b = pod_b.remove("switchyard/pooled").expect("pooled route");
    assert!(pooled_a.supports_host_state());

    let session_meta = Some(Metadata {
        session_id: Some("sess-pool-1".to_string()),
        ..Metadata::default()
    });
    let opening_req = Request {
        llm_request: text_request(Some("switchyard/pooled".to_string()), "implement feature"),
        metadata: session_meta.clone(),
        ..Request::default()
    };
    let mut s1 = pooled_a
        .run_stream_with_host_state(opening_req, State::default())
        .expect("opening stream");
    let Some(Ok(Step::Done(opening))) = s1.next().await else {
        panic!("expected Done step on opening turn");
    };
    assert_eq!(opening.selected_model_ids[0], ModelId::from("balanced"));

    let failed_tool_req = Request {
        llm_request: LlmRequest {
            model: Some("switchyard/pooled".to_string()),
            messages: vec![
                Message::new(
                    Role::User,
                    vec![ContentBlock::Text {
                        text: "implement feature".to_string(),
                    }],
                ),
                Message::new(
                    Role::Assistant,
                    vec![ContentBlock::ToolCall(ToolCall {
                        id: "call-1".to_string(),
                        name: "Bash".to_string(),
                        arguments: serde_json::json!({"command": "cargo test"}),
                    })],
                ),
                Message::new(
                    Role::Tool,
                    vec![ContentBlock::ToolResult(ToolResult {
                        tool_call_id: "call-1".to_string(),
                        content: vec![ContentBlock::Text {
                            text: "fatal runtime error: out of memory".to_string(),
                        }],
                        is_error: Some(true),
                    })],
                ),
            ],
            ..LlmRequest::default()
        },
        metadata: session_meta.clone(),
        ..Request::default()
    };
    let mut s2 = pooled_a
        .run_stream_with_host_state(failed_tool_req, opening.state)
        .expect("escalation stream");
    let Some(Ok(Step::Done(escalated))) = s2.next().await else {
        panic!("expected Done step after critical failure");
    };
    assert_eq!(escalated.selected_model_ids[0], ModelId::from("capable"));

    let benign_tool_req = Request {
        llm_request: LlmRequest {
            model: Some("switchyard/pooled".to_string()),
            messages: vec![
                Message::new(
                    Role::User,
                    vec![ContentBlock::Text {
                        text: "implement feature".to_string(),
                    }],
                ),
                Message::new(
                    Role::Assistant,
                    vec![ContentBlock::ToolCall(ToolCall {
                        id: "call-2".to_string(),
                        name: "Bash".to_string(),
                        arguments: serde_json::json!({"command": "echo ok"}),
                    })],
                ),
                Message::new(
                    Role::Tool,
                    vec![ContentBlock::ToolResult(ToolResult {
                        tool_call_id: "call-2".to_string(),
                        content: vec![ContentBlock::Text {
                            text: "ok".to_string(),
                        }],
                        is_error: Some(false),
                    })],
                ),
            ],
            ..LlmRequest::default()
        },
        metadata: session_meta,
        ..Request::default()
    };

    let mut s3 = pooled_b
        .run_stream_with_host_state(benign_tool_req.clone(), State::default())
        .expect("fresh stream on pod_b");
    let Some(Ok(Step::Done(fresh))) = s3.next().await else {
        panic!("expected Done step on fresh pod_b");
    };
    assert_eq!(fresh.selected_model_ids[0], ModelId::from("balanced"));

    let mut s4 = pooled_b
        .run_stream_with_host_state(benign_tool_req, escalated.state)
        .expect("resumed stream on pod_b");
    let Some(Ok(Step::Done(resumed))) = s4.next().await else {
        panic!("expected Done step on resumed pod_b");
    };
    assert_eq!(resumed.selected_model_ids[0], ModelId::from("capable"));

    let task_scoped_toml = format!(
        "{DEPLOYMENT}\n[routes.parent.eligibility]\nscope = \"task\"\nrequire_explicit_requirements = false\n"
    );
    let task_handle = AlgorithmFactory::from_toml(&task_scoped_toml)
        .expect("task-scoped deployment should parse")
        .build_configured()
        .expect("task-scoped handle should build")
        .remove("public/main")
        .expect("route should exist");
    assert!(!task_handle.supports_host_state());
    let task_err =
        match task_handle.run_stream_with_host_state(Request::default(), State::default()) {
            Err(err) => err,
            Ok(_) => panic!("task-scoped eligibility must reject caller-managed state"),
        };
    assert!(
        task_err
            .to_string()
            .contains("task-scoped target eligibility"),
        "unexpected error: {task_err}"
    );
}
