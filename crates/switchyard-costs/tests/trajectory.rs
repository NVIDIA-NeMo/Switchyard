// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use serde_json::{Value, json};
use switchyard_costs::{
    session::{CallAnnotations, ModelCallObservation, ObservedCall, SessionCall, SessionState},
    trajectory::{Category, EventKind},
};
use switchyard_protocol::{
    AggLlmResponse, ContentBlock, LlmRequest, Message, ResponseOutput, Role, ToolCall, ToolResult,
};

fn call(request: LlmRequest, output: Vec<ContentBlock>) -> SessionCall {
    SessionCall::new(ObservedCall {
        outcome: ModelCallObservation {
            selected_model: "model".into(),
            is_success: true,
            duration: Duration::ZERO,
            usage: None,
        },
        request: Arc::new(request),
        response: Some(Arc::new(AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content: output,
                stop_reason: None,
                url_citations: Vec::new(),
            }],
            ..AggLlmResponse::default()
        })),
    })
}

fn tool(name: &str, arguments: Value) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall {
        id: "tool".into(),
        name: name.into(),
        arguments,
    })
}

fn classify(name: &str, arguments: Value) -> CallAnnotations {
    let mut state = SessionState::new("session", Vec::new());
    state
        .append_call(call(LlmRequest::default(), vec![tool(name, arguments)]))
        .unwrap()
        .annotations()
        .clone()
}

#[test]
fn live_shell_classification_preserves_categories_and_operation_order() {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/trajectory/shell.categories.json")).unwrap();
    for case in cases {
        let annotations = classify("exec_command", json!({"cmd":case["command"]}));
        assert_eq!(
            serde_json::to_value(annotations.states.iter().min()).unwrap(),
            case["category"],
            "{}",
            case["command"]
        );
    }
    let annotations = classify(
        "exec_command",
        json!({"cmd":"rg foo src && cargo test | head -10; git add src"}),
    );
    let operations = &annotations.tools[0].operations;
    assert_eq!(
        operations.iter().map(|op| op.category).collect::<Vec<_>>(),
        vec![
            Some(Category::Exploration),
            Some(Category::Verification),
            Some(Category::Submission)
        ]
    );
    assert_eq!(operations[1].command, "cargo test | head -10");

    let annotations = classify(
        "exec_command",
        json!({"cmd":"cat <<EOF && cargo test\nhello\nEOF\n"}),
    );
    assert_eq!(
        annotations.tools[0].operations[0].command,
        "cat <<EOF\nhello\nEOF\n"
    );
    assert_eq!(annotations.tools[0].operations[1].command, "cargo test");
    for command in [
        r"rg \é src",
        r#"rg "a;b|c" src"#,
        "rg '$(touch x)' src",
        "rg '日本語' src",
    ] {
        assert_eq!(
            classify("exec_command", json!({"cmd":command})).states,
            vec![Category::Exploration]
        );
    }
}

#[test]
fn live_native_tools_use_normalized_arguments_and_working_directories() {
    for (name, arguments, expected) in [
        ("Read", json!({"file_path":"lib.rs"}), Category::Exploration),
        (
            "Write",
            json!({"file_path":"/tmp/script.py"}),
            Category::ExperimentMeasurement,
        ),
        (
            "Write",
            json!({"file_path":"/tmp/project/script.py", "cwd":"/tmp/project"}),
            Category::ArtifactEditing,
        ),
        (
            "exec_command",
            json!({"cmd":"touch x.rs", "cwd":"/tmp/project"}),
            Category::ArtifactEditing,
        ),
        (
            "exec_command",
            json!({"cmd":"touch /tmp/script.rs", "workdir":"/repo"}),
            Category::ExperimentMeasurement,
        ),
        (
            "exec_command",
            json!({"cmd":"touch .venv/x.py", "cwd":"/repo"}),
            Category::EnvironmentSetupRepair,
        ),
        (
            "Bash",
            json!({"command":"cargo test"}),
            Category::Verification,
        ),
        ("update_plan", json!({}), Category::Orchestration),
        ("unknown-tool", json!({}), Category::UnclassifiedTool),
    ] {
        assert_eq!(classify(name, arguments).states, vec![expected], "{name}");
    }
    for (patch, category, description) in [
        (
            "*** Begin Patch\n*** Update File: src/lib.rs\n*** End Patch",
            Category::ArtifactEditing,
            "apply_patch: Edit src/lib.rs",
        ),
        (
            "*** Begin Patch\n*** Add File: /tmp/x.rs\n+x\n*** End Patch",
            Category::ExperimentMeasurement,
            "apply_patch: Create /tmp/x.rs",
        ),
        (
            "--- a/old.rs\n+++ b/new.rs\n",
            Category::ArtifactEditing,
            "apply_patch: Edit new.rs",
        ),
    ] {
        let annotations = classify("apply_patch", json!({"input":patch}));
        assert_eq!(annotations.states, vec![category]);
        assert_eq!(annotations.tools[0].operations[0].command, description);
    }
}

#[test]
fn live_tool_results_preserve_status_output_and_process_sessions() {
    for (text, is_error, status, body, process_session) in [
        (
            "Process exited with code 0\nOutput:\nhello",
            None,
            "Success",
            "hello",
            None,
        ),
        (
            "Exit code: -1\nOutput:\nfailed",
            None,
            "Failure, exit code -1",
            "failed",
            None,
        ),
        (
            "apply_patch verification failed: missing file",
            None,
            "Failure",
            "apply_patch verification failed: missing file",
            None,
        ),
        (
            "Process running with session ID 42\nOutput:\n",
            None,
            "Running",
            "",
            Some("42"),
        ),
        (
            "plain output\nExit code: 0",
            None,
            "Unknown",
            "plain output\nExit code: 0",
            None,
        ),
        (
            "Exit code: 1\nOutput:\nfile contents",
            Some(false),
            "Success",
            "Exit code: 1\nOutput:\nfile contents",
            None,
        ),
        (
            "Exit code 1\nfailed",
            Some(true),
            "Failure, exit code 1",
            "failed",
            None,
        ),
    ] {
        let mut state = SessionState::new("session", Vec::new());
        state
            .append_call(call(
                LlmRequest::default(),
                vec![tool("exec_command", json!({"cmd":"cargo test"}))],
            ))
            .unwrap();
        let request = LlmRequest {
            messages: vec![Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "tool".into(),
                    content: vec![ContentBlock::Text { text: text.into() }],
                    is_error,
                })],
            )],
            ..LlmRequest::default()
        };
        let call = state.append_call(call(request, Vec::new())).unwrap();
        let event = call
            .annotations()
            .events
            .iter()
            .find(|event| event.kind == EventKind::Result)
            .unwrap();
        let result = event.result.as_ref().unwrap();
        assert_eq!((&*result.0, &*result.1), (status, body));
        assert_eq!(event.session_id.as_deref(), process_session);
    }
}
