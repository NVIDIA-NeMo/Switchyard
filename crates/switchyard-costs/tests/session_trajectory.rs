// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use serde_json::{Value, json};
use switchyard_costs::{
    session::{
        CallAnnotations, Metadata, ModelCallObservation, ObservedCall, SessionCall, SessionState,
    },
    trajectory::{
        ArtifactContent, Category, ChangeKind, Event, EventKind, FileAccessKind, ToolStatus,
    },
};
use switchyard_protocol::{
    AggLlmResponse, ContentBlock, LlmRequest, LlmResponseChunk, Message, ResponseAccumulator,
    ResponseOutput, Role, StopReason, ToolCall, ToolResult, Usage,
};

fn tool(id: &str, name: &str, arguments: Value) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall {
        id: id.into(),
        name: name.into(),
        arguments,
    })
}

fn response(content: Vec<ContentBlock>, stop_reason: StopReason) -> AggLlmResponse {
    AggLlmResponse {
        model: Some("served-model".into()),
        outputs: vec![ResponseOutput {
            role: Role::Assistant,
            content,
            stop_reason: Some(stop_reason),
            url_citations: Vec::new(),
        }],
        usage: Usage {
            total_tokens: Some(12),
            ..Usage::default()
        },
        ..AggLlmResponse::default()
    }
}

fn call(request: LlmRequest, response: Option<AggLlmResponse>, turn: Option<&str>) -> SessionCall {
    let mut call = SessionCall::new(ObservedCall {
        outcome: ModelCallObservation {
            selected_model: "selected-model".into(),
            is_success: response.is_some(),
            duration: Duration::from_millis(12),
            usage: response.as_ref().map(|response| response.usage.clone()),
        },
        request: Arc::new(request),
        response: response.map(Arc::new),
    });
    call.request_metadata = Some(Metadata {
        session_id: Some("session".into()),
        turn_id: turn.map(str::to_owned),
        ..Metadata::default()
    });
    call
}

fn with_response(request: &LlmRequest, response: &AggLlmResponse) -> LlmRequest {
    let mut next = request.clone();
    next.messages.extend(
        response
            .outputs
            .iter()
            .map(|output| Message::new(output.role, output.content.clone())),
    );
    next
}

fn result_block(id: &str, text: &str, is_error: Option<bool>) -> ContentBlock {
    ContentBlock::ToolResult(ToolResult {
        tool_call_id: id.into(),
        content: vec![ContentBlock::Text { text: text.into() }],
        is_error,
    })
}

fn result(id: &str, text: &str, is_error: Option<bool>) -> Message {
    Message::new(Role::Tool, vec![result_block(id, text, is_error)])
}

fn events(call: &SessionCall, kind: EventKind) -> impl Iterator<Item = &Event> {
    call.annotations()
        .events
        .iter()
        .filter(move |event| event.kind == kind)
}

fn event(call: &SessionCall, kind: EventKind) -> &Event {
    events(call, kind).next().unwrap()
}

fn text(block: &ContentBlock) -> &str {
    match block {
        ContentBlock::Text { text } | ContentBlock::Refusal { text } => text,
        _ => panic!("expected text"),
    }
}

fn prompts(call: &SessionCall) -> Vec<&str> {
    events(call, EventKind::Prompt)
        .flat_map(|event| call.event_content(event).unwrap())
        .map(text)
        .collect()
}

fn raw_result<'a>(call: &'a SessionCall, event: &Event) -> &'a ToolResult {
    let [ContentBlock::ToolResult(result)] = call.event_content(event).unwrap() else {
        panic!("expected one tool result");
    };
    result
}

fn operations(annotations: &CallAnnotations) -> &[switchyard_costs::trajectory::Operation] {
    &annotations
        .events
        .iter()
        .find(|e| e.kind == EventKind::Tool)
        .unwrap()
        .operations
}

fn classify(name: &str, arguments: Value) -> CallAnnotations {
    let mut state = SessionState::new("session", Vec::new());
    state
        .append_call(call(
            LlmRequest::default(),
            Some(response(
                vec![tool("tool", name, arguments)],
                StopReason::ToolUse,
            )),
            None,
        ))
        .unwrap()
        .annotations()
        .clone()
}

#[test]
fn append_enriches_a_tool_cycle_without_replaying_history() {
    let mut state = SessionState::new("session", vec!["selected-model".into()]);
    let mut request = LlmRequest {
        messages: vec![Message::text(Role::User, "Fix the parser")],
        ..LlmRequest::default()
    };
    request.extensions.fields.insert(
        switchyard_protocol::codex_namespaces::TOOL_NAMESPACES_KEY.into(),
        json!({"functions__exec_command":"functions"}),
    );
    let explore = response(
        vec![
            ContentBlock::Reasoning {
                text: "Inspect first".into(),
                signature: None,
                details: Vec::new(),
            },
            ContentBlock::Text {
                text: "Reading source".into(),
            },
            tool(
                "read",
                "functions__exec_command",
                json!({"cmd":"rg parser src && cat src/lib.rs"}),
            ),
        ],
        StopReason::ToolUse,
    );
    let first = call(request.clone(), Some(explore.clone()), Some("turn"));
    let shared = first.observed.clone();
    assert!(first.annotations().events.is_empty());
    let first = state.append_call(first).unwrap();
    assert!(Arc::ptr_eq(&first.observed.request, &shared.request));
    assert!(Arc::ptr_eq(
        first.observed.response.as_ref().unwrap(),
        shared.response.as_ref().unwrap()
    ));
    let [ContentBlock::ToolCall(raw_tool)] =
        first.event_content(event(first, EventKind::Tool)).unwrap()
    else {
        panic!("expected one tool call");
    };
    assert_eq!(raw_tool.name, "functions__exec_command");
    assert!(std::ptr::eq(
        raw_tool,
        first.response_tool_calls().next().unwrap()
    ));
    assert!(std::ptr::eq(
        &first
            .event_content(event(first, EventKind::Prompt))
            .unwrap()[0],
        &first.observed.request.messages[0].content[0],
    ));
    assert_eq!(first.annotations().states, vec![Category::Exploration]);
    assert_eq!(operations(first.annotations()).len(), 2);
    assert_eq!(
        first
            .annotations()
            .events
            .iter()
            .map(|event| event.kind)
            .collect::<Vec<_>>(),
        vec![
            EventKind::Turn,
            EventKind::Prompt,
            EventKind::Model,
            EventKind::Step,
            EventKind::Step,
            EventKind::Tool,
            EventKind::Stop,
            EventKind::Usage,
        ]
    );
    assert_eq!(prompts(first), vec!["Fix the parser"]);
    assert_eq!(first.annotations().events.last().unwrap().tokens, Some(12));

    request = with_response(&request, &explore);
    request.messages.push(result(
        "read",
        "Process exited with code 0\nOutput:\nsource",
        None,
    ));
    let edit = response(
        vec![tool(
            "edit",
            "apply_patch",
            json!({"input":"*** Begin Patch\n*** Update File: src/lib.rs\n@@\n-old\n+new\n*** End Patch"}),
        )],
        StopReason::ToolUse,
    );
    let second = state
        .append_call(call(request.clone(), Some(edit.clone()), Some("turn")))
        .unwrap();
    assert_eq!(second.annotations().states, vec![Category::ArtifactEditing]);
    assert_eq!(second.annotations().events[0].kind, EventKind::Result);
    assert_eq!(
        raw_result(second, event(second, EventKind::Result)).tool_call_id,
        "read"
    );
    assert_eq!(
        event(second, EventKind::Result).status.as_deref(),
        Some("Success")
    );
    assert!(
        !second
            .annotations()
            .events
            .iter()
            .any(|event| matches!(event.kind, EventKind::Turn | EventKind::Prompt))
    );

    request = with_response(&request, &edit);
    request
        .messages
        .push(result("edit", "applied", Some(false)));
    let verify = response(
        vec![tool("read", "Bash", json!({"command":"cargo test"}))],
        StopReason::ToolUse,
    );
    let third = state
        .append_call(call(request.clone(), Some(verify.clone()), Some("turn")))
        .unwrap();
    assert_eq!(third.annotations().states, vec![Category::Verification]);
    assert_eq!(events(third, EventKind::Result).count(), 1);
    assert_eq!(
        raw_result(third, event(third, EventKind::Result)).tool_call_id,
        "edit"
    );

    request = with_response(&request, &verify);
    request
        .messages
        .push(result("read", "Exit code 1\ntest failed", Some(true)));
    request
        .messages
        .push(Message::text(Role::User, "Fix the failing test too"));
    let final_response = response(
        vec![ContentBlock::Text {
            text: "Done".into(),
        }],
        StopReason::EndTurn,
    );
    let final_call = state
        .append_call(call(
            request.clone(),
            Some(final_response.clone()),
            Some("next-turn"),
        ))
        .unwrap();
    assert_eq!(final_call.annotations().events[1].kind, EventKind::Result);
    assert_eq!(final_call.annotations().events[2].kind, EventKind::Prompt);
    let result = event(final_call, EventKind::Result);
    assert_eq!(result.origin_call_index, Some(2));
    assert_eq!(result.status.as_deref(), Some("Failure, exit code 1"));
    assert_eq!(
        text(&raw_result(final_call, result).content[0]),
        "Exit code 1\ntest failed"
    );
    assert_eq!(final_call.turn_id(), Some("next-turn"));
    assert!(final_call.annotations().states.is_empty());
    assert_eq!(
        event(final_call, EventKind::Stop).stop_reason,
        Some(StopReason::EndTurn)
    );
    assert_eq!(state.calls()[2].turn_id(), Some("turn"));

    let repeated = state
        .append_call(call(request, Some(final_response), Some("next-turn")))
        .unwrap();
    assert!(!repeated.annotations().events.iter().any(|event| matches!(
        event.kind,
        EventKind::Prompt | EventKind::Result | EventKind::Tool
    )));
    let history = state.snapshot(0..=4).unwrap();
    assert_eq!(history[0].annotations().states, vec![Category::Exploration]);
    assert_eq!(
        history[1].annotations().states,
        vec![Category::ArtifactEditing]
    );
    assert_eq!(
        history[2].annotations().states,
        vec![Category::Verification]
    );
}

#[test]
fn rejected_and_failed_calls_preserve_session_boundaries_and_evidence() {
    let mut state = SessionState::new("session", Vec::new());
    let request = LlmRequest {
        messages: vec![Message::text(Role::User, "Run checks")],
        ..LlmRequest::default()
    };
    let response = response(
        vec![tool("check", "exec_command", json!({"cmd":"cargo test"}))],
        StopReason::ToolUse,
    );
    let mut rejected = call(request.clone(), Some(response.clone()), Some("turn"));
    rejected.response_metadata = Some(Metadata {
        session_id: Some("other-session".into()),
        ..Metadata::default()
    });
    assert!(state.append_call(rejected).is_err());
    assert!(state.calls().is_empty());
    let mut failed_request = request.clone();
    failed_request
        .messages
        .push(result("check", "not observed", Some(false)));
    let failed = state
        .append_call(call(failed_request, None, Some("turn")))
        .unwrap();
    assert_eq!(failed.call_index(), Some(0));
    assert!(events(failed, EventKind::Turn).next().is_some());
    assert!(!failed.annotations().events.iter().any(|event| matches!(
        event.kind,
        EventKind::Result | EventKind::Stop | EventKind::Usage | EventKind::Tool
    )));
    assert!(failed.annotations().states.is_empty());
    assert!(failed.spend().cost.is_none());

    let mut partial = call(request.clone(), Some(response), None);
    partial.observed.outcome.is_success = false;
    partial.observed.outcome.usage = Some(Usage {
        provider_cost: Some(0.0),
        total_tokens: Some(0),
        ..Usage::default()
    });
    let partial = state.append_call(partial).unwrap();
    assert_eq!(partial.turn_id(), None);
    assert_eq!(partial.annotations().states, vec![Category::Verification]);
    assert_eq!(partial.annotations().events.last().unwrap().tokens, Some(0));
    assert_eq!(partial.spend().cost.unwrap().usd, 0.0);

    // A compaction summary is context rather than a new user prompt.
    let compacted = LlmRequest {
        is_compaction: true,
        messages: vec![Message::text(Role::User, "summary")],
        ..LlmRequest::default()
    };
    let compacted = state
        .append_call(call(compacted, None, Some("compaction")))
        .unwrap();
    assert!(events(compacted, EventKind::Prompt).next().is_none());
}

#[test]
fn buffered_and_stream_aggregated_responses_have_identical_annotations() {
    let request = LlmRequest::default();
    let tools = [
        ToolCall {
            id: "shell".into(),
            name: "exec_command".into(),
            arguments: json!({"cmd":"git status; cargo test; git diff; mystery-tool"}),
        },
        ToolCall {
            id: "edit".into(),
            name: "Edit".into(),
            arguments: json!({"file_path":"src/lib.rs"}),
        },
    ];
    let content = std::iter::once(ContentBlock::Reasoning {
        text: "Think".into(),
        signature: None,
        details: Vec::new(),
    })
    .chain(std::iter::once(ContentBlock::Text {
        text: "Check".into(),
    }))
    .chain(tools.iter().cloned().map(ContentBlock::ToolCall))
    .collect();
    let buffered = response(content, StopReason::ToolUse);
    let mut accumulator = ResponseAccumulator::new();
    accumulator.push(LlmResponseChunk::MessageStart {
        id: None,
        model: buffered.model.clone(),
    });
    accumulator.push(LlmResponseChunk::ReasoningDelta {
        index: 0,
        text: "Think".into(),
    });
    accumulator.push(LlmResponseChunk::TextDelta {
        index: 0,
        text: "Check".into(),
    });
    for (index, tool) in tools.iter().enumerate() {
        let arguments = tool.arguments.to_string();
        let split = arguments.len() / 2;
        accumulator.push(LlmResponseChunk::ToolCallDelta {
            index,
            id: Some(tool.id.clone()),
            name: Some(tool.name.clone()),
            arguments_delta: Some(arguments[..split].into()),
        });
        accumulator.push(LlmResponseChunk::ToolCallDelta {
            index,
            id: None,
            name: None,
            arguments_delta: Some(arguments[split..].into()),
        });
    }
    accumulator.push(LlmResponseChunk::MessageStop {
        reason: Some("tool_calls".into()),
    });
    accumulator.push(LlmResponseChunk::Usage(buffered.usage.clone()));
    let streamed = accumulator.finish();
    assert_eq!(streamed, buffered);
    let mut state = SessionState::new("session", Vec::new());
    let buffered = state
        .append_call(call(request.clone(), Some(buffered), None))
        .unwrap()
        .annotations()
        .clone();
    let mut state = SessionState::new("session", Vec::new());
    let streamed = state
        .append_call(call(request, Some(streamed), None))
        .unwrap()
        .annotations();
    assert_eq!(*streamed, buffered);
    assert_eq!(
        streamed.states,
        vec![
            Category::Exploration,
            Category::Verification,
            Category::UnclassifiedTool,
            Category::ArtifactEditing
        ]
    );
    assert_eq!(
        streamed
            .events
            .iter()
            .filter(|e| e.kind == EventKind::Tool)
            .count(),
        2
    );
    assert_eq!(operations(streamed).len(), 4);
}

#[test]
fn history_tracking_ignores_notes_and_handles_extended_messages() {
    let mut state = SessionState::new("session", Vec::new());
    let mut request = LlmRequest {
        messages: vec![
            Message::text(Role::User, "Real prompt"),
            Message::text(Role::User, "Temporary routing note"),
        ],
        temporary_note_count: 1,
        ..LlmRequest::default()
    };
    let generated = response(
        vec![tool("tool", "Read", json!({"file_path":"lib.rs"}))],
        StopReason::ToolUse,
    );
    let first = state
        .append_call(call(request.clone(), Some(generated.clone()), None))
        .unwrap();
    assert_eq!(prompts(first), vec!["Real prompt"]);

    request.messages.pop();
    request.temporary_note_count = 0;
    request = with_response(&request, &generated);
    request.messages.push(Message::new(
        Role::User,
        vec![
            ContentBlock::Text {
                text: "Before".into(),
            },
            result_block("tool", "first result", Some(false)),
            ContentBlock::Text {
                text: "After".into(),
            },
        ],
    ));
    let second = state
        .append_call(call(request.clone(), Some(generated.clone()), None))
        .unwrap();
    let input: Vec<_> = second
        .annotations()
        .events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Prompt | EventKind::Result))
        .map(|e| e.kind)
        .collect();
    assert_eq!(
        input,
        vec![EventKind::Prompt, EventKind::Result, EventKind::Prompt]
    );
    assert_eq!(prompts(second), vec!["Before", "After"]);

    // A provider can regroup results into tool messages and extend the final message.
    let content = request.messages.pop().unwrap().content;
    request
        .messages
        .push(Message::new(Role::User, vec![content[0].clone()]));
    request
        .messages
        .push(Message::new(Role::Tool, vec![content[1].clone()]));
    request
        .messages
        .push(Message::new(Role::User, vec![content[2].clone()]));
    request.messages.last_mut().unwrap().content.extend([
        result_block("tool", "second result", Some(true)),
        ContentBlock::Text {
            text: String::new(),
        },
    ]);
    let third = state.append_call(call(request, None, None)).unwrap();
    assert_eq!(events(third, EventKind::Result).count(), 1);
    assert_eq!(
        text(&raw_result(third, event(third, EventKind::Result)).content[0]),
        "second result"
    );
    assert_eq!(prompts(third), vec![""]);
}

#[test]
fn agent_histories_are_independent() {
    let mut state = SessionState::new("session", Vec::new());
    let request_a = LlmRequest {
        messages: vec![Message::text(Role::User, "Agent A")],
        ..LlmRequest::default()
    };
    let request_b = LlmRequest {
        messages: vec![Message::text(Role::User, "Agent B")],
        ..LlmRequest::default()
    };
    let generated = response(
        vec![tool("shared-id", "Read", json!({"file_path":"lib.rs"}))],
        StopReason::ToolUse,
    );
    for (agent, request) in [("a", &request_a), ("b", &request_b)] {
        let mut observed = call(
            request.clone(),
            Some(generated.clone()),
            Some("shared-turn"),
        );
        observed.request_metadata.as_mut().unwrap().agent_id = Some(agent.into());
        let appended = state.append_call(observed).unwrap();
        assert!(events(appended, EventKind::Turn).next().is_some());
        assert!(events(appended, EventKind::Prompt).next().is_some());
    }
    for (agent, request) in [("a", request_a), ("b", request_b)] {
        let mut request = with_response(&request, &generated);
        request
            .messages
            .push(result("shared-id", agent, Some(false)));
        let mut observed = call(request, None, Some("shared-turn"));
        observed.request_metadata.as_mut().unwrap().agent_id = Some(agent.into());
        let appended = state.append_call(observed).unwrap();
        let result = event(appended, EventKind::Result);
        assert_eq!(text(&raw_result(appended, result).content[0]), agent);
        assert!(events(appended, EventKind::Prompt).next().is_none());
    }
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
    let classified = operations(&annotations);
    assert_eq!(
        classified.iter().map(|op| op.category).collect::<Vec<_>>(),
        vec![
            Some(Category::Exploration),
            Some(Category::Verification),
            Some(Category::Submission)
        ]
    );
    assert_eq!(classified[1].command, "cargo test | head -10");

    let annotations = classify(
        "exec_command",
        json!({"cmd":"cat <<EOF && cargo test\nhello\nEOF\n"}),
    );
    assert_eq!(
        operations(&annotations)[0].command,
        "cat <<EOF\nhello\nEOF\n"
    );
    assert_eq!(operations(&annotations)[1].command, "cargo test");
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
        assert_eq!(operations(&annotations)[0].command, description);
    }
}

#[test]
fn live_tool_results_preserve_status_output_and_process_sessions() {
    for (text, is_error, status, process_session) in [
        (
            "Process running with session ID 42\nOutput:\n",
            Some(false),
            "Running",
            Some("42"),
        ),
        (
            "Process running with session ID 42\nOutput:\n",
            Some(true),
            "Failure",
            Some("42"),
        ),
        (
            "Process exited with code 0\nOutput:\nProcess running with session ID 42",
            None,
            "Success",
            None,
        ),
        (
            "Process exited with code 0\nOutput:\nExit code: 1",
            None,
            "Success",
            None,
        ),
        (
            "plain output\nProcess running with session ID 42",
            None,
            "Unknown",
            None,
        ),
        (
            "Process exited with code 0\nOutput:\nhello",
            None,
            "Success",
            None,
        ),
        (
            "Exit code: -1\nOutput:\nfailed",
            None,
            "Failure, exit code -1",
            None,
        ),
        (
            "apply_patch verification failed: missing file",
            None,
            "Failure",
            None,
        ),
        (
            "Process running with session ID 42\nOutput:\n",
            None,
            "Running",
            Some("42"),
        ),
        ("plain output\nExit code: 0", None, "Unknown", None),
        (
            "Exit code: 1\nOutput:\nfile contents",
            Some(false),
            "Success",
            None,
        ),
        (
            "Exit code 1\nfailed",
            Some(true),
            "Failure, exit code 1",
            None,
        ),
    ] {
        let mut state = SessionState::new("session", Vec::new());
        state
            .append_call(call(
                LlmRequest::default(),
                Some(response(
                    vec![tool("tool", "exec_command", json!({"cmd":"cargo test"}))],
                    StopReason::ToolUse,
                )),
                None,
            ))
            .unwrap();
        let request = LlmRequest {
            messages: vec![result("tool", text, is_error)],
            ..LlmRequest::default()
        };
        let call = state.append_call(call(request, None, None)).unwrap();
        let event = event(call, EventKind::Result);
        assert_eq!(event.status.as_deref(), Some(status));
        assert_eq!(self::text(&raw_result(call, event).content[0]), text);
        assert_eq!(event.origin_call_index, Some(0));
        assert_eq!(event.session_id.as_deref(), process_session);
    }
}

#[test]
fn extended_turn_keeps_all_new_prompts() {
    let mut state = SessionState::new("session", Vec::new());
    let mut request = LlmRequest {
        messages: vec![Message::text(Role::User, "Initial")],
        ..LlmRequest::default()
    };
    state
        .append_call(call(request.clone(), None, Some("first")))
        .unwrap();
    request.messages.extend([
        Message::text(Role::User, "A"),
        Message::text(Role::User, "B"),
    ]);
    let appended = state
        .append_call(call(request, None, Some("second")))
        .unwrap();
    assert_eq!(prompts(appended), vec!["A", "B"]);
}

#[test]
fn shell_regressions_preserve_all_operations() {
    for (command, expected) in [
        ("f()\n{ cargo test; }", vec![]),
        (
            "f()\n{ cargo test; }; f",
            vec![("f", Category::Verification)],
        ),
        (
            "rg needle src > matches.txt",
            vec![("rg needle src > matches.txt", Category::ArtifactEditing)],
        ),
        (
            "curl -oreport.txt https://example.com",
            vec![(
                "curl -oreport.txt https://example.com",
                Category::ArtifactEditing,
            )],
        ),
        (
            "bash ./task.sh -c 'ls'",
            vec![("bash ./task.sh -c 'ls'", Category::UnclassifiedTool)],
        ),
        (
            "bash -- ./task.sh -c 'ls'",
            vec![("bash -- ./task.sh -c 'ls'", Category::UnclassifiedTool)],
        ),
        (
            "rg needle src > /dev/null",
            vec![("rg needle src > /dev/null", Category::Exploration)],
        ),
        (
            "rg needle src 1>&2",
            vec![("rg needle src 1>&2", Category::Exploration)],
        ),
        (
            "curl -o- https://example.com",
            vec![("curl -o- https://example.com", Category::Exploration)],
        ),
        (
            "curl -o/dev/null https://example.com",
            vec![(
                "curl -o/dev/null https://example.com",
                Category::Exploration,
            )],
        ),
        ("bash -c 'ls'", vec![("ls", Category::Exploration)]),
        (
            "echo \"$(ls # )\ncargo test\n)\"",
            vec![("echo \"$(ls # )\ncargo test\n)\"", Category::Verification)],
        ),
    ] {
        let annotations = classify("exec_command", json!({"cmd":command}));
        let actual: Vec<_> = operations(&annotations)
            .iter()
            .map(|op| (op.command.as_str(), op.category.unwrap()))
            .collect();
        assert_eq!(actual, expected, "{command}");
    }
}

#[test]
fn overwritten_script_drops_remembered_content() {
    let annotations = classify(
        "exec_command",
        json!({"cmd":"cat > /tmp/script.py <<EOF\nopen('report.txt', 'w')\nEOF\nprintf 'print(1)' > /tmp/script.py\npython /tmp/script.py"}),
    );
    assert_eq!(
        operations(&annotations).last().unwrap().category,
        Some(Category::ExperimentMeasurement)
    );
}

#[test]
fn tool_result_updates_before_routing_and_append_reuses_it() {
    let mut state = SessionState::new("session", Vec::new());
    let patch = "*** Begin Patch\n*** Update File: src/lib.rs\n@@\n-old\n+new\n*** End Patch";
    let issued = call(
        LlmRequest::default(),
        Some(response(
            vec![tool("edit", "apply_patch", json!({"input": patch}))],
            StopReason::ToolUse,
        )),
        Some("turn"),
    );
    state.append_call(issued).unwrap();
    let parsed = result_block("edit", "Success. Updated the following files:", Some(false));
    let ContentBlock::ToolResult(result) = &parsed else {
        unreachable!()
    };
    let wrong_session = Metadata {
        session_id: Some("other".into()),
        ..Metadata::default()
    };
    assert!(
        state
            .observe_tool_result(Some(&wrong_session), result)
            .is_err()
    );
    let metadata = Metadata {
        session_id: Some("session".into()),
        turn_id: Some("turn".into()),
        ..Metadata::default()
    };
    let update = state
        .observe_tool_result(Some(&metadata), result)
        .unwrap()
        .unwrap();
    assert_eq!(update.index, 0);
    assert_eq!(update.turn_id.as_deref(), Some("turn"));
    assert_eq!(update.execution.status, ToolStatus::Succeeded);
    assert_eq!(update.execution.confirmed_operation_indices, vec![0]);
    let change = &update.artifact.changes[0];
    assert_eq!(
        (change.path.as_str(), change.action),
        ("src/lib.rs", ChangeKind::Modify)
    );
    assert!(change.write_confirmed);
    assert_eq!(
        change.content,
        Some(ArtifactContent::Patch {
            text: "*** Update File: src/lib.rs\n@@\n-old\n+new\n".into()
        })
    );
    assert_eq!(state.calls().len(), 1);
    assert_eq!(
        state
            .observe_tool_result(Some(&metadata), result)
            .unwrap()
            .unwrap()
            .index,
        0
    );

    let next = call(
        LlmRequest {
            messages: vec![Message::new(Role::Tool, vec![parsed])],
            ..Default::default()
        },
        None,
        Some("turn"),
    );
    let appended = state.append_call(next).unwrap();
    assert_eq!(
        event(appended, EventKind::Result).result_update_index,
        Some(0)
    );
    assert_eq!(state.tool_result_updates().len(), 1);
}

#[test]
fn shell_failures_keep_inferred_writes_separate_from_execution() {
    let mut state = SessionState::new("session", Vec::new());
    let issued = call(
        LlmRequest::default(),
        Some(response(
            vec![tool(
                "compound",
                "exec_command",
                json!({"cmd": "cat src/lib.rs && cargo test > tests.log", "workdir": "/repo"}),
            )],
            StopReason::ToolUse,
        )),
        Some("turn"),
    );
    let operations = operations(state.append_call(issued).unwrap().annotations());
    assert_eq!(operations[0].instructions[0].words, ["cat", "src/lib.rs"]);
    assert_eq!(operations[0].instructions[0].cwd, "/repo");
    assert!(
        operations[0]
            .file_accesses
            .iter()
            .any(|access| access.path == "/repo/src/lib.rs" && access.kind == FileAccessKind::Read)
    );
    assert!(
        operations[1]
            .file_accesses
            .iter()
            .any(|access| access.path == "/repo/tests.log" && access.kind == FileAccessKind::Write)
    );

    let block = result_block(
        "compound",
        "Process exited with code 1\nOutput:\nerror: test 42 failed",
        Some(false),
    );
    let ContentBlock::ToolResult(result) = &block else {
        unreachable!()
    };
    let update = state.observe_tool_result(None, result).unwrap().unwrap();
    assert_eq!(update.execution.status, ToolStatus::Failed);
    assert_eq!(update.execution.exit_code, Some(1));
    assert!(update.execution.error_signature.is_some());
    assert!(update.execution.confirmed_operation_indices.is_empty());
    assert_eq!(update.artifact.changes[0].path, "/repo/tests.log");
    assert!(!update.artifact.changes[0].write_confirmed);
}

#[test]
fn poll_adds_evidence_to_the_process_without_mutating_earlier_updates() {
    let mut state = SessionState::new("session", Vec::new());
    state
        .append_call(call(
            LlmRequest::default(),
            Some(response(
                vec![tool(
                    "origin",
                    "exec_command",
                    json!({"cmd": "git diff --cached"}),
                )],
                StopReason::ToolUse,
            )),
            Some("turn"),
        ))
        .unwrap();
    let running = result(
        "origin",
        "Process running with session ID 42\nOutput:\n",
        Some(false),
    );
    state
        .append_call(call(
            LlmRequest {
                messages: vec![running],
                ..Default::default()
            },
            Some(response(
                vec![tool(
                    "poll",
                    "write_stdin",
                    json!({"session_id": 42, "chars": ""}),
                )],
                StopReason::ToolUse,
            )),
            Some("turn"),
        ))
        .unwrap();
    let diff = "diff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new";
    let block = result_block(
        "poll",
        &format!("Process exited with code 0\nOutput:\n{diff}"),
        Some(false),
    );
    let ContentBlock::ToolResult(result) = &block else {
        unreachable!()
    };
    let update = state.observe_tool_result(None, result).unwrap().unwrap();
    assert_eq!(update.index, 1);
    assert_eq!(
        update.process_origin_tool_call_id.as_deref(),
        Some("origin")
    );
    assert_eq!(update.execution.process_session_id.as_deref(), Some("42"));
    assert_eq!(update.execution.confirmed_operation_indices, vec![0]);
    assert!(update.artifact.changes.is_empty());
    let observed = update.artifact.git_diff.as_ref().unwrap();
    assert_eq!(
        (&*observed.command, &*observed.text),
        ("git diff --cached", diff)
    );
    assert_eq!(
        state.tool_result_updates()[0].execution.status,
        ToolStatus::Running
    );
    assert!(state.tool_result_updates()[0].artifact.git_diff.is_none());
}
