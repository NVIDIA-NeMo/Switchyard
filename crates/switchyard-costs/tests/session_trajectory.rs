// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use serde_json::{Value, json};
use switchyard_costs::{
    session::{Metadata, ModelCallObservation, ObservedCall, SessionCall, SessionState},
    trajectory::{Category, EventKind},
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

fn result(id: &str, text: &str, is_error: Option<bool>) -> Message {
    Message::new(
        Role::Tool,
        vec![ContentBlock::ToolResult(ToolResult {
            tool_call_id: id.into(),
            content: vec![ContentBlock::Text { text: text.into() }],
            is_error,
        })],
    )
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
    assert_eq!(
        first
            .annotations()
            .events
            .iter()
            .find(|event| event.kind == EventKind::Tool)
            .unwrap()
            .tool
            .as_ref()
            .unwrap()
            .name,
        "functions__exec_command"
    );
    assert_eq!(first.annotations().states, vec![Category::Exploration]);
    assert_eq!(first.annotations().tools[0].operations.len(), 2);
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
    assert_eq!(first.annotations().events[1].text, "Fix the parser");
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
        second.annotations().events[0].call_id.as_deref(),
        Some("read")
    );
    assert_eq!(
        second.annotations().events[0].result.as_ref().unwrap().0,
        "Success"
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
    assert_eq!(
        third
            .annotations()
            .events
            .iter()
            .filter(|event| event.kind == EventKind::Result)
            .count(),
        1
    );
    assert_eq!(
        third.annotations().events[0].call_id.as_deref(),
        Some("edit")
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
    let result = final_call
        .annotations()
        .events
        .iter()
        .find(|event| event.kind == EventKind::Result)
        .unwrap();
    assert_eq!(result.turn_id, "turn");
    assert_eq!(result.result.as_ref().unwrap().0, "Failure, exit code 1");
    assert_eq!(result.result.as_ref().unwrap().1, "test failed");
    assert_eq!(final_call.turn_id(), Some("next-turn"));
    assert!(final_call.annotations().states.is_empty());
    assert!(
        final_call
            .annotations()
            .events
            .iter()
            .any(|event| event.kind == EventKind::Stop && event.text == "end_turn")
    );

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
    assert!(
        failed
            .annotations()
            .events
            .iter()
            .any(|event| event.kind == EventKind::Turn)
    );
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
    assert!(
        partial
            .annotations()
            .events
            .iter()
            .all(|event| event.turn_id == "unknown")
    );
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
    assert!(
        !compacted
            .annotations()
            .events
            .iter()
            .any(|event| event.kind == EventKind::Prompt)
    );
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
    assert_eq!(streamed.tools.len(), 2);
    assert_eq!(streamed.tools[0].operations.len(), 4);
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
    let prompts: Vec<_> = first
        .annotations()
        .events
        .iter()
        .filter(|e| e.kind == EventKind::Prompt)
        .map(|e| e.text.as_str())
        .collect();
    assert_eq!(prompts, vec!["Real prompt"]);

    request.messages.pop();
    request.temporary_note_count = 0;
    request = with_response(&request, &generated);
    request.messages.push(Message::new(
        Role::User,
        vec![
            ContentBlock::Text {
                text: "Before".into(),
            },
            ContentBlock::ToolResult(ToolResult {
                tool_call_id: "tool".into(),
                content: vec![ContentBlock::Text {
                    text: "first result".into(),
                }],
                is_error: Some(false),
            }),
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
        .map(|e| (e.kind, e.text.as_str()))
        .collect();
    assert_eq!(
        input,
        vec![
            (EventKind::Prompt, "Before"),
            (EventKind::Result, ""),
            (EventKind::Prompt, "After")
        ]
    );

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
        ContentBlock::ToolResult(ToolResult {
            tool_call_id: "tool".into(),
            content: vec![ContentBlock::Text {
                text: "second result".into(),
            }],
            is_error: Some(true),
        }),
        ContentBlock::Text {
            text: String::new(),
        },
    ]);
    let third = state.append_call(call(request, None, None)).unwrap();
    let results: Vec<_> = third
        .annotations()
        .events
        .iter()
        .filter_map(|e| e.result.as_ref())
        .collect();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, "second result");
    let prompts: Vec<_> = third
        .annotations()
        .events
        .iter()
        .filter(|e| e.kind == EventKind::Prompt)
        .map(|e| e.text.as_str())
        .collect();
    assert_eq!(prompts, vec![""]);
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
        assert!(
            appended
                .annotations()
                .events
                .iter()
                .any(|e| e.kind == EventKind::Turn)
        );
        assert!(
            appended
                .annotations()
                .events
                .iter()
                .any(|e| e.kind == EventKind::Prompt)
        );
    }
    for (agent, request) in [("a", request_a), ("b", request_b)] {
        let mut request = with_response(&request, &generated);
        request
            .messages
            .push(result("shared-id", agent, Some(false)));
        let mut observed = call(request, None, Some("shared-turn"));
        observed.request_metadata.as_mut().unwrap().agent_id = Some(agent.into());
        let appended = state.append_call(observed).unwrap();
        let result = appended
            .annotations()
            .events
            .iter()
            .find(|e| e.kind == EventKind::Result)
            .unwrap();
        assert_eq!(result.result.as_ref().unwrap().1, agent);
        assert!(
            !appended
                .annotations()
                .events
                .iter()
                .any(|e| e.kind == EventKind::Prompt)
        );
    }
}

#[test]
fn provider_evidence_takes_precedence_over_missing_or_inferred_values() {
    let mut state = SessionState::new("session", Vec::new());
    let request = LlmRequest::default();
    let mut generated = response(
        vec![tool("read", "Read", json!({"file_path":"log.txt"}))],
        StopReason::ToolUse,
    );
    generated.usage.provider_cost = Some(1.25);
    let mut initial = call(request.clone(), Some(generated.clone()), None);
    initial.observed.outcome.usage = Some(Usage {
        total_tokens: Some(12),
        ..Usage::default()
    });
    let first = state.append_call(initial).unwrap();
    assert_eq!(first.spend().cost.unwrap().usd, 1.25);

    let text = "Exit code: 1\nOutput:\nfile contents, not an execution status";
    let mut request = with_response(&request, &generated);
    request.messages.push(result("read", text, Some(false)));
    let mut observed = call(request, Some(generated), None);
    observed
        .observed
        .outcome
        .usage
        .as_mut()
        .unwrap()
        .provider_cost = Some(0.0);
    let appended = state.append_call(observed).unwrap();
    assert_eq!(appended.spend().cost.unwrap().usd, 0.0);
    let result = appended
        .annotations()
        .events
        .iter()
        .find(|e| e.kind == EventKind::Result)
        .unwrap()
        .result
        .as_ref()
        .unwrap();
    assert_eq!(result.0, "Success");
    assert_eq!(result.1, text);
}
