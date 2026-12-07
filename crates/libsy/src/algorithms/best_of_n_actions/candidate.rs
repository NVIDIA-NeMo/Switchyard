// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One sampled response viewed as an action: whether it can run, which other samples
//! it duplicates, and the text a verifier sees.

use std::collections::HashSet;

use serde_json::Value;
use switchyard_protocol::{AggLlmResponse, ContentBlock, StopReason, ToolCall};

use crate::algorithms::util::buffered_response::BufferedResponse;

/// A sample that completed, with the checks needed before selection.
pub(super) struct Candidate {
    /// Position of the sample in request order.
    pub(super) index: usize,
    pub(super) response: BufferedResponse,
    pub(super) is_valid: bool,
    /// Equal signatures mean equal effects on the environment.
    pub(super) signature: String,
}

impl Candidate {
    /// `tools` holds the function tool names declared in the request.
    pub(super) fn new(index: usize, response: BufferedResponse, tools: &HashSet<&str>) -> Self {
        let is_valid = is_valid(&response.agg, tools);
        let signature = signature(&response.agg);
        Self {
            index,
            response,
            is_valid,
            signature,
        }
    }

    /// Text shown to the verifier. Reasoning is left out so the verifier judges the
    /// action and not the explanation.
    pub(super) fn render(&self) -> String {
        let (text, calls) = text_and_calls(&self.response.agg);
        let text = text.trim();
        let mut parts = Vec::new();
        if !text.is_empty() {
            parts.push(text.to_string());
        }
        if calls.len() > 1 {
            parts.push(format!(
                "(these {} tool calls start at the same time and run concurrently; none of them can rely on the effects of another call in this action)",
                calls.len()
            ));
        }
        if calls.is_empty() {
            parts.push("(no tool call: final response to the user)".to_string());
        }
        for call in calls {
            parts.push(format!(
                "tool: {}\n{}",
                call.name,
                render_arguments(&call.arguments)
            ));
        }
        parts.join("\n\n")
    }
}

fn text_and_calls(response: &AggLlmResponse) -> (String, Vec<&ToolCall>) {
    let mut text = String::new();
    let mut calls = Vec::new();
    for block in response.outputs.iter().flat_map(|output| &output.content) {
        match block {
            ContentBlock::Text { text: part } => text.push_str(part),
            ContentBlock::ToolCall(call) => calls.push(call),
            _ => {}
        }
    }
    (text, calls)
}

/// A response can run when it finished normally and every tool call names a declared
/// tool with JSON object arguments. A text-only reply is the action that ends the turn.
fn is_valid(response: &AggLlmResponse, tools: &HashSet<&str>) -> bool {
    let stopped_early = response.outputs.iter().any(|output| {
        matches!(
            output.stop_reason,
            Some(StopReason::MaxTokens | StopReason::Error | StopReason::ContentFilter)
        )
    });
    if stopped_early {
        return false;
    }
    let (text, calls) = text_and_calls(response);
    if calls.is_empty() {
        return !text.trim().is_empty();
    }
    calls.iter().all(|call| {
        let is_declared =
            tools.contains(call.name.as_str()) || tools.contains(call.name.to_lowercase().as_str());
        is_declared && call.arguments.is_object()
    })
}

/// Tool calls from one response start together, so their order does not change the
/// effect. Every text-only reply ends the turn, so its wording does not either.
fn signature(response: &AggLlmResponse) -> String {
    let (_, calls) = text_and_calls(response);
    if calls.is_empty() {
        return r#"["finish"]"#.to_string();
    }
    let mut actions = calls
        .iter()
        .map(|call| {
            Value::from(vec![
                Value::from(call.name.as_str()),
                canonical(&call.arguments),
            ])
            .to_string()
        })
        .collect::<Vec<_>>();
    actions.sort();
    Value::from(actions).to_string()
}

/// Sorts object keys at every depth so key order cannot make equal arguments differ.
fn canonical(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        Value::Object(fields) => {
            let mut keys = fields.keys().collect::<Vec<_>>();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|key| (key.clone(), canonical(&fields[key])))
                    .collect(),
            )
        }
        other => other.clone(),
    }
}

/// Tool arguments as `key: value` lines. Multi-line strings start on their own line.
pub(super) fn render_arguments(arguments: &Value) -> String {
    let Value::Object(fields) = arguments else {
        return match arguments {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        };
    };
    fields
        .iter()
        .map(|(key, value)| match value {
            Value::String(text) if text.contains('\n') => format!("{key}:\n{text}"),
            Value::String(text) => format!("{key}: {text}"),
            other => format!("{key}: {other}"),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use switchyard_protocol::{ResponseOutput, Role, text_response};

    use super::*;

    fn response(content: Vec<ContentBlock>, stop_reason: Option<StopReason>) -> AggLlmResponse {
        AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content,
                url_citations: Vec::new(),
                stop_reason,
            }],
            ..AggLlmResponse::default()
        }
    }

    fn call(name: &str, arguments: Value) -> ContentBlock {
        ContentBlock::ToolCall(ToolCall {
            id: "call".into(),
            name: name.into(),
            arguments,
        })
    }

    #[test]
    fn validity_requires_a_normal_stop_and_declared_tools_with_object_arguments() {
        let tools = HashSet::from(["bash"]);
        let run = |arguments| vec![call("bash", arguments)];
        assert!(is_valid(
            &response(run(json!({"command": "ls"})), None),
            &tools
        ));
        assert!(is_valid(
            &response(vec![call("Bash", json!({}))], None),
            &tools
        ));
        assert!(is_valid(&text_response(None, "done"), &tools));
        assert!(!is_valid(&text_response(None, "  "), &tools));
        assert!(!is_valid(&response(run(json!("ls")), None), &tools));
        assert!(!is_valid(
            &response(vec![call("edit", json!({}))], None),
            &tools
        ));
        for reason in [
            StopReason::MaxTokens,
            StopReason::Error,
            StopReason::ContentFilter,
        ] {
            assert!(!is_valid(
                &response(run(json!({"command": "ls"})), Some(reason)),
                &tools
            ));
        }
    }

    #[test]
    fn signature_ignores_key_order_call_order_and_final_answer_wording() {
        let first = response(
            vec![
                ContentBlock::Text {
                    text: "plan A".into(),
                },
                call(
                    "bash",
                    json!({"command": "ls", "timeout": {"s": 1, "ms": 2}}),
                ),
                call("read", json!({"path": "a"})),
            ],
            None,
        );
        let second = response(
            vec![
                call("read", json!({"path": "a"})),
                call(
                    "bash",
                    json!({"timeout": {"ms": 2, "s": 1}, "command": "ls"}),
                ),
            ],
            None,
        );
        let different = response(vec![call("bash", json!({"command": "pwd"}))], None);
        assert_eq!(signature(&first), signature(&second));
        assert_ne!(signature(&first), signature(&different));
        assert_eq!(
            signature(&text_response(None, "done")),
            signature(&text_response(None, "all finished"))
        );
    }

    #[test]
    fn render_shows_text_and_tool_arguments_without_reasoning() {
        let tools = HashSet::from(["bash", "write"]);
        let buffered = |agg| BufferedResponse::from_agg(agg);
        let single = Candidate::new(
            0,
            buffered(response(
                vec![
                    ContentBlock::Reasoning {
                        text: "private".into(),
                        signature: None,
                        details: Vec::new(),
                    },
                    ContentBlock::Text {
                        text: " Run the tests. ".into(),
                    },
                    call("bash", json!({"command": "pytest", "timeout": 5})),
                ],
                None,
            )),
            &tools,
        );
        assert_eq!(
            single.render(),
            "Run the tests.\n\ntool: bash\ncommand: pytest\ntimeout: 5"
        );

        let several = Candidate::new(
            1,
            buffered(response(
                vec![
                    call("write", json!({"path": "a.txt", "content": "one\ntwo"})),
                    call("bash", json!({"command": "ls"})),
                ],
                None,
            )),
            &tools,
        );
        assert_eq!(
            several.render(),
            "(these 2 tool calls start at the same time and run concurrently; none of them can rely on the effects of another call in this action)\n\ntool: write\npath: a.txt\ncontent:\none\ntwo\n\ntool: bash\ncommand: ls"
        );

        let answer = Candidate::new(2, buffered(text_response(None, "done")), &tools);
        assert_eq!(
            answer.render(),
            "done\n\n(no tool call: final response to the user)"
        );
    }
}
