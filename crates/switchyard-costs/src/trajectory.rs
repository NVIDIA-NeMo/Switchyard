// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Activity classification and events for normalized observed traffic.
//! Tool categories describe intent. Shell and Python inspection is heuristic.

mod python;
mod shell;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use shell::{Operation, shell_operations};

/// Activity labels, ordered by display priority when a call has several actions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub enum Category {
    Submission,
    Verification,
    #[serde(rename = "Artifact Editing")]
    ArtifactEditing,
    #[serde(rename = "Environment Setup/Repair")]
    EnvironmentSetupRepair,
    #[serde(rename = "Experiment/Measurement")]
    ExperimentMeasurement,
    Orchestration,
    Exploration,
    #[serde(rename = "Unclassified Tool")]
    UnclassifiedTool,
}

/// Tool details adapted from the normalized request and response IR.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct ToolCall {
    pub description: String,
    /// Native-tool category. Use `category()` to include shell classification.
    pub category: Option<Category>,
    pub command: Option<String>,
    pub name: String,
    pub inputs: Map<String, Value>,
}

impl ToolCall {
    /// Separate shell actions in source order; native tools have one operation.
    pub fn operations(&self) -> Vec<Operation> {
        let cwd = [self.inputs.get("cwd"), self.inputs.get("workdir")]
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .find(|s| !s.is_empty())
            .unwrap_or_default();
        match &self.command {
            Some(text) => shell::operations_in(text, cwd, cwd),
            None => {
                let mut paths = self
                    .inputs
                    .get("file_path")
                    .and_then(Value::as_str)
                    .map(|p| vec![shell::resolve(p.trim(), cwd)])
                    .unwrap_or_default();
                if let Some(patch) = self.inputs.get("patch").and_then(Value::as_str) {
                    paths.extend(
                        patch_files(patch).map(|(_, path)| shell::resolve(path.trim(), cwd)),
                    );
                }
                vec![Operation {
                    command: self.description.clone(),
                    category: shell::scratch_category(self.category, &paths, cwd),
                }]
            }
        }
    }

    /// Highest-priority activity observed in this call's instructions.
    pub fn category(&self) -> Option<Category> {
        self.operations().iter().filter_map(|op| op.category).min()
    }
}

/// Events derived from observed traffic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Turn,
    Prompt,
    Model,
    Step,
    Tool,
    Result,
    Usage,
    Stop,
}

/// An observed tool status and output body.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ToolResult(pub String, pub String);

/// One source observation. Result events link to tools through `call_id`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Event {
    pub kind: EventKind,
    pub turn_id: String,
    pub text: String,
    pub call_id: Option<String>,
    pub tool: Option<ToolCall>,
    pub result: Option<ToolResult>,
    pub session_id: Option<String>,
    pub tokens: Option<u64>,
}

impl Event {
    pub(crate) fn new(kind: EventKind, turn: &str) -> Self {
        Self {
            kind,
            turn_id: turn.into(),
            text: String::new(),
            call_id: None,
            tool: None,
            result: None,
            session_id: None,
            tokens: None,
        }
    }

    pub(crate) fn text(kind: EventKind, turn: &str, text: &str) -> Self {
        Self {
            text: text.into(),
            ..Self::new(kind, turn)
        }
    }
}

/// Adapt normalized tool inputs to the shared activity classifier.
pub(crate) fn ir_tool(
    call: &switchyard_protocol::ToolCall,
    request: &switchyard_protocol::LlmRequest,
) -> ToolCall {
    use Category::*;
    use switchyard_protocol::codex_namespaces::{split_qualified_name, tool_namespaces};

    let name = tool_namespaces(&request.extensions)
        .and_then(|namespaces| split_qualified_name(namespaces, &call.name))
        .map(|(name, _)| name)
        .unwrap_or(&call.name);
    let inputs = if name == "apply_patch" {
        Map::from_iter([(
            "patch".into(),
            call.arguments
                .get("input")
                .cloned()
                .unwrap_or_else(|| call.arguments.clone()),
        )])
    } else {
        call.arguments.as_object().cloned().unwrap_or_default()
    };
    let category = match name {
        "Read" | "Grep" | "Glob" => Exploration,
        "apply_patch" | "Write" | "Edit" | "MultiEdit" => ArtifactEditing,
        "update_plan" | "write_stdin" | "TodoWrite" | "Task" | "AskUserQuestion" => Orchestration,
        _ => UnclassifiedTool,
    };
    let command_key = match name {
        "exec_command" => Some("cmd"),
        "Bash" => Some("command"),
        _ => None,
    };
    let command = command_key
        .and_then(|key| inputs.get(key))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    let description = if name == "apply_patch" {
        patch_label(inputs.get("patch").and_then(Value::as_str).unwrap_or(""))
    } else if matches!(
        name,
        "Read"
            | "Grep"
            | "Glob"
            | "Write"
            | "Edit"
            | "MultiEdit"
            | "TodoWrite"
            | "Task"
            | "AskUserQuestion"
    ) && let Some(path) = inputs
        .get("file_path")
        .and_then(Value::as_str)
        .filter(|p| !p.is_empty())
    {
        format!("{name}: {path}")
    } else {
        name.into()
    };
    ToolCall {
        description,
        category: Some(category),
        command,
        name: call.name.clone(),
        inputs,
    }
}

pub(crate) fn ir_text(blocks: &[switchyard_protocol::ContentBlock]) -> Option<String> {
    use switchyard_protocol::ContentBlock;
    let parts: Vec<_> = blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } | ContentBlock::Refusal { text } => Some(text.as_str()),
            ContentBlock::Image { .. } => Some("[image]"),
            ContentBlock::Audio { .. } => Some("[audio]"),
            ContentBlock::Video { .. } => Some("[video]"),
            ContentBlock::File { .. } => Some("[file]"),
            _ => None,
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("\n"))
}

pub(crate) fn ir_result(result: &switchyard_protocol::ToolResult, turn: &str) -> Event {
    let text = ir_text(&result.content).unwrap_or_default();
    let session_id = result
        .is_error
        .is_none()
        .then(|| running_session(&text))
        .flatten();
    let parsed = match result.is_error {
        Some(false) => ToolResult("Success".into(), text),
        Some(true) => {
            let (header, body) = text.split_once('\n').unwrap_or((&text, ""));
            if let Some(code) = exit_code(header, &["Exit code "]) {
                ToolResult(format!("Failure, exit code {code}"), body.into())
            } else {
                let mut parsed = text_result(&text);
                if !parsed.0.starts_with("Failure") {
                    parsed.0 = "Failure".into();
                }
                parsed
            }
        }
        None => text_result(&text),
    };
    Event {
        call_id: Some(result.tool_call_id.clone()),
        result: Some(parsed),
        session_id,
        ..Event::new(EventKind::Result, turn)
    }
}

fn patch_files(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.split('\n').filter_map(|line| {
        ["Add", "Update", "Delete"].iter().find_map(|action| {
            line.strip_prefix(&format!("*** {action} File: "))
                .filter(|path| !path.is_empty())
                .map(|path| (*action, path))
        })
    })
}

fn patch_targets(text: &str) -> Vec<String> {
    let mut paths: Vec<_> = patch_files(text)
        .map(|(_, path)| path.trim().to_owned())
        .collect();
    for (old, new) in text.split('\n').zip(text.split('\n').skip(1)) {
        if let Some((old, new)) = old.strip_prefix("--- ").zip(new.strip_prefix("+++ ")) {
            let clean = |path: &str| {
                path.split('\t')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .trim_matches('"')
                    .to_owned()
            };
            let (old, new) = (clean(old), clean(new));
            let path = if new == "/dev/null" { &old } else { &new };
            if path != "/dev/null" {
                paths.push(
                    path.strip_prefix("a/")
                        .or_else(|| path.strip_prefix("b/"))
                        .unwrap_or(path)
                        .into(),
                );
            }
        }
    }
    let mut unique = Vec::new();
    for path in paths {
        if !path.is_empty() && !path.contains('$') && !unique.contains(&path) {
            unique.push(path);
        }
    }
    unique
}

fn patch_label(text: &str) -> String {
    let mut files = Vec::new();
    for (action, path) in patch_files(text) {
        let action = match action {
            "Add" => "Create",
            "Update" => "Edit",
            _ => "Delete",
        };
        let file = format!("{action} {}", path.trim());
        if !files.contains(&file) {
            files.push(file);
        }
    }
    if files.is_empty() {
        files = patch_targets(text)
            .iter()
            .map(|path| format!("Edit {path}"))
            .collect();
    }
    if files.is_empty() {
        "apply_patch".into()
    } else {
        format!("apply_patch: {}", files.join(" | "))
    }
}

fn running_session(text: &str) -> Option<String> {
    text.split('\n').find_map(|line| {
        line.strip_prefix("Process running with session ID ")
            .filter(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()))
            .map(str::to_owned)
    })
}

fn exit_code<'a>(line: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    prefixes.iter().find_map(|prefix| {
        line.strip_prefix(prefix).and_then(|code| {
            let digits = code.strip_prefix('-').unwrap_or(code);
            (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(code)
        })
    })
}

fn text_result(text: &str) -> ToolResult {
    let mut status = "Unknown".to_owned();
    let mut body_start = 0;
    for line in text.split('\n') {
        if let Some(code) = exit_code(line, &["Process exited with code ", "Exit code: "]) {
            let magnitude = code.trim_start_matches('-').trim_start_matches('0');
            status = if magnitude.is_empty() {
                "Success".into()
            } else {
                format!(
                    "Failure, exit code {}{magnitude}",
                    if code.starts_with('-') { "-" } else { "" }
                )
            };
        } else if running_session(line).is_some() {
            status = "Running".into();
        } else if !(line == "Output:"
            || [
                "Chunk ID:",
                "Wall time:",
                "Original token count:",
                "Warning: truncated output",
                "Total output lines:",
            ]
            .iter()
            .any(|p| line.starts_with(p)))
        {
            break;
        }
        body_start += line.len() + 1;
    }
    if body_start == 0 && shell::regex!(r"^\S+ (?:verification )?failed:").is_match(text) {
        status = "Failure".into();
    }
    ToolResult(status, text[body_start.min(text.len())..].into())
}
