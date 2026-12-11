// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Activity classification and events for normalized observed traffic.
//! Tool categories describe intent. Shell and Python inspection is heuristic.

mod python;
pub(crate) mod result;
mod shell;

use serde::{Deserialize, Serialize};
use std::ops::Range;

use switchyard_observability::ObservedCall;
use switchyard_protocol::{ContentBlock, LlmRequest, StopReason, ToolCall, ToolResult};

pub use result::{
    ArtifactChange, ArtifactContent, ArtifactState, ChangeKind, ExecutionState, GitDiffObservation,
    Replacement, ToolStatus,
};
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

/// A range of blocks in the IR retained by an observed call.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum ContentSource {
    Request {
        message: usize,
        blocks: Range<usize>,
    },
    Response {
        output: usize,
        blocks: Range<usize>,
    },
}

impl ContentSource {
    /// Borrow the original content. Indices are local to the annotated call.
    pub fn content<'a>(&self, observed: &'a ObservedCall) -> Option<&'a [ContentBlock]> {
        match self {
            Self::Request { message, blocks } => observed
                .request
                .messages
                .get(*message)?
                .content
                .get(blocks.clone()),
            Self::Response { output, blocks } => observed
                .response
                .as_ref()?
                .outputs
                .get(*output)?
                .content
                .get(blocks.clone()),
        }
    }
}

/// Event metadata and positions in the owning call's request or response IR.
/// Model identity and raw payloads remain on `ObservedCall`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Event {
    pub kind: EventKind,
    pub source: Option<ContentSource>,
    /// For a result, the session call that issued its tool invocation.
    pub origin_call_index: Option<usize>,
    /// Classified operations, populated for tool events.
    pub operations: Vec<Operation>,
    pub status: Option<String>,
    pub session_id: Option<String>,
    pub tokens: Option<u64>,
    pub stop_reason: Option<StopReason>,
    /// Execution evidence reported by a tool result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<Box<ExecutionState>>,
    /// File evidence available from a tool result and its original invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<Box<ArtifactState>>,
}

impl Event {
    pub(crate) fn new(kind: EventKind) -> Self {
        Self {
            kind,
            source: None,
            origin_call_index: None,
            operations: Vec::new(),
            status: None,
            session_id: None,
            tokens: None,
            stop_reason: None,
            execution: None,
            artifact: None,
        }
    }
}

/// An explicitly named file access inferred from tool arguments or source text.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct FileAccess {
    pub path: String,
    pub kind: FileAccessKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FileAccessKind {
    Read,
    Write,
}

/// Parsed shell syntax. A command may contain several instructions.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ParsedInstruction {
    pub text: String,
    pub words: Vec<String>,
    pub cwd: String,
    pub separator: String,
}

pub(crate) fn tool_name<'a>(call: &'a ToolCall, request: &'a LlmRequest) -> &'a str {
    use switchyard_protocol::codex_namespaces::{split_qualified_name, tool_namespaces};
    tool_namespaces(&request.extensions)
        .and_then(|namespaces| split_qualified_name(namespaces, &call.name))
        .map(|(name, _)| name)
        .unwrap_or(&call.name)
}

pub(crate) fn tool_cwd(call: &ToolCall) -> &str {
    [call.arguments.get("cwd"), call.arguments.get("workdir")]
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
        .find(|s| !s.is_empty())
        .unwrap_or_default()
}

fn shell_command(call: &ToolCall) -> Option<&str> {
    call.arguments
        .get(match call.name.as_str() {
            "exec_command" => "cmd",
            "Bash" => "command",
            _ => return None,
        })?
        .as_str()
}

fn patch_input(call: &ToolCall) -> Option<&str> {
    call.arguments
        .get("input")
        .unwrap_or(&call.arguments)
        .as_str()
}

pub(crate) fn tool_operations(call: &ToolCall) -> Vec<Operation> {
    use Category::*;
    use FileAccessKind::{Read, Write};
    let name = call.name.as_str();
    let cwd = tool_cwd(call);
    if name == "apply_patch" {
        let patch = patch_input(call).unwrap_or_default();
        let paths = patch_paths(patch)
            .map(|path| shell::resolve(path, cwd))
            .collect::<Vec<_>>();
        return vec![Operation {
            command: patch_label(patch),
            category: shell::scratch_category(Some(ArtifactEditing), &paths, cwd),
            instructions: Vec::new(),
            file_accesses: paths
                .into_iter()
                .map(|path| FileAccess { path, kind: Write })
                .collect(),
        }];
    }
    let inputs = &call.arguments;
    if let Some(command) = shell_command(call).filter(|s| !s.trim().is_empty()) {
        return shell::operations_in(command, cwd, cwd);
    }
    let category = match name {
        "Read" | "Grep" | "Glob" => Exploration,
        "Write" | "Edit" | "MultiEdit" => ArtifactEditing,
        "update_plan" | "write_stdin" | "TodoWrite" | "Task" | "AskUserQuestion" => Orchestration,
        _ => UnclassifiedTool,
    };
    let path = inputs.get("file_path").and_then(serde_json::Value::as_str);
    let mut paths = path
        .map(|p| vec![shell::resolve(p.trim(), cwd)])
        .unwrap_or_default();
    if let Some(patch) = inputs.get("patch").and_then(serde_json::Value::as_str) {
        paths.extend(patch_files(patch).map(|(_, path)| shell::resolve(path.trim(), cwd)));
    }
    let description = if matches!(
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
    ) && let Some(path) = path.filter(|p| !p.is_empty())
    {
        format!("{name}: {path}")
    } else {
        name.into()
    };
    vec![Operation {
        command: description,
        category: shell::scratch_category(Some(category), &paths, cwd),
        instructions: Vec::new(),
        file_accesses: paths
            .into_iter()
            .flat_map(|path| {
                let kinds: &[FileAccessKind] = match name {
                    "Read" | "Grep" | "Glob" => &[Read],
                    "Write" => &[Write],
                    "Edit" | "MultiEdit" => &[Read, Write],
                    _ => &[],
                };
                kinds.iter().map(move |&kind| FileAccess {
                    path: path.clone(),
                    kind,
                })
            })
            .collect(),
    }]
}

pub(crate) fn is_text(block: &ContentBlock) -> bool {
    block_text(block).is_some()
}

fn block_text(block: &ContentBlock) -> Option<&str> {
    match block {
        ContentBlock::Text { text } | ContentBlock::Refusal { text } => Some(text),
        ContentBlock::Image { .. } => Some("[image]"),
        ContentBlock::Audio { .. } => Some("[audio]"),
        ContentBlock::Video { .. } => Some("[video]"),
        ContentBlock::File { .. } => Some("[file]"),
        _ => None,
    }
}

pub(crate) fn result_text(result: &ToolResult) -> String {
    result
        .content
        .iter()
        .filter_map(block_text)
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn result_status(
    result: &ToolResult,
    text: &str,
) -> (String, Option<String>, Option<i64>) {
    let (parsed_status, session_id) = text_status(text);
    let failure_code = |status: &str| status.strip_prefix("Failure, exit code ")?.parse().ok();
    let code = failure_code(&parsed_status).or_else(|| (parsed_status == "Success").then_some(0));
    let status = match result.is_error {
        Some(false) if session_id.is_some() => "Running".into(),
        Some(false) => "Success".into(),
        Some(true) => {
            let first_line = text.split('\n').next().unwrap_or_default();
            if let Some(code) = exit_code(first_line, &["Exit code "]) {
                format!("Failure, exit code {code}")
            } else if parsed_status.starts_with("Failure") {
                parsed_status
            } else {
                "Failure".into()
            }
        }
        None => parsed_status,
    };
    let code = failure_code(&status).or(code);
    (status, session_id, code)
}

fn patch_header(line: &str) -> Option<(ChangeKind, &str)> {
    [
        ("*** Add File: ", ChangeKind::Add),
        ("*** Update File: ", ChangeKind::Modify),
        ("*** Delete File: ", ChangeKind::Delete),
    ]
    .into_iter()
    .find_map(|(prefix, action)| {
        let path = line.strip_prefix(prefix)?.trim();
        (!path.is_empty()).then_some((action, path))
    })
}

fn patch_files(text: &str) -> impl Iterator<Item = (ChangeKind, &str)> {
    text.lines().filter_map(patch_header)
}

fn patch_move(line: &str) -> Option<&str> {
    let path = line.strip_prefix("*** Move to: ")?.trim();
    (!path.is_empty()).then_some(path)
}

fn patch_paths(text: &str) -> impl Iterator<Item = &str> {
    text.lines().filter_map(|line| {
        patch_header(line)
            .map(|(_, path)| path)
            .or_else(|| patch_move(line))
    })
}

fn patch_targets(text: &str) -> Vec<String> {
    let mut paths: Vec<_> = patch_paths(text).map(str::to_owned).collect();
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
            ChangeKind::Add => "Create",
            ChangeKind::Delete => "Delete",
            _ => "Edit",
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

fn running_session(line: &str) -> Option<String> {
    line.strip_prefix("Process running with session ID ")
        .filter(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()))
        .map(str::to_owned)
}

fn exit_code<'a>(line: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    prefixes.iter().find_map(|prefix| {
        line.strip_prefix(prefix).and_then(|code| {
            let digits = code.strip_prefix('-').unwrap_or(code);
            (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(code)
        })
    })
}

fn text_status(text: &str) -> (String, Option<String>) {
    let mut status = "Unknown".to_owned();
    let mut session_id = None;
    let mut body_start = 0;
    for line in text.split('\n') {
        if line == "Output:" {
            break;
        }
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
        } else if let Some(id) = running_session(line) {
            status = "Running".into();
            session_id = Some(id);
        } else if ![
            "Chunk ID:",
            "Wall time:",
            "Original token count:",
            "Warning: truncated output",
            "Total output lines:",
        ]
        .iter()
        .any(|p| line.starts_with(p))
        {
            break;
        }
        body_start += line.len() + 1;
    }
    if body_start == 0 && shell::regex!(r"^\S+ (?:verification )?failed:").is_match(text) {
        status = "Failure".into();
    }
    (status, session_id)
}
