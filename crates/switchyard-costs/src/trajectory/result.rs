// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evidence captured when a completed model call carries a tool result.

use serde::{Deserialize, Serialize};
use switchyard_protocol::{ToolCall, ToolResult};

use super::{
    Category, Event, EventKind, FileAccessKind, Operation, ParsedInstruction, patch_header,
    patch_input, patch_move, result_status, result_text,
    shell::{applies_patch, is_git_diff, regex, resolve},
    shell_command, tool_cwd,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolStatus {
    Running,
    Succeeded,
    Failed,
    Unknown,
}

/// Evidence about execution, separately from evidence about files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionState {
    pub status: ToolStatus,
    pub exit_code: Option<i64>,
    /// For a process poll, the tool call that started the process.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_origin_tool_call_id: Option<String>,
    /// Hash of the normalized diagnostic lines, when available.
    pub error_signature: Option<String>,
    /// Indices into the originating tool's operations. An empty list leaves
    /// execution unknown for each operation, including compound shell commands.
    pub confirmed_operation_indices: Vec<usize>,
}

/// File evidence contributed by one result.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactState {
    pub changes: Vec<ArtifactChange>,
    /// A comparison observed in tool output, with its original scope.
    pub git_diff: Option<GitDiffObservation>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactChange {
    pub path: String,
    pub action: ChangeKind,
    /// True when the result supports a write. False leaves the effect unknown.
    pub write_confirmed: bool,
    pub content: Option<ArtifactContent>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeKind {
    Add,
    Modify,
    Delete,
    Write,
}

/// Change text available in the original tool request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "format", rename_all = "snake_case")]
pub enum ArtifactContent {
    Patch { text: String },
    Replacement { edits: Vec<Replacement> },
    RequestedContent { text: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Replacement {
    pub before: String,
    pub after: String,
    pub replace_all: bool,
}

/// Output from one result of a standalone Git comparison. Polls may carry fragments.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitDiffObservation {
    pub command: String,
    pub text: String,
}

fn standalone_instruction<'a>(
    tool: &ToolCall,
    operations: &'a [Operation],
) -> Option<&'a ParsedInstruction> {
    let [operation] = operations else { return None };
    let [instruction] = operation.instructions.as_slice() else {
        return None;
    };
    (matches!(instruction.separator.as_str(), "" | "\n")
        && shell_command(tool)?.trim() == instruction.text)
        .then_some(instruction)
}

pub(crate) fn event(
    tool: &ToolCall,
    operations: &[Operation],
    result: &ToolResult,
    process_origin_tool_call_id: Option<String>,
    diff_started: bool,
) -> Event {
    let output = result_text(result);
    let (reported, process_session_id, exit_code) = result_status(result, &output);
    let output_body = output
        .split_once("\nOutput:\n")
        .or_else(|| output.split_once("\nFinal output:\n"))
        .map(|(_, body)| body);
    let body = output_body.unwrap_or(&output);
    let shell = matches!(tool.name.as_str(), "exec_command" | "Bash");
    // Responses tool outputs do not carry an error flag.
    let patch_succeeded = tool.name == "apply_patch"
        && result.is_error.is_none()
        && output.lines().next() == Some("Success. Updated the following files:");
    let status = match reported.as_str() {
        "Running" => ToolStatus::Running,
        "Success" if shell && exit_code.is_some_and(|code| code != 0) => ToolStatus::Failed,
        "Success" => ToolStatus::Succeeded,
        "Unknown" if patch_succeeded => ToolStatus::Succeeded,
        failure if failure.starts_with("Failure") => ToolStatus::Failed,
        _ => ToolStatus::Unknown,
    };
    let verification = operations
        .iter()
        .any(|op| op.category == Some(Category::Verification));
    let diagnostics: Vec<_> = body
        .lines()
        .filter(|line| {
            regex!(r"(?i)^(?:error\b|fatal:|FAIL(?:ED)?\b|--- FAIL:)|^\S+:\d+:\d+: ").is_match(line)
        })
        .take(12)
        .collect();
    let error_signature =
        (!diagnostics.is_empty() && (status == ToolStatus::Failed || verification)).then(|| {
            let text = diagnostics.join("\n");
            let normalized = regex!(r"0x[0-9a-fA-F]+|\d+").replace_all(&text, "<n>");
            blake3::hash(normalized.as_bytes()).to_hex().to_string()
        });
    let standalone = standalone_instruction(tool, operations);
    let shell_ran = status == ToolStatus::Succeeded
        && exit_code == Some(0)
        && standalone.is_some_and(|inst| {
            !inst.words.is_empty() && !inst.text.contains(['\n', '`', '$', '(', ')', '{', '}'])
        });
    let native_succeeded = status == ToolStatus::Succeeded
        && (result.is_error == Some(false) || patch_succeeded)
        && !shell
        && operations.len() == 1;
    let confirmed_operation_indices = if native_succeeded || shell_ran {
        vec![0]
    } else {
        vec![]
    };
    let git_diff = standalone
        .filter(|inst| is_git_diff(inst))
        .filter(|_| {
            (diff_started && output_body.is_some_and(|body| !body.is_empty()))
                || body.lines().any(|line| line.starts_with("diff --git "))
        })
        .map(|inst| GitDiffObservation {
            command: inst.text.clone(),
            text: body.into(),
        });
    let changes = artifact_changes(tool, operations, native_succeeded);
    Event {
        status: Some(reported),
        session_id: process_session_id,
        execution: Some(Box::new(ExecutionState {
            status,
            exit_code,
            process_origin_tool_call_id,
            error_signature,
            confirmed_operation_indices,
        })),
        artifact: (!changes.is_empty() || git_diff.is_some())
            .then(|| Box::new(ArtifactState { changes, git_diff })),
        ..Event::new(EventKind::Result)
    }
}

fn artifact_changes(
    tool: &ToolCall,
    operations: &[Operation],
    confirmed: bool,
) -> Vec<ArtifactChange> {
    let name = tool.name.as_str();
    let cwd = tool_cwd(tool);
    let inputs = &tool.arguments;
    let mut changes = Vec::new();
    if name == "apply_patch" {
        if let Some(patch) = patch_input(tool) {
            changes.extend(patch_changes(patch, cwd, confirmed));
        }
    } else if let Some(path) = inputs.get("file_path").and_then(serde_json::Value::as_str) {
        let content = match name {
            "Write" => inputs
                .get("content")
                .and_then(serde_json::Value::as_str)
                .map(|text| ArtifactContent::RequestedContent { text: text.into() }),
            "Edit" | "MultiEdit" => {
                let edits = inputs
                    .get("edits")
                    .and_then(serde_json::Value::as_array)
                    .map_or(std::slice::from_ref(inputs), Vec::as_slice)
                    .iter()
                    .filter_map(|edit| {
                        Some(Replacement {
                            before: edit.get("old_string")?.as_str()?.into(),
                            after: edit.get("new_string")?.as_str()?.into(),
                            replace_all: edit
                                .get("replace_all")
                                .and_then(serde_json::Value::as_bool)
                                .unwrap_or(false),
                        })
                    })
                    .collect::<Vec<_>>();
                (!edits.is_empty()).then_some(ArtifactContent::Replacement { edits })
            }
            _ => None,
        };
        if matches!(name, "Write" | "Edit" | "MultiEdit") && !path.is_empty() {
            let action = if name == "Write" {
                ChangeKind::Write
            } else {
                ChangeKind::Modify
            };
            changes.push(ArtifactChange {
                path: resolve(path, cwd),
                action,
                write_confirmed: confirmed,
                content,
            });
        }
    }
    for operation in operations {
        for instruction in &operation.instructions {
            // A literal Codex patch in a shell command retains its per-file sections.
            if let Some((_, patch)) = instruction.text.split_once("*** Begin Patch")
                && let Some((patch, _)) = patch.split_once("*** End Patch")
                && applies_patch(instruction)
            {
                changes.extend(patch_changes(patch, &instruction.cwd, false));
            }
        }
        for access in &operation.file_accesses {
            if access.kind == FileAccessKind::Write
                && !changes.iter().any(|change| change.path == access.path)
            {
                changes.push(ArtifactChange {
                    path: access.path.clone(),
                    action: ChangeKind::Write,
                    write_confirmed: false,
                    content: None,
                });
            }
        }
    }
    changes
}

fn patch_changes(patch: &str, cwd: &str, confirmed: bool) -> Vec<ArtifactChange> {
    let mut changes = Vec::new();
    let mut current: Option<ArtifactChange> = None;
    for line in patch.split_inclusive('\n') {
        if let Some((action, path)) = patch_header(line) {
            changes.extend(current.take());
            current = Some(ArtifactChange {
                path: resolve(path, cwd),
                action,
                write_confirmed: confirmed,
                content: Some(ArtifactContent::Patch { text: line.into() }),
            });
        } else if line.trim_end() == "*** End Patch" {
            changes.extend(current.take());
        } else if let Some(change) = current.as_mut() {
            if change.action == ChangeKind::Modify
                && let Some(path) = patch_move(line)
            {
                changes.push(ArtifactChange {
                    path: std::mem::replace(&mut change.path, resolve(path, cwd)),
                    action: ChangeKind::Delete,
                    write_confirmed: confirmed,
                    content: None,
                });
                change.action = ChangeKind::Add;
            }
            if let Some(ArtifactContent::Patch { text }) = change.content.as_mut() {
                text.push_str(line);
            }
        }
    }
    changes.extend(current);
    changes
}
