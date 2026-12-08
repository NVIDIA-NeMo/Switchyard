// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evidence captured when a tool result becomes available.

use serde::{Deserialize, Serialize};
use switchyard_protocol::{ToolCall, ToolResult};

use super::{
    Category, FileAccessKind, Operation, ParsedInstruction, result_status, result_text,
    shell::{applies_patch, is_git_diff, regex, resolve},
    text_status, tool_cwd,
};

/// One immutable update in the session's tool-result history.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolResultUpdate {
    /// Zero-based position in result-arrival order, independent of model call order.
    pub index: usize,
    pub agent_id: Option<String>,
    /// Turn that carried the result, when the host supplies one.
    pub turn_id: Option<String>,
    pub tool_call_id: String,
    /// Model call that issued this tool. A poll also carries its original tool ID.
    pub origin_call_index: usize,
    pub process_origin_tool_call_id: Option<String>,
    pub execution: ExecutionState,
    pub artifact: ArtifactState,
}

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
    pub process_session_id: Option<String>,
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

/// Output from a standalone Git comparison. The trace may contain only part of it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitDiffObservation {
    pub command: String,
    pub text: String,
}

fn raw_command<'a>(name: &str, tool: &'a ToolCall) -> Option<&'a str> {
    let field = match name {
        "exec_command" => "cmd",
        "Bash" => "command",
        _ => return None,
    };
    tool.arguments.get(field)?.as_str()
}

fn standalone_instruction<'a>(
    name: &str,
    tool: &ToolCall,
    operations: &'a [Operation],
) -> Option<&'a ParsedInstruction> {
    let [operation] = operations else { return None };
    let [instruction] = operation.instructions.as_slice() else {
        return None;
    };
    (instruction.separator.is_empty() && raw_command(name, tool)?.trim() == instruction.text)
        .then_some(instruction)
}

pub(crate) fn evidence(
    name: &str,
    tool: &ToolCall,
    operations: &[Operation],
    result: &ToolResult,
) -> (ExecutionState, ArtifactState) {
    let (reported, process_session_id) = result_status(result);
    let output = result_text(result);
    let body = output
        .split_once("\nOutput:\n")
        .map_or(output.as_str(), |(_, body)| body);
    let (parsed, _) = text_status(&output);
    let failure_code =
        |status: &str| -> Option<i64> { status.strip_prefix("Failure, exit code ")?.parse().ok() };
    let exit_code = failure_code(&parsed)
        .or_else(|| failure_code(&reported))
        .or_else(|| (parsed == "Success").then_some(0));
    let shell = matches!(name, "exec_command" | "Bash");
    let status = match reported.as_str() {
        "Running" => ToolStatus::Running,
        "Success" if shell && exit_code.is_some_and(|code| code != 0) => ToolStatus::Failed,
        "Success" => ToolStatus::Succeeded,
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
    let error_signature = (status == ToolStatus::Failed || verification && !diagnostics.is_empty())
        .then(|| {
            let text = if diagnostics.is_empty() {
                reported.clone()
            } else {
                diagnostics.join("\n")
            };
            let normalized = regex!(r"0x[0-9a-fA-F]+|\d+").replace_all(&text, "<n>");
            blake3::hash(normalized.as_bytes()).to_hex().to_string()
        });
    let standalone = standalone_instruction(name, tool, operations);
    let shell_ran = status == ToolStatus::Succeeded
        && exit_code == Some(0)
        && standalone.is_some_and(|inst| {
            !inst.words.is_empty()
                && !inst.text.contains(['\n', '`', '$', '(', ')', '{', '}'])
                && !matches!(
                    inst.words[0].as_str(),
                    "bash" | "sh" | "zsh" | "if" | "while" | "for"
                )
        });
    let native_succeeded = status == ToolStatus::Succeeded
        && result.is_error == Some(false)
        && !shell
        && operations.len() == 1;
    let confirmed_operation_indices = if native_succeeded || shell_ran {
        vec![0]
    } else {
        vec![]
    };
    let git_diff = standalone
        .filter(|inst| is_git_diff(inst))
        .filter(|_| body.lines().any(|line| line.starts_with("diff --git ")))
        .map(|inst| GitDiffObservation {
            command: inst.text.clone(),
            text: body.into(),
        });
    let artifact = ArtifactState {
        changes: artifact_changes(name, tool, operations, native_succeeded),
        git_diff,
    };
    (
        ExecutionState {
            status,
            exit_code,
            process_session_id,
            error_signature,
            confirmed_operation_indices,
        },
        artifact,
    )
}

fn artifact_changes(
    name: &str,
    tool: &ToolCall,
    operations: &[Operation],
    confirmed: bool,
) -> Vec<ArtifactChange> {
    let cwd = tool_cwd(tool);
    let inputs = &tool.arguments;
    let mut changes = Vec::new();
    if name == "apply_patch" {
        if let Some(patch) = inputs.get("input").unwrap_or(inputs).as_str() {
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
        let header = [
            ("*** Add File: ", ChangeKind::Add),
            ("*** Update File: ", ChangeKind::Modify),
            ("*** Delete File: ", ChangeKind::Delete),
        ]
        .into_iter()
        .find_map(|(prefix, action)| line.strip_prefix(prefix).map(|path| (path.trim(), action)));
        if let Some((path, action)) = header {
            changes.extend(current.take());
            if !path.is_empty() {
                current = Some(ArtifactChange {
                    path: resolve(path, cwd),
                    action,
                    write_confirmed: confirmed,
                    content: Some(ArtifactContent::Patch { text: line.into() }),
                });
            }
        } else if line.trim_end() == "*** End Patch" {
            changes.extend(current.take());
        } else if let Some(ArtifactContent::Patch { text }) =
            current.as_mut().and_then(|change| change.content.as_mut())
        {
            text.push_str(line);
        }
    }
    changes.extend(current);
    changes
}
