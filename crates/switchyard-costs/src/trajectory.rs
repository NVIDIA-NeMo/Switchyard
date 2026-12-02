// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trajectory events and activity categories for logs and observed traffic.
//!
//! Records retain source order. Usage events contain newly observed tokens, so
//! repeated cumulative usage reports do not count the same tokens twice.
//! Tool categories describe intent. Shell and inline Python inspection is heuristic.
//!
//! ```
//! use switchyard_costs::trajectory::{extract, Category};
//!
//! let jsonl = br#"{"type":"response_item","payload":{"type":"function_call","name":"exec_command","arguments":{"cmd":"cargo test"}}}"#;
//! let trajectory = extract(&jsonl[..])?;
//! let tool = trajectory.events[0].tool.as_ref().unwrap();
//! assert_eq!(tool.category(), Some(Category::Verification));
//! # Ok::<(), std::io::Error>(())
//! ```

mod python;
mod shell;

use std::{collections::HashMap, io::BufRead};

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

/// A shell command retains either its raw text or its original argument list.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Command {
    Text(String),
    Args(Vec<String>),
}

/// Tool inputs shared by both transcript readers.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct ToolCall {
    pub description: String,
    /// Native-tool category. Use `category()` to include shell classification.
    pub category: Option<Category>,
    pub command: Option<Command>,
    pub name: String,
    pub inputs: Map<String, Value>,
    /// Session working directory, as recorded in the transcript.
    pub cwd: String,
}

impl ToolCall {
    /// Separate shell actions in source order; native tools have one operation.
    pub fn operations(&self) -> Vec<Operation> {
        let cwd = [self.inputs.get("cwd"), self.inputs.get("workdir")]
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .find(|s| !s.is_empty())
            .unwrap_or(&self.cwd);
        let root = if self.cwd.is_empty() { cwd } else { &self.cwd };
        match &self.command {
            Some(Command::Text(text)) => shell::operations_in(text, cwd, root),
            Some(Command::Args(args)) => shell::operations_in(&shell::join(args), cwd, root),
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
                    category: shell::scratch_category(self.category, &paths, root),
                }]
            }
        }
    }

    /// Highest-priority activity observed in this call's instructions.
    pub fn category(&self) -> Option<Category> {
        self.operations().iter().filter_map(|op| op.category).min()
    }
}

/// The kinds of events retained by the transcript readers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Turn,
    TurnEnd,
    Prompt,
    Model,
    Step,
    Tool,
    Result,
    Usage,
    Stop,
}

/// A status and output body. The status preserves the Python extractor's labels.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ToolResult(pub String, pub String);

/// One source observation. Result events link to tools through `call_id`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Event {
    pub kind: EventKind,
    pub turn_id: String,
    pub timestamp: String,
    pub text: String,
    pub call_id: Option<String>,
    pub tool: Option<ToolCall>,
    pub result: Option<ToolResult>,
    pub session_id: Option<String>,
    pub tokens: Option<u64>,
}

impl Event {
    pub(crate) fn new(kind: EventKind, turn: &str, timestamp: &str) -> Self {
        Self {
            kind,
            turn_id: turn.into(),
            timestamp: timestamp.into(),
            text: String::new(),
            call_id: None,
            tool: None,
            result: None,
            session_id: None,
            tokens: None,
        }
    }

    pub(crate) fn text(kind: EventKind, turn: &str, timestamp: &str, text: &str) -> Self {
        Self {
            text: text.into(),
            ..Self::new(kind, turn, timestamp)
        }
    }
}

/// Extracted events and the number of malformed JSONL lines omitted.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Extraction {
    pub events: Vec<Event>,
    pub skipped_lines: usize,
}

/// Read JSONL, repairing the known unescaped quote after `<redacted>`.
/// Empty lines and leading metadata are ignored. I/O failures are returned.
pub fn extract(reader: impl BufRead) -> std::io::Result<Extraction> {
    let mut records = Vec::new();
    let mut skipped_lines = 0;
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str(&line)
            .or_else(|_| serde_json::from_str(&repair_redaction(&line)))
        {
            Ok(record) => records.push(record),
            Err(_) => skipped_lines += 1,
        }
    }
    Ok(Extraction {
        events: transcript_events(&records),
        skipped_lines,
    })
}

fn repair_redaction(line: &str) -> String {
    let mut repaired = String::new();
    let mut remaining = line;
    while let Some(i) = remaining.find("<redacted>\"") {
        let end = i + "<redacted>".len();
        repaired.push_str(&remaining[..end]);
        if i == 0 || remaining.as_bytes()[i - 1] != b'\\' {
            repaired.push('\\');
        }
        repaired.push('"');
        remaining = &remaining[end + 1..];
    }
    repaired.push_str(remaining);
    repaired
}

/// Detect the transcript format from the first recognized record.
pub fn transcript_events(records: &[Value]) -> Vec<Event> {
    for (i, entry) in records.iter().enumerate() {
        match string(entry, "type") {
            "session_meta" | "turn_context" | "event_msg" | "response_item" => {
                return codex_events(&records[i..]);
            }
            "user" | "assistant" if entry["message"].is_object() => {
                return claude_events(&records[i..]);
            }
            _ => {}
        }
    }
    Vec::new()
}

fn string<'a>(value: &'a Value, key: &str) -> &'a str {
    value[key].as_str().unwrap_or("")
}
fn id(value: &Value, key: &str) -> Option<String> {
    value[key].as_str().map(str::to_owned)
}
fn nonempty<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value[key].as_str().filter(|s| !s.is_empty())
}
fn object(value: &Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}
fn blocks(value: &Value) -> impl Iterator<Item = &Value> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter(|v| v.is_object())
}

fn arguments(payload: &Value) -> Map<String, Value> {
    match &payload["arguments"] {
        Value::String(text) => serde_json::from_str::<Value>(text)
            .map(|v| object(&v))
            .unwrap_or_default(),
        value => object(value),
    }
}

/// Normalize a Codex tool while preserving its raw shell command and inputs.
pub fn codex_tool(payload: &Value, cwd: &str) -> ToolCall {
    use Category::*;
    let kind = string(payload, "type");
    let name = string(payload, "name");
    let mut tool = ToolCall {
        description: "unknown".into(),
        category: Some(UnclassifiedTool),
        command: None,
        name: String::new(),
        inputs: Map::new(),
        cwd: cwd.into(),
    };
    match kind {
        "web_search_call" => {
            tool.description = web_label(&payload["action"]);
            tool.category = Some(Exploration);
            tool.name = "web_search".into();
            tool.inputs = object(&payload["action"]);
        }
        "local_shell_call" => {
            tool.description = "local_shell".into();
            if string(&payload["action"], "type") == "exec"
                && let Some(args) = payload["action"]["command"].as_array()
                && !args.is_empty()
                && let Some(args) = args
                    .iter()
                    .map(|v| v.as_str().map(str::to_owned))
                    .collect::<Option<Vec<_>>>()
            {
                tool.command = Some(Command::Args(args));
            }
        }
        _ if name == "apply_patch" => {
            let patch = payload
                .get("input")
                .filter(|v| !v.is_null() && **v != "")
                .or_else(|| payload.get("arguments"))
                .cloned()
                .unwrap_or(Value::String(String::new()));
            tool = patch_tool(patch, cwd);
        }
        _ if !name.is_empty() => tool = function_tool(name, arguments(payload), cwd),
        _ if !kind.is_empty() && !matches!(kind, "function_call" | "custom_tool_call") => {
            tool.description = kind.strip_suffix("_call").unwrap_or(kind).into()
        }
        _ => {}
    }
    tool
}

fn patch_tool(patch: Value, cwd: &str) -> ToolCall {
    ToolCall {
        description: patch_label(patch.as_str().unwrap_or("")),
        category: Some(Category::ArtifactEditing),
        command: None,
        name: "apply_patch".into(),
        inputs: Map::from_iter([("patch".into(), patch)]),
        cwd: cwd.into(),
    }
}

fn function_tool(name: &str, inputs: Map<String, Value>, cwd: &str) -> ToolCall {
    ToolCall {
        description: name.into(),
        category: Some(match name {
            "update_plan" | "write_stdin" => Category::Orchestration,
            _ => Category::UnclassifiedTool,
        }),
        command: if name == "exec_command" {
            inputs
                .get("cmd")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(|s| Command::Text(s.into()))
        } else {
            None
        },
        name: name.into(),
        inputs,
        cwd: cwd.into(),
    }
}

/// Adapt normalized tool inputs to the shared activity classifier.
pub(crate) fn ir_tool(
    call: &switchyard_protocol::ToolCall,
    request: &switchyard_protocol::LlmRequest,
) -> ToolCall {
    use switchyard_protocol::codex_namespaces::{split_qualified_name, tool_namespaces};
    let name = tool_namespaces(&request.extensions)
        .and_then(|namespaces| split_qualified_name(namespaces, &call.name))
        .map(|(name, _)| name)
        .unwrap_or(&call.name);
    let mut tool = match name {
        "apply_patch" => patch_tool(
            call.arguments
                .get("input")
                .cloned()
                .unwrap_or_else(|| call.arguments.clone()),
            "",
        ),
        "exec_command" | "update_plan" | "write_stdin" => {
            function_tool(name, object(&call.arguments), "")
        }
        _ => claude_tool_fields(name, object(&call.arguments), ""),
    };
    tool.name.clone_from(&call.name);
    tool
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
        ..Event::new(EventKind::Result, turn, "")
    }
}

fn web_label(action: &Value) -> String {
    match string(action, "type") {
        "search" => {
            let queries = action["queries"]
                .as_array()
                .filter(|v| !v.is_empty())
                .map(|v| v.iter().filter_map(Value::as_str).collect::<Vec<_>>())
                .unwrap_or_else(|| vec![string(action, "query")]);
            format!("web_search: {}", queries.join(" | "))
        }
        "open_page" => format!("web_search open_page: {}", string(action, "url")),
        "find_in_page" => format!(
            "web_search find_in_page: '{}' in {}",
            string(action, "pattern"),
            string(action, "url")
        ),
        _ => "web_search".into(),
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

// Match json.dumps' default spacing and ASCII escaping for non-text outputs.
fn python_json(value: &Value) -> String {
    match value {
        Value::String(text) => {
            let mut output = String::from("\"");
            for c in text.chars() {
                match c {
                    '"' => output.push_str("\\\""),
                    '\\' => output.push_str("\\\\"),
                    '\n' => output.push_str("\\n"),
                    '\r' => output.push_str("\\r"),
                    '\t' => output.push_str("\\t"),
                    '\u{8}' => output.push_str("\\b"),
                    '\u{c}' => output.push_str("\\f"),
                    c if !(' '..='~').contains(&c) => {
                        for unit in c.encode_utf16(&mut [0; 2]) {
                            output.push_str(&format!("\\u{unit:04x}"));
                        }
                    }
                    _ => output.push(c),
                }
            }
            output.push('"');
            output
        }
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(python_json)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(values) => format!(
            "{{{}}}",
            values
                .iter()
                .map(|(k, v)| format!(
                    "{}: {}",
                    python_json(&Value::String(k.clone())),
                    python_json(v)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Number(number) => {
            let text = if number.is_f64() {
                number
                    .as_f64()
                    .map(|value| format!("{value:?}"))
                    .unwrap_or_else(|| number.to_string())
            } else {
                number.to_string()
            };
            if let Some((mantissa, exponent)) = text.split_once('e')
                && let Ok(exponent) = exponent.parse::<i32>()
            {
                format!("{mantissa}e{exponent:+03}")
            } else {
                text
            }
        }
        _ => value.to_string(),
    }
}

/// Remove Codex execution headers and retain the reported result status.
pub fn tool_result(output: &Value) -> ToolResult {
    match output.as_str() {
        Some(text) => text_result(text),
        None => text_result(&python_json(output)),
    }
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

fn codex_events(records: &[Value]) -> Vec<Event> {
    use EventKind::*;
    let mut events = Vec::new();
    let mut turn = "unknown";
    let mut previous_tokens = 0;
    let mut cwd = "";
    for entry in records {
        let payload = &entry["payload"];
        let timestamp = string(entry, "timestamp");
        let kind = string(payload, "type");
        match string(entry, "type") {
            "session_meta" | "turn_context" if payload.is_object() => {
                cwd = payload["cwd"].as_str().unwrap_or(cwd);
                if string(entry, "type") == "turn_context"
                    && let Some(model) = payload["model"].as_str()
                {
                    events.push(Event::text(
                        Model,
                        nonempty(payload, "turn_id").unwrap_or(turn),
                        "",
                        model,
                    ));
                }
            }
            "event_msg" => match kind {
                "task_started" => {
                    turn = nonempty(payload, "turn_id").unwrap_or("unknown");
                    events.push(Event::new(Turn, turn, ""));
                }
                "task_complete" => events.push(Event::new(
                    TurnEnd,
                    nonempty(payload, "turn_id").unwrap_or(turn),
                    timestamp,
                )),
                "token_count" => {
                    if let Some(total) =
                        payload["info"]["total_token_usage"]["total_tokens"].as_u64()
                    {
                        let delta = total.saturating_sub(previous_tokens);
                        previous_tokens = total;
                        if delta > 0 {
                            events.push(Event {
                                tokens: Some(delta),
                                ..Event::new(Usage, turn, timestamp)
                            });
                        }
                    }
                }
                "item_completed" if string(&payload["item"], "type") == "UserMessage" => {
                    let text: String = blocks(&payload["item"]["content"])
                        .map(|v| string(v, "text"))
                        .collect();
                    events.push(Event::text(
                        Prompt,
                        nonempty(payload, "turn_id").unwrap_or(turn),
                        "",
                        &text,
                    ));
                }
                _ => {}
            },
            "response_item" => {
                if matches!(kind, "function_call_output" | "custom_tool_call_output") {
                    let output = payload
                        .get("output")
                        .cloned()
                        .unwrap_or(Value::String(String::new()));
                    events.push(Event {
                        call_id: id(payload, "call_id"),
                        result: Some(tool_result(&output)),
                        session_id: output.as_str().and_then(running_session),
                        ..Event::new(Result, "unknown", timestamp)
                    });
                    continue;
                }
                turn = payload["internal_chat_message_metadata_passthrough"]["turn_id"]
                    .as_str()
                    .unwrap_or(turn);
                if kind == "reasoning" {
                    events.push(Event::text(Step, turn, timestamp, "Think"));
                } else if kind == "message" && string(payload, "role") == "assistant" {
                    events.push(Event::text(Step, turn, timestamp, "Content"));
                } else if kind.ends_with("_call") {
                    let web = kind == "web_search_call";
                    let result = web.then(|| {
                        let mut chars = nonempty(payload, "status").unwrap_or("unknown").chars();
                        let first = chars
                            .next()
                            .map(|c| c.to_uppercase().to_string())
                            .unwrap_or_default();
                        ToolResult(
                            format!("{first}{}", chars.as_str().to_lowercase()),
                            String::new(),
                        )
                    });
                    events.push(Event {
                        call_id: id(payload, "call_id")
                            .filter(|s| !s.is_empty())
                            .or_else(|| web.then(|| id(payload, "id")).flatten()),
                        tool: Some(codex_tool(payload, cwd)),
                        result,
                        ..Event::new(Tool, turn, timestamp)
                    });
                }
            }
            _ => {}
        }
    }
    events
}

/// Flatten Claude text blocks and retain a marker for each image.
pub fn claude_content(content: &Value) -> String {
    if let Some(text) = content.as_str() {
        return text.into();
    }
    blocks(content)
        .filter_map(|block| match string(block, "type") {
            "text" => Some(string(block, "text")),
            "image" => Some("[image]"),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Normalize a Claude tool's inputs and native activity category.
pub fn claude_tool(block: &Value, cwd: &str) -> ToolCall {
    claude_tool_fields(
        nonempty(block, "name").unwrap_or("unknown"),
        object(&block["input"]),
        cwd,
    )
}

fn claude_tool_fields(name: &str, inputs: Map<String, Value>, cwd: &str) -> ToolCall {
    use Category::*;
    let category = match name {
        "Read" | "Grep" | "Glob" => Exploration,
        "Write" | "Edit" | "MultiEdit" => ArtifactEditing,
        "TodoWrite" | "Task" | "AskUserQuestion" | "write_stdin" => Orchestration,
        _ => UnclassifiedTool,
    };
    let command = if name == "Bash" {
        inputs
            .get("command")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(|s| Command::Text(s.into()))
    } else {
        None
    };
    let path = inputs
        .get("file_path")
        .and_then(Value::as_str)
        .filter(|p| !p.is_empty());
    let description = if category != UnclassifiedTool
        && let Some(path) = path
    {
        format!("{name}: {path}")
    } else {
        name.into()
    };
    ToolCall {
        description,
        category: Some(category),
        command,
        name: name.into(),
        inputs,
        cwd: cwd.into(),
    }
}

fn claude_result(block: &Value) -> ToolResult {
    let text = claude_content(&block["content"]);
    if block["is_error"].as_bool() == Some(true) {
        let (header, body) = text.split_once('\n').unwrap_or((&text, ""));
        if let Some(code) = exit_code(header, &["Exit code "]) {
            return ToolResult(format!("Failure, exit code {code}"), body.into());
        }
        ToolResult("Failure".into(), text)
    } else {
        ToolResult("Success".into(), text)
    }
}

fn claude_events(records: &[Value]) -> Vec<Event> {
    use EventKind::*;
    let mut events = Vec::new();
    let mut turn = "unknown".to_owned();
    let mut prompt_number = 0;
    let mut message_usage = HashMap::new();
    for entry in records {
        let role = string(entry, "type");
        let message = &entry["message"];
        if !matches!(role, "user" | "assistant") || !message.is_object() {
            continue;
        }
        let content = &message["content"];
        let timestamp = string(entry, "timestamp");
        if role == "user" {
            let results: Vec<_> = blocks(content)
                .filter(|b| string(b, "type") == "tool_result")
                .collect();
            if !results.is_empty() {
                events.extend(results.into_iter().map(|b| Event {
                    call_id: id(b, "tool_use_id"),
                    result: Some(claude_result(b)),
                    ..Event::new(Result, "unknown", timestamp)
                }));
            } else if content.is_string()
                || blocks(content).any(|b| matches!(string(b, "type"), "text" | "image"))
            {
                prompt_number += 1;
                turn = nonempty(entry, "uuid")
                    .or_else(|| nonempty(entry, "promptId"))
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("turn-{prompt_number}"));
                events.push(Event::text(Prompt, &turn, "", &claude_content(content)));
            }
            continue;
        }
        if let Some(model) = nonempty(message, "model").filter(|m| *m != "<synthetic>") {
            events.push(Event::text(Model, &turn, timestamp, model));
        }
        if let Some(stop) = message["stop_reason"].as_str() {
            events.push(Event::text(Stop, &turn, timestamp, stop));
        }
        if let Some(message_id) = nonempty(message, "id").or_else(|| nonempty(entry, "uuid")) {
            let total: u64 = [
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            ]
            .iter()
            .filter_map(|k| message["usage"][k].as_u64())
            .sum();
            let previous = message_usage.entry(message_id).or_insert(0);
            if total > *previous {
                events.push(Event {
                    tokens: Some(total - *previous),
                    ..Event::new(Usage, &turn, timestamp)
                });
                *previous = total;
            }
        }
        if content.is_string() {
            events.push(Event::text(Step, &turn, timestamp, "Content"));
        }
        for block in blocks(content) {
            match string(block, "type") {
                "thinking" | "redacted_thinking" => {
                    events.push(Event::text(Step, &turn, timestamp, "Think"))
                }
                "text" => events.push(Event::text(Step, &turn, timestamp, "Content")),
                "tool_use" => events.push(Event {
                    call_id: id(block, "id"),
                    tool: Some(claude_tool(block, string(entry, "cwd"))),
                    ..Event::new(Tool, &turn, timestamp)
                }),
                _ => {}
            }
        }
    }
    events
}
