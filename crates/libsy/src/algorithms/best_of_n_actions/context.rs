// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The verifier's view of the conversation: the task, the actions already taken, and
//! the newest observation. All limits count characters.

use std::collections::HashMap;

use switchyard_protocol::{ContentBlock, LlmRequest, Message, Role, ToolResult};

use super::candidate::render_arguments;
use super::prompts::fill;

const GOAL_MAX_CHARS: usize = 6000;
const STATE_MAX_CHARS: usize = 4000;
const HISTORY_MAX_CHARS: usize = 8000;
const HISTORY_MAX_ACTIONS: usize = 60;
const ACTION_MAX_CHARS: usize = 300;
const OBSERVATION_TAIL_CHARS: usize = 220;
/// Longest candidate text shown to the verifier before the middle is cut.
pub(super) const CANDIDATE_MAX_CHARS: usize = 12_000;

/// Conversation text shared by every comparison in one selection.
pub(super) struct VerifierContext {
    goal: String,
    history_section: String,
    state: String,
}

impl VerifierContext {
    pub(super) fn new(request: &LlmRequest) -> Self {
        let outputs = tool_outputs(&request.messages);
        let history = history(&request.messages, &outputs);
        let history = tail(history.trim(), HISTORY_MAX_CHARS);
        let history_section = if history.is_empty() {
            String::new()
        } else {
            format!(
                "\n## COMMANDS ALREADY EXECUTED (oldest first; the agent may be looping)\n{history}\n"
            )
        };
        Self {
            goal: head(&goal(&request.messages), GOAL_MAX_CHARS).to_string(),
            history_section,
            state: tail(&state(&request.messages), STATE_MAX_CHARS).to_string(),
        }
    }

    /// Fills a pairwise user template with this context and two rendered candidates.
    pub(super) fn pair_prompt(
        &self,
        template: &str,
        candidate_a: &str,
        candidate_b: &str,
    ) -> String {
        fill(
            template,
            &[
                ("goal", &self.goal),
                ("history_section", &self.history_section),
                ("state", &self.state),
                ("candidate_a", candidate_a),
                ("candidate_b", candidate_b),
            ],
        )
    }
}

fn head(text: &str, chars: usize) -> &str {
    match text.char_indices().nth(chars) {
        Some((end, _)) => &text[..end],
        None => text,
    }
}

fn tail(text: &str, chars: usize) -> &str {
    if chars == 0 {
        return "";
    }
    match text.char_indices().rev().nth(chars - 1) {
        Some((start, _)) => &text[start..],
        None => text,
    }
}

/// Shortens `text` to `limit` characters by removing the middle. The marker tells the
/// verifier that the action itself is complete, so a long action is not marked down.
pub(super) fn truncate_middle(text: &str, limit: usize) -> String {
    let total = text.chars().count();
    if limit == 0 || total <= limit {
        return text.to_string();
    }
    let marker = |hidden: usize| {
        format!(
            "\n[... {hidden} chars hidden for DISPLAY ONLY — this candidate's action is COMPLETE, not truncated; do not penalize ...]\n"
        )
    };
    let budget = limit.saturating_sub(marker(total).chars().count());
    let head_chars = (budget as f64 * 0.6) as usize;
    let tail_chars = budget - head_chars;
    if head_chars == 0 || tail_chars == 0 {
        return head(text, limit).to_string();
    }
    format!(
        "{}{}{}",
        head(text, head_chars),
        marker(total - head_chars - tail_chars),
        tail(text, tail_chars)
    )
}

fn tool_results(message: &Message) -> impl Iterator<Item = &ToolResult> {
    message.content.iter().filter_map(|block| match block {
        ContentBlock::ToolResult(result) => Some(result),
        _ => None,
    })
}

fn output_text(result: &ToolResult) -> String {
    result
        .content
        .iter()
        .map(|block| match block {
            ContentBlock::Text { text } | ContentBlock::Refusal { text } => text.as_str(),
            _ => "(non-text output)",
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Tool output text by tool call ID.
fn tool_outputs(messages: &[Message]) -> HashMap<&str, String> {
    messages
        .iter()
        .flat_map(tool_results)
        .map(|result| (result.tool_call_id.as_str(), output_text(result)))
        .collect()
}

/// The user's own text. This is the task the verifier checks progress against.
fn goal(messages: &[Message]) -> String {
    messages
        .iter()
        .filter(|message| message.role == Role::User)
        .flat_map(|message| &message.content)
        .filter_map(|block| match block {
            ContentBlock::Text { text } if !text.trim().is_empty() => Some(text.trim()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// The newest observation: the latest tool results, or the latest user message when
/// the user spoke after the last tool call.
fn state(messages: &[Message]) -> String {
    // Some formats carry tool results in a tool message and others in a user message,
    // so a message counts as tool output when it holds any result.
    let has_results = |message: &Message| tool_results(message).next().is_some();
    let last_results = messages.iter().rposition(has_results);
    let last_user = messages
        .iter()
        .rposition(|message| message.role == Role::User && !has_results(message));
    match (last_results, last_user) {
        (Some(end), user) if user.is_none_or(|user| end > user) => {
            // One step's results can be spread over several adjacent messages.
            let start = messages[..end]
                .iter()
                .rposition(|message| !has_results(message))
                .map_or(0, |before| before + 1);
            let names = messages
                .iter()
                .flat_map(|message| &message.content)
                .filter_map(|block| match block {
                    ContentBlock::ToolCall(call) => Some((call.id.as_str(), call.name.as_str())),
                    _ => None,
                })
                .collect::<HashMap<_, _>>();
            messages[start..=end]
                .iter()
                .flat_map(tool_results)
                .map(|result| {
                    let name = names
                        .get(result.tool_call_id.as_str())
                        .copied()
                        .unwrap_or("tool");
                    format!("[{name}]\n{}", output_text(result))
                })
                .collect::<Vec<_>>()
                .join("\n\n")
        }
        (_, Some(user)) => messages[user]
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Numbered list of executed tool calls with the end of each output.
fn history(messages: &[Message], outputs: &HashMap<&str, String>) -> String {
    let pairs = messages
        .iter()
        .filter(|message| message.role == Role::Assistant)
        .flat_map(|message| &message.content)
        .filter_map(|block| match block {
            ContentBlock::ToolCall(call) => {
                let output = outputs.get(call.id.as_str())?;
                let action = match call
                    .arguments
                    .get("command")
                    .and_then(|value| value.as_str())
                {
                    Some(command) => format!("{} {command}", call.name),
                    None => format!(
                        "{} {}",
                        call.name,
                        render_arguments(&call.arguments).replace('\n', " ")
                    ),
                };
                Some((action, output.trim()))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    let omitted = pairs.len().saturating_sub(HISTORY_MAX_ACTIONS);
    let mut lines = Vec::new();
    if omitted > 0 {
        lines.push(format!("(... {omitted} earlier action(s) omitted ...)"));
    }
    for (offset, (action, output)) in pairs[omitted..].iter().enumerate() {
        lines.push(format!(
            "{}. $ {}",
            omitted + offset + 1,
            head(action, ACTION_MAX_CHARS)
        ));
        if !output.is_empty() {
            lines.push(format!("   -> {}", tail(output, OBSERVATION_TAIL_CHARS)));
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use switchyard_protocol::ToolCall;

    use super::super::prompts::score_user;
    use super::*;

    fn tool_call(id: &str, name: &str, arguments: serde_json::Value) -> ContentBlock {
        ContentBlock::ToolCall(ToolCall {
            id: id.into(),
            name: name.into(),
            arguments,
        })
    }

    fn tool_result(role: Role, id: &str, output: &str) -> Message {
        Message::new(
            role,
            vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: id.into(),
                content: vec![ContentBlock::Text {
                    text: output.into(),
                }],
                is_error: None,
            })],
        )
    }

    fn conversation() -> LlmRequest {
        LlmRequest {
            messages: vec![
                Message::text(Role::User, " Fix the failing test. "),
                Message::new(
                    Role::Assistant,
                    vec![
                        ContentBlock::Text {
                            text: "Looking.".into(),
                        },
                        tool_call("c1", "bash", json!({"command": "pytest -q"})),
                    ],
                ),
                tool_result(Role::Tool, "c1", "1 failed\n"),
                Message::new(
                    Role::Assistant,
                    vec![
                        tool_call("c2", "read", json!({"path": "a.py", "limit": 5})),
                        tool_call("c3", "bash", json!({"command": "git status"})),
                    ],
                ),
                tool_result(Role::Tool, "c2", "def f():\n    return 1"),
                tool_result(Role::Tool, "c3", ""),
            ],
            ..LlmRequest::default()
        }
    }

    #[test]
    fn pair_prompt_holds_goal_history_state_and_both_candidates() {
        let context = VerifierContext::new(&conversation());
        assert_eq!(
            context.pair_prompt(score_user(), "tool: bash\ncommand: ls", "done"),
            "## ORIGINAL TASK (ground truth)\n\
             Fix the failing test.\n\
             \n\
             ## COMMANDS ALREADY EXECUTED (oldest first; the agent may be looping)\n\
             1. $ bash pytest -q\n   -> 1 failed\n\
             2. $ read path: a.py limit: 5\n   -> def f():\n    return 1\n\
             3. $ bash git status\n\
             \n\
             ## CURRENT TERMINAL STATE\n\
             [read]\ndef f():\n    return 1\n\n[bash]\n\n\
             \n\
             ## CANDIDATE A\n\
             tool: bash\ncommand: ls\n\
             \n\
             ## CANDIDATE B\n\
             done\n\
             \n\
             Compare the likely next states and return ONLY the required JSON object."
        );
    }

    #[test]
    fn state_follows_the_newest_user_message_or_user_carried_results() {
        let mut request = conversation();
        request
            .messages
            .push(Message::text(Role::User, "Also update the docs."));
        assert_eq!(state(&request.messages), "Also update the docs.");
        assert_eq!(
            goal(&request.messages),
            "Fix the failing test.\n\nAlso update the docs."
        );

        // Anthropic-style history carries tool results in a user message.
        request
            .messages
            .push(tool_result(Role::User, "c9", "from a user message"));
        assert_eq!(state(&request.messages), "[tool]\nfrom a user message");

        let empty = LlmRequest::default();
        let context = VerifierContext::new(&empty);
        assert_eq!(context.history_section, "");
        assert_eq!(context.state, "");
    }

    #[test]
    fn history_keeps_the_newest_actions_and_limits_each_line() {
        let mut request = LlmRequest::default();
        for index in 0..62 {
            let id = format!("c{index}");
            request.messages.push(Message::new(
                Role::Assistant,
                vec![tool_call(&id, "bash", json!({"command": "x".repeat(400)}))],
            ));
            request
                .messages
                .push(tool_result(Role::Tool, &id, &"y".repeat(300)));
        }
        let outputs = tool_outputs(&request.messages);
        let history = history(&request.messages, &outputs);
        let lines = history.lines().collect::<Vec<_>>();
        assert_eq!(lines[0], "(... 2 earlier action(s) omitted ...)");
        assert_eq!(lines[1], format!("3. $ bash {}", "x".repeat(295)));
        assert_eq!(lines[2], format!("   -> {}", "y".repeat(220)));
        assert_eq!(lines.len(), 121);
        assert_eq!(
            VerifierContext::new(&request)
                .history_section
                .chars()
                .count(),
            "\n## COMMANDS ALREADY EXECUTED (oldest first; the agent may be looping)\n\n".len()
                + 8000
        );
    }

    #[test]
    fn truncate_middle_keeps_both_ends_within_the_limit() {
        assert_eq!(truncate_middle("short", 10), "short");
        let text = format!("{}{}", "a".repeat(600), "é".repeat(600));
        let shortened = truncate_middle(&text, 400);
        // The marker is sized for the full length, so the result can be a little shorter.
        assert!((395..=400).contains(&shortened.chars().count()));
        assert!(shortened.starts_with("aaa"));
        assert!(shortened.ends_with("ééé"));
        assert!(
            shortened
                .contains(" chars hidden for DISPLAY ONLY — this candidate's action is COMPLETE")
        );
        // Too small for the marker: keep the head only.
        assert_eq!(truncate_middle(&text, 20), "a".repeat(20));
    }
}
