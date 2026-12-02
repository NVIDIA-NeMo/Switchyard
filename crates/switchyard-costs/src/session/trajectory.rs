// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Append-time annotations over newly observed traffic.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use switchyard_protocol::{ContentBlock, LlmRequest, Message, Role, StopReason, ToolResult};

use crate::trajectory::{self, Category, Event, EventKind, Operation};

use super::SessionCall;

/// Trajectory evidence retained alongside one completed model call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CallAnnotations {
    /// New prompt, tool-result, and response events in observation order.
    /// Missing turn IDs use `unknown`; unavailable timestamps stay empty.
    pub events: Vec<Event>,
    /// Activities for tools issued by this response, in output order.
    pub tools: Vec<ToolActivity>,
    /// Unique activity categories in first-occurrence order. These describe tool
    /// intent; a result arriving on a later call retains its original tool ID.
    pub states: Vec<Category>,
}

/// Classified operations belonging to one normalized response tool call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolActivity {
    pub tool_call_id: String,
    pub operations: Vec<Operation>,
}

#[derive(Clone, Default)]
pub(super) struct TrajectoryHistory {
    agents: HashMap<Option<String>, AgentHistory>,
}

impl TrajectoryHistory {
    pub(super) fn annotate(&mut self, call: &SessionCall) -> CallAnnotations {
        self.agents
            .entry(call.agent_id().map(str::to_owned))
            .or_default()
            .annotate(call)
    }
}

#[derive(Clone, Default)]
struct AgentHistory {
    seen_turns: HashSet<String>,
    pending_tools: HashMap<String, String>,
    previous_request: Option<Arc<LlmRequest>>,
}

// Routing notes are request-local and do not belong to the agent conversation.
fn messages(request: &LlmRequest) -> &[Message] {
    &request.messages[..request
        .messages
        .len()
        .saturating_sub(request.temporary_note_count)]
}

fn blocks(messages: &[Message]) -> impl Iterator<Item = (Role, &ContentBlock)> {
    messages.iter().flat_map(|message| {
        message.content.iter().map(move |block| {
            // Anthropic carries results in user messages; other formats use tool messages.
            let role = match (message.role, block) {
                (Role::User | Role::Tool, ContentBlock::ToolResult(_)) => Role::Tool,
                _ => message.role,
            };
            (role, block)
        })
    })
}

impl AgentHistory {
    fn result(&mut self, result: &ToolResult, events: &mut Vec<Event>) {
        if let Some(turn) = self.pending_tools.remove(&result.tool_call_id) {
            events.push(trajectory::ir_result(result, &turn));
        }
    }

    fn annotate(&mut self, call: &SessionCall) -> CallAnnotations {
        let mut annotations = CallAnnotations::default();
        let turn = call.turn_id().unwrap_or("unknown");
        let is_new_turn = call
            .turn_id()
            .is_some_and(|id| self.seen_turns.insert(id.into()));
        if is_new_turn {
            annotations
                .events
                .push(Event::new(EventKind::Turn, turn, ""));
        }

        let current = messages(&call.observed.request);
        let previous = self
            .previous_request
            .as_deref()
            .map(messages)
            .unwrap_or_default();
        // Providers can merge adjacent messages or extend their content blocks.
        // Compare blocks and roles so message packaging does not replay results.
        let history_prefix = blocks(current)
            .zip(blocks(previous))
            .take_while(|(a, b)| a == b)
            .count();
        let prompt_start = if call.observed.request.is_compaction {
            None
        } else if is_new_turn || self.previous_request.is_none() {
            Some(
                current
                    .iter()
                    .take(current.len().saturating_sub(1))
                    .map(|message| message.content.len())
                    .sum(),
            )
        } else if history_prefix == blocks(previous).count() {
            Some(history_prefix)
        } else {
            // A divergent history gives no reliable boundary for a new prompt.
            None
        };
        let mut offset = 0;
        for message in current {
            for segment in message
                .content
                .split_inclusive(|block| matches!(block, ContentBlock::ToolResult(_)))
            {
                let end = offset + segment.len();
                if message.role == Role::User
                    && let Some(start) = prompt_start
                {
                    let start = start.saturating_sub(offset).min(segment.len());
                    if let Some(text) = trajectory::ir_text(&segment[start..]) {
                        annotations
                            .events
                            .push(Event::text(EventKind::Prompt, turn, "", &text));
                    }
                }
                if matches!(message.role, Role::User | Role::Tool)
                    && end > history_prefix
                    && let Some(ContentBlock::ToolResult(result)) = segment.last()
                {
                    self.result(result, &mut annotations.events);
                }
                offset = end;
            }
        }

        let observed = &call.observed;
        let model = observed
            .response
            .as_ref()
            .and_then(|response| response.model.as_deref())
            .unwrap_or(&observed.outcome.selected_model);
        annotations
            .events
            .push(Event::text(EventKind::Model, turn, "", model));
        if let Some(response) = &observed.response {
            for output in &response.outputs {
                for block in &output.content {
                    match (output.role, block) {
                        (Role::Assistant, ContentBlock::Reasoning { .. }) => annotations
                            .events
                            .push(Event::text(EventKind::Step, turn, "", "Think")),
                        (
                            Role::Assistant,
                            ContentBlock::Text { .. } | ContentBlock::Refusal { .. },
                        ) => annotations.events.push(Event::text(
                            EventKind::Step,
                            turn,
                            "",
                            "Content",
                        )),
                        (Role::Assistant, ContentBlock::ToolCall(tool)) => {
                            let normalized = trajectory::ir_tool(tool, &call.observed.request);
                            let operations = normalized.operations();
                            for state in operations.iter().filter_map(|op| op.category) {
                                if !annotations.states.contains(&state) {
                                    annotations.states.push(state);
                                }
                            }
                            annotations.tools.push(ToolActivity {
                                tool_call_id: tool.id.clone(),
                                operations,
                            });
                            if !tool.id.is_empty() {
                                self.pending_tools.insert(tool.id.clone(), turn.into());
                            }
                            annotations.events.push(Event {
                                call_id: Some(tool.id.clone()).filter(|id| !id.is_empty()),
                                tool: Some(normalized),
                                ..Event::new(EventKind::Tool, turn, "")
                            });
                        }
                        (Role::Assistant | Role::Tool, ContentBlock::ToolResult(result)) => {
                            self.result(result, &mut annotations.events)
                        }
                        _ => {}
                    }
                }
                if output.role == Role::Assistant
                    && let Some(reason) = output.stop_reason
                {
                    let reason = match reason {
                        StopReason::EndTurn => "end_turn",
                        StopReason::MaxTokens => "max_tokens",
                        StopReason::ToolUse => "tool_use",
                        StopReason::ContentFilter => "content_filter",
                        StopReason::Error => "error",
                        StopReason::Unknown => "unknown",
                    };
                    annotations
                        .events
                        .push(Event::text(EventKind::Stop, turn, "", reason));
                }
            }
        }
        // Usage is per model call, rather than the cumulative totals in log files.
        // Partial counts remain in ObservedCall without inventing a total.
        if let Some(tokens) = observed
            .outcome
            .usage
            .as_ref()
            .and_then(|usage| usage.total_tokens)
            .or_else(|| {
                observed
                    .response
                    .as_ref()
                    .and_then(|response| response.usage.total_tokens)
            })
        {
            annotations.events.push(Event {
                tokens: Some(tokens),
                ..Event::new(EventKind::Usage, turn, "")
            });
        }
        self.previous_request = Some(Arc::clone(&observed.request));
        annotations
    }
}
