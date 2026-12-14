// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Append-time annotations over newly observed traffic.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use switchyard_protocol::{ContentBlock, LlmRequest, Message, Role, ToolCall, ToolResult};

use crate::trajectory::{self, Category, ContentSource, Event, EventKind, Operation, ToolStatus};

use super::SessionCall;

/// Trajectory evidence retained alongside one completed model call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CallAnnotations {
    /// New prompt, tool-result, and response events in observation order.
    /// Content is borrowed from the owning call through each event's source.
    pub events: Vec<Event>,
    /// Unique activity categories in first-occurrence order. These describe tool
    /// intent; a result arriving on a later call retains its original tool ID.
    pub states: Vec<Category>,
}

#[derive(Clone, Default)]
pub(super) struct TrajectoryHistory {
    agents: HashMap<Option<String>, AgentHistory>,
}

impl TrajectoryHistory {
    pub(super) fn annotate(&mut self, call: &SessionCall, call_index: usize) -> CallAnnotations {
        let agent_id = call.agent_id();
        self.agents
            .entry(agent_id.map(str::to_owned))
            .or_default()
            .annotate(call, call_index)
    }
}

#[derive(Clone)]
struct PendingTool {
    call_index: usize,
    tool: ToolCall,
    operations: Vec<Operation>,
}

#[derive(Clone)]
struct RunningProcess {
    origin: PendingTool,
    diff_started: bool,
}

#[derive(Clone, Default)]
struct AgentHistory {
    seen_turns: HashSet<String>,
    pending_tools: HashMap<String, PendingTool>,
    running_processes: HashMap<String, RunningProcess>,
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
    fn result(&mut self, result: &ToolResult, source: ContentSource, events: &mut Vec<Event>) {
        let Some(tool) = self.pending_tools.remove(&result.tool_call_id) else {
            return;
        };
        let poll_session = (tool.tool.name == "write_stdin")
            .then(|| tool.tool.arguments.get("session_id"))
            .flatten()
            .and_then(|id| {
                id.as_str()
                    .map(str::to_owned)
                    .or_else(|| id.as_u64().map(|id| id.to_string()))
            });
        let process = poll_session
            .as_ref()
            .and_then(|id| self.running_processes.remove(id));
        let origin = process.as_ref().map_or(&tool, |process| &process.origin);
        let diff_started = process.as_ref().is_some_and(|process| process.diff_started);
        let mut event = trajectory::result::event(
            &origin.tool,
            &origin.operations,
            result,
            process
                .as_ref()
                .map(|process| process.origin.tool.id.clone()),
            diff_started,
        );
        event.origin_call_index = Some(tool.call_index);
        let diff_started = diff_started
            || event
                .artifact
                .as_ref()
                .is_some_and(|artifact| artifact.git_diff.is_some());
        let active = match event.execution.as_ref().map(|execution| execution.status) {
            Some(ToolStatus::Running) if tool.tool.name == "exec_command" => Some(tool),
            Some(ToolStatus::Running | ToolStatus::Unknown) => {
                process.map(|process| process.origin)
            }
            _ => None,
        };
        // Only exec_command can start a binding. Polls keep the requested ID,
        // and a duplicate reported ID cannot replace a live process.
        let tracked_session = poll_session.as_ref().or(event.session_id.as_ref());
        if let Some((session_id, origin)) = tracked_session.zip(active) {
            self.running_processes
                .entry(session_id.clone())
                .or_insert(RunningProcess {
                    origin,
                    diff_started,
                });
        }
        event.session_id = event.session_id.or(poll_session);
        event.source = Some(source);
        events.push(event);
    }

    fn annotate(&mut self, call: &SessionCall, call_index: usize) -> CallAnnotations {
        let mut annotations = CallAnnotations::default();
        let is_new_turn = call
            .turn_id()
            .is_some_and(|id| self.seen_turns.insert(id.into()));
        if is_new_turn {
            annotations.events.push(Event::new(EventKind::Turn));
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
        } else if self.previous_request.is_some()
            && history_prefix == blocks(previous).count()
            && history_prefix < blocks(current).count()
        {
            Some(history_prefix)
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
        for (message_index, message) in current.iter().enumerate() {
            let mut message_offset = 0;
            for segment in message
                .content
                .split_inclusive(|block| matches!(block, ContentBlock::ToolResult(_)))
            {
                let end = offset + segment.len();
                let result = match segment.last() {
                    Some(ContentBlock::ToolResult(result)) => Some(result),
                    _ => None,
                };
                if message.role == Role::User
                    && let Some(start) = prompt_start
                {
                    let prompt_end = segment.len() - usize::from(result.is_some());
                    let start = start.saturating_sub(offset).min(prompt_end);
                    if segment[start..prompt_end].iter().any(trajectory::is_text) {
                        annotations.events.push(Event {
                            source: Some(ContentSource::Request {
                                message: message_index,
                                blocks: message_offset + start..message_offset + prompt_end,
                            }),
                            ..Event::new(EventKind::Prompt)
                        });
                    }
                }
                if matches!(message.role, Role::User | Role::Tool)
                    && end > history_prefix
                    && let Some(result) = result
                {
                    self.result(
                        result,
                        ContentSource::Request {
                            message: message_index,
                            blocks: message_offset + segment.len() - 1
                                ..message_offset + segment.len(),
                        },
                        &mut annotations.events,
                    );
                }
                message_offset += segment.len();
                offset = end;
            }
        }

        let observed = &call.observed;
        annotations.events.push(Event::new(EventKind::Model));
        if let Some(response) = &observed.response {
            for (output_index, output) in response.outputs.iter().enumerate() {
                for (block_index, block) in output.content.iter().enumerate() {
                    let source = ContentSource::Response {
                        output: output_index,
                        blocks: block_index..block_index + 1,
                    };
                    let kind = match (output.role, block) {
                        (
                            Role::Assistant,
                            ContentBlock::Reasoning { .. }
                            | ContentBlock::Text { .. }
                            | ContentBlock::Refusal { .. },
                        ) => EventKind::Step,
                        (Role::Assistant, ContentBlock::ToolCall(tool)) => {
                            let tool = ToolCall {
                                name: trajectory::tool_name(tool, &observed.request).to_owned(),
                                ..tool.clone()
                            };
                            let operations = trajectory::tool_operations(&tool);
                            for state in operations.iter().filter_map(|op| op.category) {
                                if !annotations.states.contains(&state) {
                                    annotations.states.push(state);
                                }
                            }
                            if !tool.id.is_empty() {
                                self.pending_tools.insert(
                                    tool.id.clone(),
                                    PendingTool {
                                        call_index,
                                        tool,
                                        operations: operations.clone(),
                                    },
                                );
                            }
                            annotations.events.push(Event {
                                source: Some(source),
                                operations,
                                ..Event::new(EventKind::Tool)
                            });
                            continue;
                        }
                        (Role::Assistant | Role::Tool, ContentBlock::ToolResult(result)) => {
                            self.result(result, source, &mut annotations.events);
                            continue;
                        }
                        _ => continue,
                    };
                    annotations.events.push(Event {
                        source: Some(source),
                        ..Event::new(kind)
                    });
                }
                if output.role == Role::Assistant
                    && let Some(reason) = output.stop_reason
                {
                    annotations.events.push(Event {
                        source: Some(ContentSource::Response {
                            output: output_index,
                            blocks: 0..output.content.len(),
                        }),
                        stop_reason: Some(reason),
                        ..Event::new(EventKind::Stop)
                    });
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
                ..Event::new(EventKind::Usage)
            });
        }
        self.previous_request = Some(Arc::clone(&observed.request));
        annotations
    }
}
