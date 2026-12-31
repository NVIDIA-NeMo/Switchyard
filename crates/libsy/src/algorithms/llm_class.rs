// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Judge-backed capability, escalation, and custom-policy routing.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use switchyard_protocol::{Category, ContentBlock, McpContent, Message, Role};

mod decision;
pub use decision::{
    DecisionChoice, DecisionJudgeConfig, DecisionThreshold, DirectClassifierConfig,
};
use decision::{DecisionClassifier, DirectClassifier};

use super::escalation;
use super::fall_through::FallThrough;
use super::util::affinity::{AffinityRouter, ClassifyTrigger, is_user_turn};
use super::util::classifier_contract::{
    ClassifierContract, ClassifierContractConfig, ClassifierResponseFormat,
};
use super::util::escalation::EscalationJudgeConfig;
use super::util::llm_judge::{
    ClassifierInput, JsonSchemaDecoder, JudgeClassifier, JudgePolicy, JudgeRuntimeConfig,
    SerdeDecoder, StructuredJudge,
};
use super::util::target_selector::TargetSelectorPolicy;
use super::util::{
    DEFAULT_JUDGE_CHAR_BUDGET, DEFAULT_JUDGE_MAX_OUTPUT_TOKENS, default_judge_char_budget,
    truncate_middle, validate_judge_char_budget,
};
use crate::core::algorithm::{Algorithm, Driver};
use crate::core::classifier::{Classification, Classifier, Score};
use crate::core::state::State;
use crate::{LibsyError, Result};
use switchyard_protocol::{Request, Response};

const PROMPT_TEMPLATE: &str = include_str!("../prompts/capability-classifier/prompt.md");
const SCHEMA_TEMPLATE: &str = include_str!("../prompts/capability-classifier/schema.json");
/// Telemetry label for this algorithm's spans, metrics, and logs.
const ALGORITHM_NAME: &str = "llm_task_classifier";

/// Restates the task after the conversation the judge is asked to route.
///
/// The rubric leads the request, which works while the payload is a single short
/// message. Once `recent_turn_window` includes real conversation, those instructions
/// sit far from the generation point and the judge sometimes *answers* the
/// conversation instead of classifying it — the reply then fails to parse, the
/// verdict is unavailable, and the turn silently falls back. Repeating the task at
/// the end is what reliably prevents that.
const TRAILING_ROUTING_INSTRUCTION: &str =
    "Route the conversation above. Output ONLY the routing JSON object, nothing else.";

/// Replacement text used when `judge_max_images = 0` omits an image on the latest user turn.
const IMAGE_OMITTED_TEXT: &str = "[image omitted]";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskClassifierVerdict {
    crux: String,
    primary_rule: String,
    capability_boundary: String,
    p_solve: f64,
}

impl TaskClassifierVerdict {
    /// Rejects malformed or internally inconsistent verdicts before policy evaluation.
    fn is_valid(&self) -> bool {
        (0.0..=1.0).contains(&self.p_solve)
            && !self.crux.trim().is_empty()
            && matches!(
                (
                    self.primary_rule.as_str(),
                    self.capability_boundary.as_str()
                ),
                ("SUP-1" | "SUP-2" | "SUP-3" | "SUP-4" | "SUP-5", "supported")
                    | ("UNC-1" | "UNC-2", "uncertain")
                    | ("LIM-1" | "LIM-2", "unsupported")
                    | ("none", "unmatched")
            )
    }

    /// Returns the number of threshold steps assigned to this capability boundary.
    ///
    /// `unmatched_steps` comes from the route configuration: a request that matches no
    /// capability rule has no evidence behind its solve probability, so operators can
    /// require more confidence for it than for an uncertain verdict.
    fn boundary_steps(&self, unmatched_steps: u8) -> Option<u8> {
        match self.capability_boundary.as_str() {
            "supported" => Some(0),
            "uncertain" => Some(1),
            "unmatched" => Some(unmatched_steps),
            "unsupported" => Some(2),
            _ => None,
        }
    }
}

/// Counts characters written by `Display` without allocating a buffer.
struct CharCounter(usize);

impl std::fmt::Write for CharCounter {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0 = self.0.saturating_add(s.chars().count());
        Ok(())
    }
}

fn json_chars(value: &Value) -> usize {
    let mut counter = CharCounter(0);
    let _ = write!(&mut counter, "{value}");
    counter.0
}

/// Counts characters a content block contributes to a judge payload.
///
/// Reasoning counts as 0 because it is stripped before calling the judge.
fn block_chars(block: &ContentBlock) -> usize {
    match block {
        ContentBlock::Text { text } | ContentBlock::Refusal { text } => text.chars().count(),
        ContentBlock::ToolCall(call) => call.name.chars().count() + json_chars(&call.arguments),
        ContentBlock::ToolResult(result) => result.content.iter().map(block_chars).sum(),
        ContentBlock::Mcp(McpContent::Call { server_name, call }) => {
            server_name.chars().count() + call.name.chars().count() + json_chars(&call.arguments)
        }
        ContentBlock::Mcp(McpContent::Result(result)) => {
            result.content.iter().map(block_chars).sum()
        }
        ContentBlock::Mcp(McpContent::Listing {
            server_name,
            tools,
            error,
            ..
        }) => {
            server_name.chars().count()
                + error.as_ref().map_or(0, |text| text.chars().count())
                + tools
                    .iter()
                    .map(|tool| {
                        tool.name.chars().count()
                            + tool
                                .description
                                .as_ref()
                                .map_or(0, |text| text.chars().count())
                            + json_chars(&tool.input_schema)
                    })
                    .sum::<usize>()
        }
        ContentBlock::Unknown { raw, .. } => json_chars(raw),
        ContentBlock::Reasoning { .. }
        | ContentBlock::Image { .. }
        | ContentBlock::Audio { .. }
        | ContentBlock::Video { .. }
        | ContentBlock::File { .. } => 0,
    }
}

/// Counts characters a message contributes to a judge payload.
///
/// When `omit_images` is true, image blocks count as the placeholder text that replaces them.
fn message_chars(message: &Message, omit_images: bool) -> usize {
    message
        .content
        .iter()
        .map(|block| {
            if omit_images && matches!(block, ContentBlock::Image { .. }) {
                IMAGE_OMITTED_TEXT.chars().count()
            } else {
                block_chars(block)
            }
        })
        .sum()
}

/// Counts characters in blocks that [`clip_to_budget`] never clips.
fn fixed_message_chars(message: &Message) -> usize {
    message
        .content
        .iter()
        .map(|block| match block {
            ContentBlock::Text { .. } | ContentBlock::Refusal { .. } => 0,
            _ => block_chars(block),
        })
        .sum()
}

/// Clips `Text` and `Refusal` blocks with [`truncate_middle`] so `messages` fit within `budget`.
///
/// Non-clippable blocks (such as tool calls and tool results) are charged first and never clipped.
/// Remaining space is distributed across clippable blocks via water-filling so short blocks stay
/// intact while oversized blocks share the remaining budget evenly. Blocks clipped to empty and
/// messages left with no content are removed.
fn clip_to_budget(messages: &mut Vec<Message>, budget: usize) {
    let mut fixed = 0usize;
    let mut clippable = Vec::new();
    for message in messages.iter() {
        for block in &message.content {
            match block {
                ContentBlock::Text { text } | ContentBlock::Refusal { text } => {
                    clippable.push(text.chars().count());
                }
                _ => fixed = fixed.saturating_add(block_chars(block)),
            }
        }
    }
    let text_budget = budget.saturating_sub(fixed);
    let text_total: usize = clippable.iter().sum();
    if text_total <= text_budget {
        return;
    }

    clippable.sort_unstable();
    let mut remaining = text_budget;
    let mut cap = 0usize;
    for (idx, &len) in clippable.iter().enumerate() {
        let left = clippable.len() - idx;
        let share = remaining / left;
        if len <= share {
            remaining -= len;
        } else {
            cap = share;
            break;
        }
    }

    for message in messages.iter_mut() {
        message.content.retain_mut(|block| match block {
            ContentBlock::Text { text } | ContentBlock::Refusal { text } => {
                if text.len() > cap && text.chars().nth(cap).is_some() {
                    *text = truncate_middle(text, cap);
                }
                !text.is_empty()
            }
            _ => true,
        });
    }
    messages.retain(|message| !message.content.is_empty());
}

/// The tool pair a block belongs to, as `(id, is_result)`, for ordinary and MCP calls.
fn tool_pair(block: &ContentBlock) -> Option<(&str, bool)> {
    match block {
        ContentBlock::ToolCall(call) => Some((call.id.as_str(), false)),
        ContentBlock::ToolResult(result) => Some((result.tool_call_id.as_str(), true)),
        ContentBlock::Mcp(McpContent::Call { call, .. }) => Some((call.id.as_str(), false)),
        ContentBlock::Mcp(McpContent::Result(result)) => Some((result.tool_call_id.as_str(), true)),
        _ => None,
    }
}

/// Drops whole non-clippable anchor blocks, largest first and with their pair,
/// until fixed anchor content fits within `char_budget` with room for text.
/// Returns the ids of dropped calls, whose tail results must go too.
fn drop_oversized_anchor_blocks(
    kept: &mut [(usize, Message)],
    char_budget: usize,
) -> HashSet<String> {
    let mut dropped_calls: HashSet<String> = HashSet::new();
    loop {
        let fixed: usize = kept.iter().map(|(_, m)| fixed_message_chars(m)).sum();
        if fixed < char_budget {
            break;
        }
        // The largest non-clippable anchor block, with its pair id when it has one.
        let largest = kept
            .iter()
            .flat_map(|(_, m)| m.content.iter())
            .filter(|block| {
                !matches!(
                    block,
                    ContentBlock::Text { .. } | ContentBlock::Refusal { .. }
                )
            })
            .max_by_key(|block| block_chars(block));
        let Some(largest) = largest.filter(|block| block_chars(block) > 0) else {
            break;
        };
        let pair_id = tool_pair(largest).map(|(id, _)| id.to_string());
        let largest = largest.clone();
        let mut removed_largest = false;
        for (_, message) in kept.iter_mut() {
            message
                .content
                .retain(|block| match (&pair_id, tool_pair(block)) {
                    (Some(id), Some((block_id, is_result))) if block_id == id => {
                        if !is_result {
                            dropped_calls.insert(id.clone());
                        }
                        false
                    }
                    _ if !removed_largest && block == &largest => {
                        removed_largest = true;
                        false
                    }
                    _ => true,
                });
        }
    }

    dropped_calls
}

/// Keeps the opening task and the last `recent_turn_window` turns after it that fit
/// within `char_budget`, returning whether [`clip_to_budget`] is needed.
///
/// A window of `0` keeps the anchors alone. Inline system and developer messages are
/// kept ahead of the task when `include_inline_instructions` is true. Each kept
/// message carries its index in `messages`.
///
/// Anchors are always kept, so an anchor holding an oversized tool result would
/// otherwise bypass the budget: [`clip_to_budget`] never clips tool blocks and would
/// zero the task text instead. Selection therefore drops whole non-clippable anchor
/// blocks, largest first and with their pair, until the fixed anchor content leaves
/// room for the task text. A tail result answering a dropped anchor call goes too,
/// so pairs are never split.
fn trim_messages(
    messages: &[Message],
    recent_turn_window: usize,
    char_budget: usize,
    include_inline_instructions: bool,
    omit_images_on: Option<usize>,
) -> (Vec<(usize, Message)>, bool) {
    let is_instruction = |message: &Message| matches!(message.role, Role::System | Role::Developer);
    let mut kept: Vec<(usize, Message)> = if include_inline_instructions {
        messages
            .iter()
            .enumerate()
            .filter(|(_, m)| is_instruction(m))
            .map(|(idx, m)| (idx, m.clone()))
            .collect()
    } else {
        Vec::new()
    };
    let Some(task) = messages.iter().position(is_user_turn) else {
        drop_oversized_anchor_blocks(&mut kept, char_budget);
        let needs_clip = kept
            .iter()
            .map(|(_, m)| message_chars(m, false))
            .sum::<usize>()
            > char_budget;
        return (kept, needs_clip);
    };
    kept.push((task, messages[task].clone()));

    let dropped_calls = drop_oversized_anchor_blocks(&mut kept, char_budget);
    let anchor_chars: usize = kept
        .iter()
        .map(|(idx, message)| message_chars(message, omit_images_on == Some(*idx)))
        .sum();
    let tail: Vec<&Message> = messages[task + 1..]
        .iter()
        .filter(|m| !is_instruction(m))
        .collect();
    let tail_indices: Vec<usize> = messages[task + 1..]
        .iter()
        .enumerate()
        .filter(|(_, m)| !is_instruction(m))
        .map(|(idx, _)| task + 1 + idx)
        .collect();
    let omit_tail = omit_images_on.and_then(|idx| {
        tail_indices
            .iter()
            .position(|&tail_idx| tail_idx == idx)
            .map(|pos| tail[pos])
    });
    let (start, tail_needs_clip) = window_start(
        &tail,
        recent_turn_window,
        char_budget.saturating_sub(anchor_chars),
        omit_tail,
    );
    for (pos, message) in tail.iter().enumerate().skip(start) {
        let mut message = (*message).clone();
        if !dropped_calls.is_empty() {
            message.content.retain(
                |block| !matches!(tool_pair(block), Some((id, true)) if dropped_calls.contains(id)),
            );
        }
        if !message.content.is_empty() {
            kept.push((tail_indices[pos], message));
        }
    }
    (kept, anchor_chars > char_budget || tail_needs_clip)
}

/// The first index of the trailing window within both `recent_turn_window` and `char_budget`,
/// and whether the returned suffix overflows `char_budget` and needs middle-trimming.
///
/// Counting messages alone can start the window between an assistant tool call and the
/// result answering it, leaving the judge a result whose call id was never introduced. The
/// start therefore moves back to the nearest one that keeps every tool pair whole.
///
/// One newest-to-oldest pass carries both the running character count and the ids still
/// waiting for a call. Direction is what makes it correct: ids repeat across a conversation,
/// and in this order a call is only ever seen after the results it could answer, so a later
/// call — already passed — clears nothing. If adding a message would exceed `char_budget`,
/// the pass stops at the earliest complete-pair boundary that fit (dropping an orphaned
/// result rather than sending it unpaired), except that a single oversized newest turn with
/// no unpaired tool results and clippable text is kept so [`clip_to_budget`] can middle-trim
/// it. A result whose call sits before the opening task, which trimming never reaches, keeps
/// the set non-empty to the end and falls back to the counted start when the tail fits the
/// budget.
fn window_start(
    tail: &[&Message],
    recent_turn_window: usize,
    char_budget: usize,
    omit_images_on: Option<&Message>,
) -> (usize, bool) {
    let counted = tail.len().saturating_sub(recent_turn_window);
    // An empty window holds no result to pair, and the loop below never visits its start.
    if counted == tail.len() {
        return (counted, false);
    }
    let mut unpaired: HashSet<&str> = HashSet::new();
    let mut chars = 0usize;
    let mut whole: Option<usize> = None;
    for (start, message) in tail.iter().enumerate().rev() {
        let omit = omit_images_on.is_some_and(|latest| std::ptr::eq(latest, *message));
        chars = chars.saturating_add(message_chars(message, omit));
        // Blocks reverse too, so a call answers a result only when it precedes it inside
        // one message as well as across messages.
        for block in message.content.iter().rev() {
            match tool_pair(block) {
                Some((id, true)) => {
                    unpaired.insert(id);
                }
                Some((id, false)) => {
                    unpaired.remove(id);
                }
                None => {}
            }
        }
        if chars > char_budget {
            // If even the newest turn overflows, keep it for middle-trimming when it leaves
            // no orphaned tool results and its non-clippable blocks fit strictly in budget.
            if whole.is_none()
                && start == tail.len() - 1
                && unpaired.is_empty()
                && fixed_message_chars(message) < char_budget
            {
                return (start, true);
            }
            return (whole.unwrap_or(tail.len()), false);
        }
        if unpaired.is_empty() {
            whole = Some(start);
            if start <= counted {
                return (start, false);
            }
        }
    }
    (counted, false)
}

// Tool results can carry the user role, but are not task instructions.
fn is_task_content(block: &ContentBlock) -> bool {
    !matches!(
        block,
        ContentBlock::ToolCall(_) | ContentBlock::ToolResult(_) | ContentBlock::Reasoning { .. }
    )
}

/// Keeps references to the opening task and latest user follow-up when they differ.
fn task_messages(messages: &[Message]) -> Vec<&Message> {
    let mut user_messages = messages
        .iter()
        .filter(|message| is_user_turn(message) && message.content.iter().any(is_task_content));
    let Some(opening_task) = user_messages.next() else {
        return Vec::new();
    };
    [Some(opening_task), user_messages.next_back()]
        .into_iter()
        .flatten()
        .collect()
}

fn latest_task_message(messages: &[Message]) -> Option<&Message> {
    messages
        .iter()
        .rfind(|message| is_user_turn(message) && message.content.iter().any(is_task_content))
}

/// Selects the task messages shown to capability and custom-schema classifiers.
struct TaskInput {
    recent_turn_window: Option<usize>,
    judge_max_images: Option<usize>,
    omit_inline_instructions: bool,
    judge_char_budget: usize,
}

impl TaskInput {
    fn includes(&self, block: &ContentBlock) -> bool {
        match block {
            ContentBlock::Reasoning { .. } => false,
            ContentBlock::Text { text } if text.is_empty() => false,
            _ => self.recent_turn_window.is_some() || is_task_content(block),
        }
    }

    fn messages_within_budget(&self, request: &Request, budget: usize) -> Vec<Message> {
        let all = &request.llm_request.messages;
        let omit_images_on = (self.judge_max_images == Some(0))
            .then(|| latest_task_message(all))
            .flatten()
            .and_then(|latest| all.iter().position(|m| std::ptr::eq(latest, m)));
        let (selected, needs_clip) = match self.recent_turn_window {
            Some(window) => trim_messages(
                all,
                window,
                budget,
                !self.omit_inline_instructions,
                omit_images_on,
            ),
            None => (
                task_messages(all)
                    .into_iter()
                    .map(|message| {
                        (
                            all.iter()
                                .position(|m| std::ptr::eq(message, m))
                                .unwrap_or(usize::MAX),
                            message.clone(),
                        )
                    })
                    .collect(),
                false,
            ),
        };
        let mut unbudgeted_chars = 0usize;
        let mut messages: Vec<Message> = selected
            .into_iter()
            .filter_map(|(idx, message)| {
                let message = &message;
                let omit = omit_images_on == Some(idx);
                let content: Vec<_> = message
                    .content
                    .iter()
                    .filter(|block| self.includes(block))
                    .map(|block| {
                        let block = if omit && matches!(block, ContentBlock::Image { .. }) {
                            ContentBlock::Text {
                                text: IMAGE_OMITTED_TEXT.into(),
                            }
                        } else {
                            block.clone()
                        };
                        if self.recent_turn_window.is_none() {
                            unbudgeted_chars = unbudgeted_chars.saturating_add(block_chars(&block));
                        }
                        block
                    })
                    .collect();
                (!content.is_empty()).then_some(Message {
                    role: message.role,
                    content,
                    phase: message.phase.clone(),
                })
            })
            .collect();
        if needs_clip || unbudgeted_chars > budget {
            clip_to_budget(&mut messages, budget);
        }
        messages
    }

    /// Selects conversation content without adding judge instructions.
    fn messages(&self, request: &Request) -> Vec<Message> {
        self.messages_within_budget(request, self.judge_char_budget)
    }
}

impl ClassifierInput for TaskInput {
    fn validate_request(&self, request: &Request) -> Result<()> {
        if let Some(limit) = self.judge_max_images.filter(|limit| *limit > 0)
            && let Some(latest) = latest_task_message(&request.llm_request.messages)
        {
            let count = latest
                .content
                .iter()
                .filter(|block| matches!(block, ContentBlock::Image { .. }))
                .count();
            if count > limit
                && self.recent_turn_window.is_none_or(|window| {
                    // Trim with the same reserved budget `build_messages` uses, so
                    // validation never rejects a message the judge never receives.
                    let latest_idx = request
                        .llm_request
                        .messages
                        .iter()
                        .position(|m| std::ptr::eq(latest, m));
                    trim_messages(
                        &request.llm_request.messages,
                        window,
                        self.judge_char_budget
                            .saturating_sub(TRAILING_ROUTING_INSTRUCTION.chars().count()),
                        !self.omit_inline_instructions,
                        None,
                    )
                    .0
                    .iter()
                    .any(|(idx, _)| Some(*idx) == latest_idx)
                })
            {
                return Err(LibsyError::InvalidRequest {
                    message: format!(
                        "latest user instruction message contains {count} images, exceeding judge_max_images = {limit}; sample images before routing"
                    ),
                });
            }
        }
        Ok(())
    }

    fn build_messages(&self, _state: &State, request: &Request) -> Vec<Message> {
        let budget = if self.recent_turn_window.is_some() {
            self.judge_char_budget
                .saturating_sub(TRAILING_ROUTING_INSTRUCTION.chars().count())
        } else {
            self.judge_char_budget
        };
        let mut messages = self.messages_within_budget(request, budget);
        // Only the windowed path carries assistant turns and tool traffic for the judge
        // to be distracted by. The default path is user task messages only — the anchor
        // and the latest follow-up — so there is nothing there to outrank.
        if self.recent_turn_window.is_some() {
            messages.push(Message::text(
                Role::User,
                TRAILING_ROUTING_INSTRUCTION.to_string(),
            ));
        }
        messages
    }
}

struct TaskClassifierPolicy {
    base_threshold: f64,
    threshold_step: f64,
    unmatched_steps: u8,
}

impl TaskClassifierPolicy {
    fn new(config: &LlmCapabilityConfig) -> Self {
        Self {
            base_threshold: config.base_threshold,
            threshold_step: config.threshold_step,
            unmatched_steps: config.unmatched_steps,
        }
    }

    /// Returns the required solve probability for one validated verdict.
    fn threshold(&self, verdict: &TaskClassifierVerdict) -> Option<f64> {
        let steps = verdict.boundary_steps(self.unmatched_steps)?;
        Some(self.base_threshold + f64::from(steps) * self.threshold_step)
    }
}

impl JudgePolicy for TaskClassifierPolicy {
    type Verdict = TaskClassifierVerdict;

    fn to_classification(
        &self,
        verdict: Option<&Self::Verdict>,
        driver: &Driver,
    ) -> Result<Classification> {
        // Judge output is untrusted. An absent, invalid, or inconsistent verdict is
        // ambiguous so the surrounding router applies its configured fallback.
        let Some(verdict) = verdict.filter(|verdict| verdict.is_valid()) else {
            return Ok(Classification::Ambiguous(vec![]));
        };
        // A usable verdict below the capability threshold is still a decision: the judge
        // does not trust the efficient tier with this task.
        let Some(threshold) = self.threshold(verdict) else {
            return Ok(Classification::Ambiguous(vec![]));
        };
        let category = if verdict.p_solve >= threshold
            || (threshold - verdict.p_solve).abs() <= f64::EPSILON
        {
            Category::Efficient
        } else {
            Category::Capable
        };
        // The chosen category may have no models configured. That is ambiguous, not an
        // error, so the surrounding router applies its configured fallback.
        let Some(target) = driver.models_for(&category).first().cloned() else {
            return Ok(Classification::Ambiguous(vec![]));
        };
        Ok(Classification::Scores(vec![Score {
            target,
            confidence: 1.0,
            category: Some(category),
            target_locked: false,
        }]))
    }
}

/// Maps valid verdicts to scores, invalid verdicts to a reason, and leaves absent verdicts alone.
fn capability_evidence(
    policy: &TaskClassifierPolicy,
    verdict: Option<&TaskClassifierVerdict>,
) -> Option<Value> {
    let verdict = verdict?;
    let Some(threshold) = verdict
        .is_valid()
        .then(|| policy.threshold(verdict))
        .flatten()
    else {
        return Some(serde_json::json!({
            "source": "fail_open",
            "reason_code": "invalid_verdict",
        }));
    };
    Some(serde_json::json!({
        "source": "llm-classifier",
        "score": verdict.p_solve,
        "threshold": threshold,
    }))
}

/// Settings shared by capability judges and their surrounding route.
#[derive(Clone, Debug)]
pub struct TaskClassifierConfig {
    /// The judge's prediction contract and routing policy.
    pub judge: CapabilityJudgeConfig,
    /// Routes to the capable tier on judge client failures and deadlines. Defaults to true.
    pub fail_open: bool,
    /// How often the classifier re-decides this session's target.
    pub classify_trigger: ClassifyTrigger,
    /// Uses the first user message as the SessionKey for sticky routing when session metadata is unavailable.
    pub message_hash_fallback: bool,
    /// `None` judges the opening task and latest user follow-up. `Some(n)` also
    /// includes the surrounding conversation using the last `n` turns.
    pub recent_turn_window: Option<usize>,
    /// Maximum images attached to the latest user instruction message; excess causes an error.
    /// `None` is unlimited; `Some(0)` omits those images from the judge input.
    /// Earlier messages, tool results, and the answer request are unchanged.
    pub judge_max_images: Option<usize>,
    /// Maximum characters in the messages sent to the classifier judge.
    pub judge_char_budget: usize,
}

/// Selects how a capability judge obtains and interprets its prediction.
#[derive(Clone, Debug)]
pub enum CapabilityJudgeConfig {
    /// A structured LLM verdict with a solve probability and capability boundary.
    Llm(LlmCapabilityConfig),
    /// A Choice score for the capable candidate succeeding where the efficient one fails.
    Decision(DecisionJudgeConfig),
}

impl Default for CapabilityJudgeConfig {
    fn default() -> Self {
        Self::Llm(LlmCapabilityConfig::default())
    }
}

/// Prompt, output, and solve-probability settings for an LLM capability judge.
#[derive(Clone, Debug)]
pub struct LlmCapabilityConfig {
    /// Lowest solve probability that routes a supported task to the efficient target.
    pub base_threshold: f64,
    /// Amount added per capability-boundary step: zero for supported, one for
    /// uncertain, `unmatched_steps` for unmatched, and two for unsupported.
    pub threshold_step: f64,
    /// Threshold steps applied to an unmatched verdict (no capability rule applies).
    ///
    /// Defaults to 1, the same as an uncertain verdict. 2 treats it like unsupported.
    pub unmatched_steps: u8,
    /// Prompt and verdict contract settings for the classifier judge.
    pub contract: ClassifierContractConfig,
    /// Maximum completion tokens available to the classifier verdict.
    pub max_output_tokens: u64,
    /// Whole-consultation bound on the judge call, in milliseconds. Covers the model
    /// call and the response drain; on expiry the judge is treated as unavailable and
    /// follows the route's `fail_open` setting. `None` is unbounded.
    pub judge_deadline_ms: Option<u64>,
}

impl Default for LlmCapabilityConfig {
    fn default() -> Self {
        Self {
            base_threshold: 0.0,
            threshold_step: 0.0,
            unmatched_steps: DEFAULT_UNMATCHED_STEPS,
            contract: ClassifierContractConfig::default(),
            max_output_tokens: DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
            judge_deadline_ms: None,
        }
    }
}

/// Flat serialized shape that maps prompt settings into the runtime contract.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskClassifierConfigWire {
    base_threshold: f64,
    #[serde(default = "default_fail_open")]
    fail_open: bool,
    #[serde(default)]
    threshold_step: f64,
    #[serde(default = "default_unmatched_steps")]
    unmatched_steps: u8,
    #[serde(default)]
    classify_trigger: ClassifyTrigger,
    #[serde(default)]
    message_hash_fallback: bool,
    #[serde(default)]
    recent_turn_window: Option<usize>,
    #[serde(default)]
    judge_max_images: Option<usize>,
    #[serde(default = "default_judge_char_budget")]
    judge_char_budget: usize,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    response_format_type: ClassifierResponseFormat,
    #[serde(default = "default_judge_max_output_tokens")]
    max_output_tokens: u64,
    #[serde(default)]
    judge_deadline_ms: Option<u64>,
}

impl<'de> Deserialize<'de> for TaskClassifierConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = TaskClassifierConfigWire::deserialize(deserializer)?;
        let mut contract = ClassifierContractConfig::default();
        if let Some(prompt) = wire.prompt {
            contract = contract.with_prompt(prompt);
        }
        contract = contract.with_response_format_type(wire.response_format_type);
        Ok(Self {
            judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                base_threshold: wire.base_threshold,
                threshold_step: wire.threshold_step,
                unmatched_steps: wire.unmatched_steps,
                contract,
                max_output_tokens: wire.max_output_tokens,
                judge_deadline_ms: wire.judge_deadline_ms,
            }),
            fail_open: wire.fail_open,
            classify_trigger: wire.classify_trigger,
            message_hash_fallback: wire.message_hash_fallback,
            recent_turn_window: wire.recent_turn_window,
            judge_max_images: wire.judge_max_images,
            judge_char_budget: wire.judge_char_budget,
        })
    }
}

const fn default_fail_open() -> bool {
    true
}

/// Unmatched verdicts share the uncertain step unless the route says otherwise.
pub const DEFAULT_UNMATCHED_STEPS: u8 = 1;

const fn default_unmatched_steps() -> u8 {
    DEFAULT_UNMATCHED_STEPS
}

const fn default_judge_max_output_tokens() -> u64 {
    DEFAULT_JUDGE_MAX_OUTPUT_TOKENS
}

impl Default for TaskClassifierConfig {
    fn default() -> Self {
        Self {
            judge: CapabilityJudgeConfig::default(),
            fail_open: default_fail_open(),
            classify_trigger: ClassifyTrigger::default(),
            message_hash_fallback: false,
            recent_turn_window: None,
            judge_max_images: None,
            judge_char_budget: DEFAULT_JUDGE_CHAR_BUDGET,
        }
    }
}

impl LlmCapabilityConfig {
    fn validate(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.base_threshold) {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "base_threshold must be between 0 and 1, got {}",
                    self.base_threshold
                ),
            });
        }
        if !self.threshold_step.is_finite() || self.threshold_step < 0.0 {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "threshold_step must be finite and greater than or equal to 0, got {}",
                    self.threshold_step
                ),
            });
        }
        if self.unmatched_steps > 2 {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "unmatched_steps must be 0, 1, or 2, got {}",
                    self.unmatched_steps
                ),
            });
        }
        let unsupported_threshold = self.base_threshold + 2.0 * self.threshold_step;
        if unsupported_threshold > 1.0 && unsupported_threshold - 1.0 > f64::EPSILON {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "base_threshold + 2 * threshold_step must be at most 1, got {unsupported_threshold}"
                ),
            });
        }
        if self.max_output_tokens == 0 {
            return Err(LibsyError::AlgorithmError {
                message: "max_output_tokens must be at least 1".to_string(),
            });
        }
        Ok(())
    }
}

impl TaskClassifierConfig {
    fn validate(&self) -> Result<()> {
        match &self.judge {
            CapabilityJudgeConfig::Llm(config) => config.validate()?,
            CapabilityJudgeConfig::Decision(config) => config.validate()?,
        }
        validate_judge_char_budget(self.judge_char_budget)?;
        // Only `every_request` is rejected: it retains no target, so a fallback identity has nothing to key on. Both retaining triggers can key the retained target on a message hash when the caller sends no session id.
        if self.message_hash_fallback && self.classify_trigger == ClassifyTrigger::EveryRequest {
            return Err(LibsyError::AlgorithmError {
                message:
                    "message_hash_fallback requires classify_trigger = new_session or user_turn"
                        .to_string(),
            });
        }
        Ok(())
    }
}

/// Policy that maps a custom classifier verdict to a routing target.
#[derive(Clone, Debug)]
pub enum CustomClassifierPolicy {
    /// Resolves a JSON Pointer and treats its string value as a model category.
    TargetSelector {
        /// JSON Pointer evaluated against each schema-validated verdict.
        selector: String,
    },
}

impl CustomClassifierPolicy {
    /// Creates a policy that selects a model category through a JSON Pointer.
    pub fn target_selector(selector: impl Into<String>) -> Self {
        Self::TargetSelector {
            selector: selector.into(),
        }
    }
}

/// Settings for a classifier whose JSON Schema and target-selection policy are user supplied.
#[derive(Clone, Debug)]
pub struct CustomClassifierConfig {
    /// System prompt sent to the classifier judge.
    pub prompt: String,
    /// Inner JSON Schema placed inside the provider's structured-output wrapper.
    pub response_schema: Value,
    /// Deterministic policy applied after the verdict passes schema validation.
    pub policy: CustomClassifierPolicy,
    /// How often the classifier re-decides this session's target.
    pub classify_trigger: ClassifyTrigger,
    /// Uses the first user message when session metadata is unavailable.
    pub message_hash_fallback: bool,
    /// Trailing conversation turns shown to the classifier judge.
    pub recent_turn_window: Option<usize>,
    /// Maximum images attached to the latest user instruction message; excess causes an error.
    /// `None` is unlimited; `Some(0)` omits those images from the judge input.
    /// Earlier messages, tool results, and the answer request are unchanged.
    pub judge_max_images: Option<usize>,
    /// Maximum characters in the messages sent to the classifier judge.
    pub judge_char_budget: usize,
    /// Maximum completion tokens available to the classifier verdict.
    pub max_output_tokens: u64,
    /// Whole-consultation bound on the judge call, in milliseconds. `None` is unbounded.
    pub judge_deadline_ms: Option<u64>,
}

impl CustomClassifierConfig {
    /// Creates a custom-schema classifier contract with conservative runtime defaults.
    pub fn new(
        prompt: impl Into<String>,
        response_schema: Value,
        policy: CustomClassifierPolicy,
    ) -> Self {
        Self {
            prompt: prompt.into(),
            response_schema,
            policy,
            classify_trigger: ClassifyTrigger::default(),
            message_hash_fallback: false,
            recent_turn_window: None,
            judge_max_images: None,
            judge_char_budget: DEFAULT_JUDGE_CHAR_BUDGET,
            max_output_tokens: DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
            judge_deadline_ms: None,
        }
    }

    fn validate(&self) -> Result<()> {
        validate_judge_char_budget(self.judge_char_budget)?;
        if self.max_output_tokens == 0 {
            return Err(LibsyError::AlgorithmError {
                message: "max_output_tokens must be at least 1".to_string(),
            });
        }
        // Only `every_request` is rejected: it retains no target, so a fallback identity has nothing to key on. Both retaining triggers can key the retained target on a message hash when the caller sends no session id.
        if self.message_hash_fallback && self.classify_trigger == ClassifyTrigger::EveryRequest {
            return Err(LibsyError::AlgorithmError {
                message:
                    "message_hash_fallback requires classify_trigger = new_session or user_turn"
                        .to_string(),
            });
        }
        Ok(())
    }
}

enum CustomPolicyRuntime {
    TargetSelector(TargetSelectorPolicy),
}

impl JudgePolicy for CustomPolicyRuntime {
    type Verdict = Value;

    fn to_classification(
        &self,
        verdict: Option<&Self::Verdict>,
        driver: &Driver,
    ) -> Result<Classification> {
        match self {
            Self::TargetSelector(policy) => policy.to_classification(verdict, driver),
        }
    }
}

/// Builds the affinity router a trigger calls for, if any.
fn affinity_router(
    trigger: ClassifyTrigger,
    message_hash_fallback: bool,
) -> Option<Arc<AffinityRouter>> {
    let router = match trigger {
        ClassifyTrigger::EveryRequest => return None,
        ClassifyTrigger::NewSession => AffinityRouter::new(),
        ClassifyTrigger::UserTurn => AffinityRouter::new().with_release_on_user_turn(),
    };
    let router = if message_hash_fallback {
        router.with_message_hash_fallback()
    } else {
        router
    };
    Some(Arc::new(router))
}

/// Routes requests through a capability, escalation, custom, or direct classifier mode.
pub struct LlmTaskClassifier {
    route: FallThrough,
    /// Classifier used when this router is embedded in another cascade.
    inner: Arc<dyn Classifier>,
}

struct ClassifierRouteConfig {
    default_target: Category,
    classify_trigger: ClassifyTrigger,
    message_hash_fallback: bool,
}

/// Terminal classifier for a cascade whose classifiers may all abstain.
/// Closes a cascade with the first runtime model in `category`.
pub struct DefaultCategoryClassifier(pub Category);

#[async_trait]
impl Classifier for DefaultCategoryClassifier {
    async fn score(
        &self,
        _state: &mut State,
        _request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let target = driver.first_model_for(&self.0)?;
        driver.set_evidence_if_empty(serde_json::json!({"source": "fall_open"}));
        Ok((
            Classification::Scores(vec![Score {
                target: target.clone(),
                confidence: 0.0,
                category: Some(self.0.clone()),
                target_locked: false,
            }]),
            None,
        ))
    }
}

/// Complete construction settings for one LLM classifier mode.
#[derive(Clone)]
#[non_exhaustive]
pub enum LlmClassifierConfig {
    /// Routes between efficient and capable targets from a task-level verdict.
    Capability {
        /// Capability classifier settings.
        config: TaskClassifierConfig,
    },
    /// Judges efficient responses and escalates after a confirmed streak.
    Escalation {
        /// Prompt and verdict contract settings for the escalation judge.
        contract: ClassifierContractConfig,
        /// Escalation policy settings.
        config: EscalationJudgeConfig,
        /// Maximum completion tokens available to the escalation verdict.
        max_output_tokens: u64,
        /// Whole-consultation bound on the escalation judge call, in milliseconds.
        judge_deadline_ms: Option<u64>,
    },
    /// Routes among model categories using a user-supplied schema and policy.
    Custom {
        /// Category selected when the judge does not produce a usable verdict.
        default_target: Category,
        /// Custom classifier settings.
        config: CustomClassifierConfig,
    },
    /// Routes to the model category a decision service selects.
    Direct {
        /// Category used when the decision call fails or returns an invalid choice.
        default_target: Category,
        /// Direct selection settings.
        config: DirectClassifierConfig,
    },
}

impl LlmTaskClassifier {
    /// Builds the classifier mode described by `config`.
    ///
    /// # Errors
    ///
    /// Returns an error when the selected mode's targets, contract, policy, or runtime
    /// settings are invalid.
    pub fn new(config: LlmClassifierConfig) -> Result<Self> {
        match config {
            LlmClassifierConfig::Capability { config } => Self::build_capability(config, false),
            LlmClassifierConfig::Escalation {
                contract,
                config,
                max_output_tokens,
                judge_deadline_ms,
            } => Self::build_escalation(contract, config, max_output_tokens, judge_deadline_ms),
            LlmClassifierConfig::Custom {
                default_target,
                config,
            } => Self::build_custom(default_target, config),
            LlmClassifierConfig::Direct {
                default_target,
                config,
            } => Self::build_direct(default_target, config),
        }
    }

    pub(super) fn build_capability(
        config: TaskClassifierConfig,
        omit_inline_decision_instructions: bool,
    ) -> Result<Self> {
        config.validate()?;
        let classify_trigger = config.classify_trigger;
        let message_hash_fallback = config.message_hash_fallback;
        let input = TaskInput {
            recent_turn_window: config.recent_turn_window,
            judge_max_images: config.judge_max_images,
            omit_inline_instructions: false,
            judge_char_budget: config.judge_char_budget,
        };
        let classifier: Arc<dyn Classifier> = match config.judge {
            CapabilityJudgeConfig::Llm(judge) => Arc::new(
                JudgeClassifier::new(
                    StructuredJudge::new(
                        input,
                        Self::load_capability_contract(&judge.contract)?,
                        SerdeDecoder::new(),
                        JudgeRuntimeConfig::new(judge.max_output_tokens)?
                            .with_deadline_ms(judge.judge_deadline_ms)?,
                    ),
                    TaskClassifierPolicy::new(&judge),
                )
                .with_error_recovery(config.fail_open)
                .with_evidence(capability_evidence),
            ),
            CapabilityJudgeConfig::Decision(judge) => Arc::new(DecisionClassifier::new(
                judge,
                input,
                config.fail_open,
                omit_inline_decision_instructions,
            )?),
        };
        Self::from_classifier(
            classifier,
            ClassifierRouteConfig {
                default_target: Category::Capable,
                classify_trigger,
                message_hash_fallback,
            },
        )
    }

    fn build_custom(default_target: Category, config: CustomClassifierConfig) -> Result<Self> {
        Self::from_classifier(
            Self::custom_classifier(&config, false, false)?,
            ClassifierRouteConfig {
                default_target,
                classify_trigger: config.classify_trigger,
                message_hash_fallback: config.message_hash_fallback,
            },
        )
    }

    fn build_direct(default_target: Category, config: DirectClassifierConfig) -> Result<Self> {
        if !config.options.contains(&default_target) {
            return Err(LibsyError::AlgorithmError {
                message: "direct default_target must be one of the options".into(),
            });
        }
        let route = ClassifierRouteConfig {
            default_target,
            classify_trigger: config.classify_trigger,
            message_hash_fallback: config.message_hash_fallback,
        };
        Self::from_classifier(Arc::new(DirectClassifier::new(config)?), route)
    }

    /// The judge face alone, for composite's own trigger and retained tier.
    pub(crate) fn custom_classifier(
        config: &CustomClassifierConfig,
        fail_open: bool,
        strict_verdicts: bool,
    ) -> Result<Arc<dyn Classifier>> {
        config.validate()?;
        let contract =
            ClassifierContract::from_inner_schema(&config.prompt, config.response_schema.clone())?;
        let policy = match &config.policy {
            CustomClassifierPolicy::TargetSelector { selector } => {
                CustomPolicyRuntime::TargetSelector(TargetSelectorPolicy::new(selector)?)
            }
        };
        let classifier = JudgeClassifier::new(
            StructuredJudge::new(
                TaskInput {
                    recent_turn_window: config.recent_turn_window,
                    judge_max_images: config.judge_max_images,
                    omit_inline_instructions: false,
                    judge_char_budget: config.judge_char_budget,
                },
                contract,
                JsonSchemaDecoder::new(),
                JudgeRuntimeConfig::new(config.max_output_tokens)?
                    .with_deadline_ms(config.judge_deadline_ms)?,
            ),
            policy,
        )
        .with_error_recovery(fail_open)
        .with_strict_verdicts(strict_verdicts);
        let classifier = if fail_open {
            classifier.with_evidence(|_, verdict| {
                verdict.map(|_| serde_json::json!({"source": "llm-classifier"}))
            })
        } else {
            classifier
        };
        Ok(Arc::new(classifier))
    }

    fn build_escalation(
        contract_config: ClassifierContractConfig,
        config: EscalationJudgeConfig,
        max_output_tokens: u64,
        judge_deadline_ms: Option<u64>,
    ) -> Result<Self> {
        let inner = escalation::build_classifier(
            contract_config,
            config,
            max_output_tokens,
            judge_deadline_ms,
        )?;
        Ok(Self {
            route: FallThrough::new_with_state()
                .with_name(ALGORITHM_NAME)
                .with_classifier(Arc::clone(&inner)),
            inner,
        })
    }

    /// Loads the packaged capability-classifier contract.
    fn load_capability_contract(config: &ClassifierContractConfig) -> Result<ClassifierContract> {
        ClassifierContract::from_config(config, PROMPT_TEMPLATE, SCHEMA_TEMPLATE)
    }

    /// Keeps affinity and fallback ordering identical across judge-backed modes.
    fn from_classifier(inner: Arc<dyn Classifier>, config: ClassifierRouteConfig) -> Result<Self> {
        // Only `every_request` is rejected: it retains no target, so a fallback identity has nothing to key on. Both retaining triggers can key the retained target on a message hash when the caller sends no session id.
        if config.message_hash_fallback && config.classify_trigger == ClassifyTrigger::EveryRequest
        {
            return Err(LibsyError::AlgorithmError {
                message:
                    "message_hash_fallback requires classify_trigger = new_session or user_turn"
                        .to_string(),
            });
        }
        // Affinity comes first so a retained assignment short-circuits the judge call.
        let mut route = FallThrough::new_with_state().with_name(ALGORITHM_NAME);
        if let Some(affinity) =
            affinity_router(config.classify_trigger, config.message_hash_fallback).as_ref()
        {
            // Both roles must share one `Arc` so the classifier reads what the processor wrote.
            route = route
                .with_processor(affinity.clone())
                .with_classifier(affinity.clone());
        }
        let fallback = DefaultCategoryClassifier(config.default_target);
        Ok(Self {
            route: route
                .with_classifier(inner.clone())
                .with_classifier(Arc::new(fallback)),
            inner,
        })
    }
}

#[async_trait]
impl Classifier for LlmTaskClassifier {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        self.inner.score(state, request, driver).await
    }
}

#[async_trait]
impl Algorithm for LlmTaskClassifier {
    fn name(&self) -> &str {
        "llm_task_classifier"
    }

    async fn route(
        self: Arc<Self>,
        driver: Driver,
        request: Request,
    ) -> Result<crate::RoutingOutcome> {
        self.route.execute(driver, request).await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use parking_lot::Mutex;
    use serde_json::Value;

    use super::*;
    use switchyard_protocol::{
        ContentBlock, ImageSource, InstructionBlock, LlmClientError, LlmRequest, Metadata, ModelId,
        ToolCall, ToolResult, completion_text, text_request, text_response,
    };

    use crate::algorithms::util::llm_judge::Judge;
    use crate::core::testing::{Serve, test_drive_with_models};
    use switchyard_protocol::{LlmResponse, Response};

    const TEST_THRESHOLD: f64 = 0.5;

    type CapabilityJudge = StructuredJudge<TaskInput, SerdeDecoder<TaskClassifierVerdict>>;

    fn llm_config(base_threshold: f64) -> LlmCapabilityConfig {
        LlmCapabilityConfig {
            base_threshold,
            ..LlmCapabilityConfig::default()
        }
    }

    #[test]
    fn judge_image_limit_applies_only_to_latest_user_instructions() -> Result<()> {
        let image = ContentBlock::Image {
            source: ImageSource::Url {
                url: "https://example.test/image.png".into(),
                detail: None,
            },
        };
        let mut request = classify_request();
        request.llm_request.messages = vec![Message {
            phase: None,
            role: Role::User,
            content: vec![
                image.clone(),
                ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "screenshot".into(),
                    content: vec![image.clone()],
                    is_error: None,
                }),
            ],
        }];
        request
            .llm_request
            .messages
            .insert(0, Message::new(Role::User, vec![image.clone(); 2]));
        request.llm_request.messages.push(Message::new(
            Role::User,
            vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: "later-screenshot".into(),
                content: vec![image.clone()],
                is_error: None,
            })],
        ));
        let original_messages = request.llm_request.messages.clone();
        let mut input = TaskInput {
            recent_turn_window: None,
            judge_max_images: Some(1),
            omit_inline_instructions: false,
            judge_char_budget: DEFAULT_JUDGE_CHAR_BUDGET,
        };
        input.validate_request(&request)?;
        input.recent_turn_window = Some(10);
        input.validate_request(&request)?;
        request.llm_request.messages[1].content.push(image.clone());
        assert!(matches!(
            input.validate_request(&request),
            Err(LibsyError::InvalidRequest { .. })
        ));
        request.llm_request.messages[1].content.pop();
        input.judge_max_images = Some(0);
        let messages = input.messages(&request);
        let omitted = ContentBlock::Text {
            text: "[image omitted]".into(),
        };
        assert_eq!(messages[0], original_messages[0]);
        assert_eq!(messages[2], original_messages[2]);
        assert_eq!(messages[1].content[0], omitted);
        let ContentBlock::ToolResult(result) = &messages[1].content[1] else {
            panic!("expected tool result");
        };
        assert_eq!(result.content, vec![image]);
        assert_eq!(request.llm_request.messages, original_messages);
        Ok(())
    }

    #[tokio::test]
    async fn decision_judge_rejects_excess_images_before_calling_the_judge() -> Result<()> {
        use crate::{RuntimeModels, drive};

        let image = ContentBlock::Image {
            source: ImageSource::Url {
                url: "https://example.test/frame.png".into(),
                detail: None,
            },
        };
        let mut request = classify_request();
        request
            .llm_request
            .messages
            .push(Message::new(Role::User, vec![image; 2]));
        let router: Arc<dyn Algorithm> =
            Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Capability {
                config: TaskClassifierConfig {
                    judge: CapabilityJudgeConfig::Decision(DecisionJudgeConfig::default()),
                    fail_open: true,
                    judge_max_images: Some(1),
                    ..TaskClassifierConfig::default()
                },
            })?);
        let models = Arc::new(RuntimeModels::new(runtime_models()));
        let result = drive(router, request, models, |_| async {
            panic!("the judge must not be called")
        })
        .await;
        assert!(matches!(result, Err(LibsyError::InvalidRequest { .. })));
        Ok(())
    }

    fn test_config(base_threshold: f64) -> TaskClassifierConfig {
        TaskClassifierConfig {
            judge: CapabilityJudgeConfig::Llm(llm_config(base_threshold)),
            ..TaskClassifierConfig::default()
        }
    }

    fn policy() -> TaskClassifierPolicy {
        TaskClassifierPolicy::new(&llm_config(TEST_THRESHOLD))
    }

    fn runtime_models() -> HashMap<Category, Vec<ModelId>> {
        [
            (Category::Judge, vec![ModelId::from("judge")]),
            (Category::Efficient, vec![ModelId::from("efficient")]),
            (Category::Capable, vec![ModelId::from("capable")]),
            (
                Category::Any,
                vec![ModelId::from("efficient"), ModelId::from("capable")],
            ),
        ]
        .into()
    }

    fn policy_driver() -> Driver {
        Driver::new("test", Arc::new(runtime_models().into())).0
    }

    fn verdict(
        p_solve: f64,
        capability_boundary: &str,
        primary_rule: &str,
    ) -> TaskClassifierVerdict {
        TaskClassifierVerdict {
            crux: "test crux".to_string(),
            primary_rule: primary_rule.to_string(),
            capability_boundary: capability_boundary.to_string(),
            p_solve,
        }
    }

    fn selected(
        policy: &TaskClassifierPolicy,
        verdict: Option<&TaskClassifierVerdict>,
    ) -> Result<ModelId> {
        policy
            .to_classification(verdict, &policy_driver())?
            .argmax(false)?
            .map(|score| score.target)
            .ok_or_else(|| LibsyError::AlgorithmError {
                message: "policy abstained".to_string(),
            })
    }

    /// Records what each target received; answers the judge with a supported verdict and
    /// every other target with a plain completion.
    #[derive(Default)]
    struct Recorder {
        calls: Mutex<Vec<String>>,
        call_roles: Mutex<Vec<(String, bool)>>,
        judge_max_output_tokens: Mutex<Vec<Option<u64>>>,
        judge_system_prompts: Mutex<Vec<String>>,
    }

    impl Recorder {
        fn calls(&self) -> Vec<String> {
            self.calls.lock().clone()
        }

        fn call_roles(&self) -> Vec<(String, bool)> {
            self.call_roles.lock().clone()
        }

        fn judge_max_output_tokens(&self) -> Vec<Option<u64>> {
            self.judge_max_output_tokens.lock().clone()
        }

        fn judge_system_prompts(&self) -> Vec<String> {
            self.judge_system_prompts.lock().clone()
        }

        fn serve(self: &Arc<Self>) -> impl Serve {
            let recorder = Arc::clone(self);
            move |model: ModelId, request: Request| {
                let recorder = Arc::clone(&recorder);
                async move {
                    let model = model.to_string();
                    recorder.calls.lock().push(model.clone());
                    recorder
                        .call_roles
                        .lock()
                        .push((model.clone(), model != "judge"));
                    let completion = if model == "judge" {
                        recorder
                            .judge_max_output_tokens
                            .lock()
                            .push(request.llm_request.output.max_output_tokens);
                        recorder.judge_system_prompts.lock().extend(
                            request
                                .llm_request
                                .instructions
                                .first()
                                .and_then(|instruction| {
                                    instruction.content.iter().find_map(|b| {
                                        if let ContentBlock::Text { text } = b {
                                            Some(text.clone())
                                        } else {
                                            None
                                        }
                                    })
                                }),
                        );
                        r#"{"crux":"bounded task","primary_rule":"SUP-1","capability_boundary":"supported","p_solve":0.9}"#.to_string()
                    } else {
                        format!("answer from {model}")
                    };
                    Ok(Response {
                        llm_response: LlmResponse::Agg(text_response(None, completion)),
                        metadata: request.metadata,
                        upstream_headers: http::HeaderMap::new(),
                    })
                }
            }
        }
    }

    /// The judge times out; every other target answers normally.
    fn unreachable_judge() -> impl Serve {
        |model: ModelId, request: Request| async move {
            let model = model.to_string();
            if model == "judge" {
                return Err(LlmClientError::Timeout {
                    source: Box::new(std::io::Error::other("judge unreachable")),
                });
            }
            Ok(Response {
                llm_response: LlmResponse::Agg(text_response(None, format!("answer from {model}"))),
                metadata: request.metadata,
                upstream_headers: http::HeaderMap::new(),
            })
        }
    }

    /// The judge stalls before answering; every other target answers normally.
    fn slow_judge(delay: std::time::Duration) -> impl Serve {
        move |model: ModelId, request: Request| {
            let model = model.to_string();
            let slow = model == "judge";
            async move {
                if slow {
                    tokio::time::sleep(delay).await;
                }
                Ok(Response {
                    llm_response: LlmResponse::Agg(text_response(
                        None,
                        format!("answer from {model}"),
                    )),
                    metadata: request.metadata,
                    upstream_headers: http::HeaderMap::new(),
                })
            }
        }
    }

    /// The judge accepts the call but its stream never carries a chunk.
    fn stalled_judge_stream() -> impl Serve {
        use futures::StreamExt;
        |model: ModelId, request: Request| async move {
            let model = model.to_string();
            let llm_response = if model == "judge" {
                LlmResponse::Stream(futures::stream::pending().boxed())
            } else {
                LlmResponse::Agg(text_response(None, format!("answer from {model}")))
            };
            Ok(Response {
                llm_response,
                metadata: request.metadata,
                upstream_headers: http::HeaderMap::new(),
            })
        }
    }

    fn deadline_router(fail_open: bool) -> Result<Arc<LlmTaskClassifier>> {
        Ok(Arc::new(LlmTaskClassifier::new(
            LlmClassifierConfig::Capability {
                config: TaskClassifierConfig {
                    judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                        judge_deadline_ms: Some(10),
                        ..llm_config(TEST_THRESHOLD)
                    }),
                    fail_open,
                    ..TaskClassifierConfig::default()
                },
            },
        )?))
    }

    fn router() -> Result<Arc<LlmTaskClassifier>> {
        Ok(Arc::new(LlmTaskClassifier::new(
            LlmClassifierConfig::Capability {
                config: test_config(TEST_THRESHOLD),
            },
        )?))
    }

    fn classify_request() -> Request {
        Request {
            llm_request: text_request(Some("auto".to_string()), "classify this task"),
            raw_request: None,
            metadata: None,
        }
    }

    fn classify_session_request() -> Request {
        Request {
            metadata: Some(Metadata {
                session_id: Some("session-1".to_string()),
                ..Metadata::default()
            }),
            ..classify_request()
        }
    }

    fn classify_follow_up_request() -> Request {
        let mut request = classify_request();
        request
            .llm_request
            .messages
            .push(Message::text(Role::Assistant, "I will add the test."));
        request.llm_request.messages.push(Message::text(
            Role::User,
            "Now run the test suite and report the result.",
        ));
        request
    }

    #[tokio::test]
    async fn an_unreachable_judge_routes_capable_instead_of_failing_the_request() -> Result<()> {
        let router = router()?;

        let (selected_model, response) = test_drive_with_models(
            router,
            classify_request(),
            runtime_models(),
            unreachable_judge(),
        )
        .await?;

        assert_eq!(selected_model, "capable");
        assert_eq!(
            response.llm_response.as_agg().map(completion_text),
            Some("answer from capable".to_string())
        );
        Ok(())
    }

    #[tokio::test]
    async fn strict_judge_failure_leaves_the_session_unassigned() -> Result<()> {
        use crate::Step;
        use futures::StreamExt;

        let router = Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Capability {
            config: TaskClassifierConfig {
                classify_trigger: ClassifyTrigger::NewSession,
                fail_open: false,
                ..test_config(TEST_THRESHOLD)
            },
        })?);
        let request = classify_session_request();
        let mut steps = router.clone().run_stream(
            request.clone(),
            Arc::new(runtime_models().into()),
            State::default(),
        );
        let Some(Ok(Step::CallModel(call))) = steps.next().await else {
            panic!("expected judge call");
        };
        let error = LibsyError::client_call("judge", LlmClientError::General("unavailable".into()));
        assert!(call.respond(std::future::ready(Err(error))).await.is_err());
        let terminal = steps.next().await;

        let recorder = Arc::new(Recorder::default());
        let (target, _) =
            test_drive_with_models(router, request, runtime_models(), recorder.serve()).await?;
        assert_eq!(target, "efficient");
        assert_eq!(recorder.calls(), ["judge", "efficient"]);
        assert!(matches!(terminal, Some(Err(_))));
        Ok(())
    }

    #[tokio::test]
    async fn a_judge_past_its_deadline_routes_capable() -> Result<()> {
        let (selected_model, response) = test_drive_with_models(
            deadline_router(true)?,
            classify_request(),
            runtime_models(),
            slow_judge(std::time::Duration::from_millis(500)),
        )
        .await?;

        assert_eq!(selected_model, "capable");
        assert_eq!(
            response.llm_response.as_agg().map(completion_text),
            Some("answer from capable".to_string())
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_stalled_judge_stream_is_cut_by_the_deadline() -> Result<()> {
        // The judge returned headers promptly, so only a bound on the whole
        // consultation — the drain included — can end this turn.
        let (selected_model, _) = test_drive_with_models(
            deadline_router(true)?,
            classify_request(),
            runtime_models(),
            stalled_judge_stream(),
        )
        .await?;

        assert_eq!(selected_model, "capable");
        Ok(())
    }

    #[tokio::test]
    async fn a_judge_past_its_deadline_stops_when_not_failing_open() -> Result<()> {
        let outcome = test_drive_with_models(
            deadline_router(false)?,
            classify_request(),
            runtime_models(),
            slow_judge(std::time::Duration::from_millis(500)),
        )
        .await;
        let error = outcome
            .err()
            .expect("a deadline expiry with fail_open = false must stop the request");

        assert!(
            matches!(
                error,
                LibsyError::ClientCall {
                    source: LlmClientError::Timeout { .. },
                    ..
                }
            ),
            "expected a client timeout, got {error:?}"
        );
        Ok(())
    }

    #[test]
    fn a_zero_judge_deadline_is_rejected_in_every_mode() {
        let capability = LlmClassifierConfig::Capability {
            config: TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    judge_deadline_ms: Some(0),
                    ..llm_config(TEST_THRESHOLD)
                }),
                ..TaskClassifierConfig::default()
            },
        };
        assert!(
            LlmTaskClassifier::new(capability).is_err(),
            "capability mode must reject judge_deadline_ms = 0"
        );

        let mut custom = CustomClassifierConfig::new(
            "Route by topic.",
            serde_json::json!({"type": "object"}),
            CustomClassifierPolicy::target_selector("/target"),
        );
        custom.judge_deadline_ms = Some(0);
        assert!(
            LlmTaskClassifier::new(LlmClassifierConfig::Custom {
                default_target: Category::Capable,
                config: custom,
            })
            .is_err(),
            "custom mode must reject judge_deadline_ms = 0"
        );

        let escalation = LlmClassifierConfig::Escalation {
            contract: ClassifierContractConfig::default(),
            config: EscalationJudgeConfig::default(),
            max_output_tokens: DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
            judge_deadline_ms: Some(0),
        };
        assert!(
            LlmTaskClassifier::new(escalation).is_err(),
            "escalation mode must reject judge_deadline_ms = 0"
        );
    }

    #[test]
    fn classifier_config_parses_a_judge_deadline() {
        let config: TaskClassifierConfig = serde_json::from_value(serde_json::json!({
            "base_threshold": 0.5,
            "judge_deadline_ms": 250,
        }))
        .expect("a configured judge deadline should parse");
        let CapabilityJudgeConfig::Llm(judge) = config.judge else {
            panic!("expected the LLM judge variant");
        };
        assert_eq!(judge.judge_deadline_ms, Some(250));

        let config: TaskClassifierConfig = serde_json::from_value(serde_json::json!({
            "base_threshold": 0.5,
        }))
        .expect("an unset judge deadline should parse");
        let CapabilityJudgeConfig::Llm(judge) = config.judge else {
            panic!("expected the LLM judge variant");
        };
        assert_eq!(judge.judge_deadline_ms, None);
    }

    #[tokio::test]
    async fn classifier_judges_each_request_without_affinity() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = router()?;
        let request = classify_request();
        let models = runtime_models();

        test_drive_with_models(
            router.clone(),
            request.clone(),
            models.clone(),
            recorder.serve(),
        )
        .await?;
        test_drive_with_models(router, request, models, recorder.serve()).await?;

        assert_eq!(
            recorder.calls(),
            vec!["judge", "efficient", "judge", "efficient"]
        );
        assert_eq!(
            recorder.call_roles(),
            vec![
                ("judge".to_string(), false),
                ("efficient".to_string(), true),
                ("judge".to_string(), false),
                ("efficient".to_string(), true),
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn classifier_config_sets_the_judge_completion_cap() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Capability {
            config: TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    max_output_tokens: 512,
                    ..llm_config(TEST_THRESHOLD)
                }),
                ..test_config(TEST_THRESHOLD)
            },
        })?);

        test_drive_with_models(
            router,
            classify_request(),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        assert_eq!(recorder.judge_max_output_tokens(), vec![Some(512)]);
        Ok(())
    }

    #[tokio::test]
    async fn classifier_config_overrides_the_packaged_prompt() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Capability {
            config: TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    contract: ClassifierContractConfig::default()
                        .with_prompt("Custom capability rubric."),
                    ..llm_config(TEST_THRESHOLD)
                }),
                ..test_config(TEST_THRESHOLD)
            },
        })?);

        test_drive_with_models(
            router,
            classify_request(),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        let prompts = recorder.judge_system_prompts();
        assert_eq!(prompts.len(), 1);
        assert_eq!(prompts[0], "Custom capability rubric.");
        Ok(())
    }

    #[tokio::test]
    async fn classifier_config_enables_new_session_trigger() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Capability {
            config: TaskClassifierConfig {
                classify_trigger: ClassifyTrigger::NewSession,
                ..test_config(TEST_THRESHOLD)
            },
        })?);

        let request = classify_session_request();
        let models = runtime_models();
        test_drive_with_models(
            router.clone(),
            request.clone(),
            models.clone(),
            recorder.serve(),
        )
        .await?;
        test_drive_with_models(router, request, models, recorder.serve()).await?;

        assert_eq!(recorder.calls(), vec!["judge", "efficient", "efficient"]);
        Ok(())
    }

    #[tokio::test]
    async fn classifier_config_reuses_message_hash_affinity_for_a_follow_up() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Capability {
            config: TaskClassifierConfig {
                classify_trigger: ClassifyTrigger::NewSession,
                message_hash_fallback: true,
                recent_turn_window: None,
                ..test_config(TEST_THRESHOLD)
            },
        })?);

        let models = runtime_models();
        test_drive_with_models(
            router.clone(),
            classify_request(),
            models.clone(),
            recorder.serve(),
        )
        .await?;
        test_drive_with_models(
            router,
            classify_follow_up_request(),
            models,
            recorder.serve(),
        )
        .await?;

        assert_eq!(recorder.calls(), vec!["judge", "efficient", "efficient"]);
        Ok(())
    }

    #[tokio::test]
    async fn one_classifier_uses_each_requests_runtime_models() -> Result<()> {
        let router = Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Capability {
            config: TaskClassifierConfig {
                classify_trigger: ClassifyTrigger::NewSession,
                ..test_config(TEST_THRESHOLD)
            },
        })?);
        let calls = Arc::new(Mutex::new(Vec::new()));
        let serve = |calls: Arc<Mutex<Vec<String>>>| {
            move |model: ModelId, _request: Request| {
                let calls = Arc::clone(&calls);
                async move {
                    calls.lock().push(model.to_string());
                    let text = if model.as_str().starts_with("judge-") {
                        r#"{"crux":"bounded task","primary_rule":"SUP-1","capability_boundary":"supported","p_solve":0.9}"#.to_string()
                    } else {
                        model.to_string()
                    };
                    Ok(Response {
                        llm_response: LlmResponse::Agg(text_response(None, text)),
                        metadata: None,
                        upstream_headers: Default::default(),
                    })
                }
            }
        };
        let models = |suffix: &str| -> HashMap<Category, Vec<ModelId>> {
            [
                (
                    Category::Judge,
                    vec![ModelId::from(format!("judge-{suffix}"))],
                ),
                (
                    Category::Efficient,
                    vec![ModelId::from(format!("efficient-{suffix}"))],
                ),
                (
                    Category::Capable,
                    vec![ModelId::from(format!("capable-{suffix}"))],
                ),
                (
                    Category::Any,
                    vec![
                        ModelId::from(format!("efficient-{suffix}")),
                        ModelId::from(format!("capable-{suffix}")),
                    ],
                ),
            ]
            .into()
        };
        let request = classify_session_request();

        let (first, _) = test_drive_with_models(
            router.clone(),
            request.clone(),
            models("a"),
            serve(Arc::clone(&calls)),
        )
        .await?;
        let (second, _) =
            test_drive_with_models(router, request, models("b"), serve(Arc::clone(&calls))).await?;

        assert_eq!(first, "efficient-a");
        assert_eq!(second, "efficient-b");
        assert_eq!(
            &*calls.lock(),
            &["judge-a", "efficient-a", "judge-b", "efficient-b"]
        );
        Ok(())
    }

    #[tokio::test]
    async fn decision_judge_routes_on_capable_probability() -> Result<()> {
        use crate::{Call, RuntimeModels, drive};
        use serde_json::json;
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use switchyard_protocol::{
            BooleanEstimate, DecisionAnswer, DecisionResponse, DecisionValue, Probability,
            ProviderConfidence,
        };

        let settings = DecisionJudgeConfig {
            cutoff: Some(0.4),
            ..DecisionJudgeConfig::default()
        };
        let mut request = classify_session_request();
        request.llm_request.messages.push(Message::new(
            Role::Assistant,
            vec![
                ContentBlock::Reasoning {
                    text: "private reasoning".into(),
                    signature: None,
                    details: vec![],
                },
                ContentBlock::Text {
                    text: "visible progress".into(),
                },
            ],
        ));
        request
            .llm_request
            .messages
            .push(Message::text(Role::User, "latest follow-up"));
        let original_messages = request.llm_request.messages.clone();
        let expected_task = json!([
            original_messages[0].clone(),
            Message::text(Role::Assistant, "visible progress"),
            Message::text(Role::User, "latest follow-up"),
        ]);

        for (name, score, fail_open, expected) in [
            ("above", 0.45, true, Some("capable")),
            ("equal", 0.4, true, Some("efficient")),
            ("below", 0.39, false, Some("efficient")),
            ("missing answer", 0.0, true, Some("capable")),
            ("no distribution", 0.0, true, Some("capable")),
            ("wrong type", 0.0, true, Some("capable")),
            ("out of range", 1.1, true, Some("capable")),
            ("nonfinite", f64::NAN, true, Some("capable")),
            ("missing probability", 0.0, true, Some("capable")),
            ("missing answer", 0.0, false, None),
            ("no distribution", 0.0, false, None),
            ("wrong type", 0.0, false, None),
            ("out of range", 1.1, false, None),
            ("negative", -0.1, false, None),
            ("nonfinite", f64::NAN, false, None),
            ("infinite", f64::INFINITY, false, None),
            ("missing probability", 0.0, false, None),
            ("provider error", 0.0, true, Some("capable")),
            ("provider error", 0.0, false, None),
            ("dropped reply", 0.0, true, Some("capable")),
            ("custom choices", 0.45, false, Some("capable")),
        ] {
            let mut config = settings.clone();
            if name == "below" {
                config.instructions = Some("Choose capable when the task needs it.".into());
            }
            if name == "custom choices" {
                config.choices[0].id = "complex".into();
                config.choices[1].id = "simple".into();
                config.apply_cutoff_to = "complex".into();
            }
            let override_instructions = config.instructions.clone();
            let choice_ids = [config.choices[0].id.clone(), config.choices[1].id.clone()];
            let router: Arc<dyn Algorithm> =
                Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Capability {
                    config: TaskClassifierConfig {
                        judge: CapabilityJudgeConfig::Decision(config),
                        fail_open,
                        recent_turn_window: None,
                        classify_trigger: ClassifyTrigger::NewSession,
                        ..TaskClassifierConfig::default()
                    },
                })?);
            let calls = AtomicUsize::new(0);
            let serve = |call| {
                let calls = &calls;
                let expected_task = &expected_task;
                let override_instructions = &override_instructions;
                let [capable_id, efficient_id] = choice_ids.clone();
                async move {
                    let Call::Decision(call) = call else {
                        panic!("judge must use the decision step")
                    };
                    calls.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(call.model, "judge");
                    assert_eq!(call.request.model, Some("judge".into()));
                    assert_eq!(
                        serde_json::to_value(&call.request.input).unwrap(),
                        *expected_task
                    );
                    assert_eq!(call.request.questions.len(), 1);
                    let question = &call.request.questions["route"];
                    let switchyard_protocol::DecisionKind::Choice { options } = &question.kind
                    else {
                        panic!("expected a choice")
                    };
                    assert_eq!(
                        options
                            .iter()
                            .map(|option| option.id.as_str())
                            .collect::<Vec<_>>(),
                        [capable_id.as_str(), efficient_id.as_str()]
                    );
                    if let Some(instructions) = override_instructions {
                        assert_eq!(&question.instructions, instructions);
                    } else {
                        assert!(
                            question
                                .instructions
                                .as_str()
                                .is_some_and(|text| !text.is_empty())
                        );
                    }
                    if name == "provider error" {
                        return call
                            .respond(std::future::ready(Err(LibsyError::client_call(
                                "judge",
                                LlmClientError::General("private provider body".into()),
                            ))))
                            .await;
                    }
                    if name == "dropped reply" {
                        drop(call);
                        return Ok(());
                    }
                    let value = if name == "wrong type" {
                        DecisionValue::Boolean(BooleanEstimate::Value(true))
                    } else {
                        DecisionValue::Choice {
                            selected: efficient_id.clone(),
                            probabilities: (name != "no distribution").then(|| {
                                BTreeMap::from([
                                    (
                                        if name == "missing probability" {
                                            "other".into()
                                        } else {
                                            capable_id.clone()
                                        },
                                        Probability(score),
                                    ),
                                    (efficient_id.clone(), Probability(1.0 - score)),
                                ])
                            }),
                        }
                    };
                    let answers = if name == "missing answer" {
                        BTreeMap::new()
                    } else {
                        BTreeMap::from([(
                            "route".into(),
                            DecisionAnswer {
                                value,
                                provider_confidence: Some(ProviderConfidence(0.99)),
                            },
                        )])
                    };
                    call.respond(std::future::ready(Ok(DecisionResponse {
                        id: None,
                        model: Some("provider-judge".into()),
                        answers,
                        usage: Default::default(),
                    })))
                    .await
                }
            };
            let models = Arc::new(RuntimeModels::new(runtime_models()));
            let result = drive(router.clone(), request.clone(), models.clone(), &serve).await;
            assert_eq!(calls.load(Ordering::SeqCst), 1, "{name}");
            let Some(expected) = expected else {
                if name == "provider error" {
                    assert!(
                        matches!(result, Err(LibsyError::ClientCall { .. })),
                        "{name}"
                    );
                } else {
                    assert!(
                        matches!(result, Err(LibsyError::InvalidDecision { target, .. }) if target == "judge"),
                        "expected invalid decision error: {name}"
                    );
                }
                continue;
            };
            let outcome = result?;
            assert_eq!(outcome.selected_model_id()?, expected, "{name}");
            assert!(outcome.response.is_none());
            assert_eq!(outcome.request.llm_request.messages, original_messages);
            let metadata = outcome.metadata.expect("routing metadata");
            assert_eq!(metadata.judgments.len(), 1);
            let evidence = metadata.evidence.expect("routing evidence");
            if matches!(name, "above" | "equal" | "below" | "custom choices") {
                assert_eq!(metadata.judgments[0].target.as_deref(), Some(expected));
                assert_eq!(evidence["source"], "decision_classifier");
                assert_eq!(evidence["verdict"], expected);
                assert_eq!(evidence["capable_threshold"], 0.4);
                assert_eq!(evidence["capable_score"], score);
            } else {
                let reason = match name {
                    "provider error" => "client_error",
                    "dropped reply" => "call_error",
                    _ => "invalid_verdict",
                };
                assert_eq!(
                    evidence,
                    json!({"source": "fail_open", "reason_code": reason})
                );
            }
            let retained = drive(router, request.clone(), models, &serve).await?;
            assert_eq!(retained.selected_model_id()?, expected);
            assert!(
                retained
                    .metadata
                    .expect("retained metadata")
                    .judgments
                    .is_empty()
            );
            assert_eq!(
                calls.load(Ordering::SeqCst),
                1,
                "affinity should skip the judge: {name}"
            );
        }
        for cutoff in [-0.1, 1.1, f64::NAN] {
            let mut config = settings.clone();
            config.cutoff = Some(cutoff);
            assert!(
                LlmTaskClassifier::new(LlmClassifierConfig::Capability {
                    config: TaskClassifierConfig {
                        judge: CapabilityJudgeConfig::Decision(config),
                        ..TaskClassifierConfig::default()
                    },
                })
                .is_err()
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn direct_judge_falls_back_to_the_default_target() -> Result<()> {
        use crate::{Call, RuntimeModels, drive};
        use std::collections::BTreeMap;
        use switchyard_protocol::{DecisionAnswer, DecisionResponse, DecisionValue};

        for (reply, fail_open, expected) in [
            (Some("unknown"), true, Some("efficient")),
            (Some("unknown"), false, None),
            (None, true, Some("efficient")),
            (None, false, None),
        ] {
            let router: Arc<dyn Algorithm> =
                Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Direct {
                    default_target: Category::Efficient,
                    config: DirectClassifierConfig {
                        options: vec![Category::Efficient, Category::Capable],
                        fail_open,
                        classify_trigger: ClassifyTrigger::EveryRequest,
                        message_hash_fallback: false,
                        recent_turn_window: None,
                        judge_char_budget: DEFAULT_JUDGE_CHAR_BUDGET,
                    },
                })?);
            let serve = |call| async move {
                let Call::Decision(call) = call else {
                    panic!("judge must use the decision step")
                };
                let response = match reply {
                    Some(selected) => Ok(DecisionResponse {
                        id: None,
                        model: None,
                        answers: BTreeMap::from([(
                            "route".into(),
                            DecisionAnswer {
                                value: DecisionValue::Choice {
                                    selected: selected.into(),
                                    probabilities: None,
                                },
                                provider_confidence: None,
                            },
                        )]),
                        usage: Default::default(),
                    }),
                    None => Err(LibsyError::client_call(
                        "judge",
                        LlmClientError::General("unavailable".into()),
                    )),
                };
                call.respond(std::future::ready(response)).await
            };
            let models = Arc::new(RuntimeModels::new(runtime_models()));
            let result = drive(router, classify_request(), models, &serve).await;
            match expected {
                Some(expected) => assert_eq!(result?.selected_model_id()?, expected),
                None => assert!(result.is_err()),
            }
        }
        Ok(())
    }

    #[test]
    fn the_threshold_boundary_is_inclusive() -> Result<()> {
        let policy = policy();
        let at_threshold = verdict(0.5, "supported", "SUP-1");
        let below_threshold = verdict(0.49, "supported", "SUP-1");
        assert_eq!(selected(&policy, Some(&at_threshold))?, "efficient");
        assert_eq!(selected(&policy, Some(&below_threshold))?, "capable");
        Ok(())
    }

    #[test]
    fn the_threshold_moves_the_routing_boundary() -> Result<()> {
        let borderline = verdict(0.5, "supported", "SUP-1");
        let strict = TaskClassifierPolicy::new(&llm_config(0.9));
        let lenient = TaskClassifierPolicy::new(&llm_config(0.1));
        assert_eq!(selected(&strict, Some(&borderline))?, "capable");
        assert_eq!(selected(&lenient, Some(&borderline))?, "efficient");
        Ok(())
    }

    #[test]
    fn classifier_config_rejects_unknown_fields() {
        let error = serde_json::from_value::<TaskClassifierConfig>(serde_json::json!({
            "base_threshold": 0.5,
            "classifier_magic": true,
        }))
        .expect_err("unknown classifier fields must be rejected");

        assert!(
            error
                .to_string()
                .contains("unknown field `classifier_magic`"),
            "{error}"
        );
    }

    #[test]
    fn invalid_classifier_config_is_rejected() -> Result<()> {
        for bad in [1.5, -0.1, f64::NAN, f64::INFINITY] {
            assert!(
                LlmTaskClassifier::new(LlmClassifierConfig::Capability {
                    config: test_config(bad),
                })
                .is_err(),
                "base threshold {bad} should be rejected"
            );
        }
        for config in [
            TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.5,
                    threshold_step: -0.1,
                    ..LlmCapabilityConfig::default()
                }),
                ..TaskClassifierConfig::default()
            },
            TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.8,
                    threshold_step: 0.11,
                    ..LlmCapabilityConfig::default()
                }),
                ..TaskClassifierConfig::default()
            },
            TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.5,
                    ..LlmCapabilityConfig::default()
                }),
                message_hash_fallback: true,
                ..TaskClassifierConfig::default()
            },
            TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.5,
                    max_output_tokens: 0,
                    ..LlmCapabilityConfig::default()
                }),
                ..TaskClassifierConfig::default()
            },
        ] {
            assert!(LlmTaskClassifier::new(LlmClassifierConfig::Capability { config }).is_err());
        }
        for base_threshold in [0.0, 1.0] {
            LlmTaskClassifier::new(LlmClassifierConfig::Capability {
                config: test_config(base_threshold),
            })?;
        }
        Ok(())
    }

    #[test]
    fn message_hash_fallback_accepts_retaining_triggers() -> Result<()> {
        // Only `every_request` is rejected: it retains no target, so a fallback
        // identity has nothing to key on. Both retaining triggers may key the
        // retained target on a message hash when the caller sends no session id.
        for trigger in [ClassifyTrigger::NewSession, ClassifyTrigger::UserTurn] {
            let config = TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.5,
                    ..LlmCapabilityConfig::default()
                }),
                classify_trigger: trigger,
                message_hash_fallback: true,
                ..TaskClassifierConfig::default()
            };
            LlmTaskClassifier::new(LlmClassifierConfig::Capability { config }).map_err(
                |error| LibsyError::AlgorithmError {
                    message: format!("{trigger:?} with message_hash_fallback rejected: {error}"),
                },
            )?;
        }
        let every_request = TaskClassifierConfig {
            judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                base_threshold: 0.5,
                ..LlmCapabilityConfig::default()
            }),
            classify_trigger: ClassifyTrigger::EveryRequest,
            message_hash_fallback: true,
            ..TaskClassifierConfig::default()
        };
        assert!(
            LlmTaskClassifier::new(LlmClassifierConfig::Capability {
                config: every_request
            })
            .is_err(),
            "every_request with message_hash_fallback should stay rejected"
        );
        Ok(())
    }

    #[test]
    fn an_unusable_verdict_is_ambiguous() -> Result<()> {
        let policy = policy();
        let inconsistent_rule = TaskClassifierVerdict {
            capability_boundary: "uncertain".to_string(),
            ..verdict(1.0, "supported", "SUP-1")
        };
        let empty_crux = TaskClassifierVerdict {
            crux: "  ".to_string(),
            ..verdict(1.0, "supported", "SUP-1")
        };
        let unusable = [
            Some(verdict(1.1, "supported", "SUP-1")),
            Some(inconsistent_rule),
            Some(empty_crux),
            None,
        ];
        for verdict in unusable {
            let classification = policy.to_classification(verdict.as_ref(), &policy_driver())?;
            assert!(matches!(classification, Classification::Ambiguous(_)));
            assert!(classification.argmax(false)?.is_none());
            assert!(classification.argmax(true)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn capability_boundaries_apply_monotonic_threshold_steps() -> Result<()> {
        let policy = TaskClassifierPolicy::new(&LlmCapabilityConfig {
            threshold_step: 0.1,
            ..llm_config(0.4)
        });

        assert_eq!(
            selected(&policy, Some(&verdict(0.4, "supported", "SUP-2")))?,
            "efficient"
        );
        assert_eq!(
            selected(&policy, Some(&verdict(0.49, "uncertain", "UNC-1")))?,
            "capable"
        );
        assert_eq!(
            selected(&policy, Some(&verdict(0.5, "uncertain", "UNC-1")))?,
            "efficient"
        );
        assert_eq!(
            selected(&policy, Some(&verdict(0.5, "unmatched", "none")))?,
            "efficient"
        );
        assert_eq!(
            selected(&policy, Some(&verdict(0.59, "unsupported", "LIM-1")))?,
            "capable"
        );
        assert_eq!(
            selected(&policy, Some(&verdict(0.6, "unsupported", "LIM-1")))?,
            "efficient"
        );
        Ok(())
    }

    #[test]
    fn unmatched_steps_raise_only_the_unmatched_threshold() -> Result<()> {
        let policy = TaskClassifierPolicy::new(&LlmCapabilityConfig {
            threshold_step: 0.1,
            unmatched_steps: 2,
            ..llm_config(0.75)
        });

        // 0.85 clears one step but not two: unmatched now routes to the capable target.
        assert_eq!(
            selected(&policy, Some(&verdict(0.85, "unmatched", "none")))?,
            "capable"
        );
        assert_eq!(
            selected(&policy, Some(&verdict(0.95, "unmatched", "none")))?,
            "efficient"
        );
        // Other boundaries keep their steps.
        assert_eq!(
            selected(&policy, Some(&verdict(0.85, "uncertain", "UNC-1")))?,
            "efficient"
        );
        assert_eq!(
            selected(&policy, Some(&verdict(0.75, "supported", "SUP-2")))?,
            "efficient"
        );
        Ok(())
    }

    #[test]
    fn unmatched_steps_default_to_one_and_reject_values_above_two() {
        let parsed: TaskClassifierConfig =
            serde_json::from_value(serde_json::json!({ "base_threshold": 0.5 }))
                .expect("config without unmatched_steps parses");
        let CapabilityJudgeConfig::Llm(judge) = &parsed.judge else {
            panic!("a flat capability config builds an LLM judge");
        };
        assert_eq!(judge.unmatched_steps, 1);

        let invalid = TaskClassifierConfig {
            judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                unmatched_steps: 3,
                ..llm_config(0.5)
            }),
            ..TaskClassifierConfig::default()
        };
        assert!(invalid.validate().is_err());
    }

    /// The text of each message a judge with `recent_turn_window` would be sent.
    /// The no-window case is covered by `capability_judge_builds_a_structured_request`.
    fn capability_judge(recent_turn_window: Option<usize>) -> Result<CapabilityJudge> {
        Ok(StructuredJudge::new(
            TaskInput {
                recent_turn_window,
                judge_max_images: None,
                omit_inline_instructions: false,
                judge_char_budget: DEFAULT_JUDGE_CHAR_BUDGET,
            },
            LlmTaskClassifier::load_capability_contract(&ClassifierContractConfig::default())?,
            SerdeDecoder::new(),
            JudgeRuntimeConfig::new(DEFAULT_JUDGE_MAX_OUTPUT_TOKENS)?,
        ))
    }

    fn judged_contents(recent_turn_window: usize) -> Result<Vec<String>> {
        let judge = capability_judge(Some(recent_turn_window))?;
        let request = Request {
            llm_request: LlmRequest {
                messages: vec![
                    Message::text(Role::System, "client instructions"),
                    Message::text(
                        Role::User,
                        "<environment_context>setup</environment_context>",
                    ),
                    Message::text(Role::User, "initial task"),
                    Message::text(Role::Assistant, "old response"),
                    Message::text(Role::User, "old follow-up"),
                    Message::text(Role::Assistant, "recent 1"),
                    Message::text(Role::User, "recent 2"),
                ],
                ..LlmRequest::default()
            },
            raw_request: None,
            metadata: None,
        };
        Ok(judge
            .build_request(&State::default(), &request)
            .llm_request
            .messages
            .iter()
            .filter_map(|message| message.text_content("\n"))
            .collect())
    }

    #[test]
    fn a_window_widens_the_judge_to_the_surrounding_conversation() -> Result<()> {
        // Client instructions and the opening task, plus the last two turns.
        let contents = judged_contents(2)?;
        assert!(contents.contains(&"client instructions".to_string()));
        assert!(contents.contains(&"initial task".to_string()));
        assert!(contents.contains(&"recent 1".to_string()));
        assert!(contents.contains(&"recent 2".to_string()));
        assert!(!contents.contains(&"old response".to_string()));
        Ok(())
    }

    #[test]
    fn a_zero_window_keeps_only_the_instructions_and_the_task() -> Result<()> {
        let contents = judged_contents(0)?;
        assert!(contents.contains(&"client instructions".to_string()));
        assert!(contents.contains(&"initial task".to_string()));
        assert!(!contents.contains(&"recent 2".to_string()));
        Ok(())
    }

    fn tool_call(id: &str) -> Message {
        Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolCall(ToolCall {
                id: id.to_string(),
                name: "search".to_string(),
                arguments: Value::Null,
            })],
        )
    }

    fn tool_result(id: &str) -> Message {
        Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: id.to_string(),
                content: vec![ContentBlock::Text {
                    text: "tool output".to_string(),
                }],
                is_error: None,
            })],
        )
    }

    #[test]
    fn default_task_input_keeps_user_content_around_tool_results() {
        let context = Message::text(
            Role::User,
            "<environment_context><current_date>2026-10-31</current_date></environment_context>",
        );
        let mut result = tool_result("call-1");
        result.role = Role::User;
        let mut mixed = result.clone();
        mixed.content.push(ContentBlock::Text {
            text: "latest follow-up".to_string(),
        });
        let input = TaskInput {
            recent_turn_window: None,
            judge_max_images: None,
            omit_inline_instructions: false,
            judge_char_budget: DEFAULT_JUDGE_CHAR_BUDGET,
        };
        let mut request = Request {
            llm_request: LlmRequest {
                messages: vec![
                    context.clone(),
                    result.clone(),
                    Message::text(Role::User, "initial task"),
                    tool_call("call-1"),
                    mixed,
                    result.clone(),
                    context,
                ],
                ..LlmRequest::default()
            },
            ..Request::default()
        };
        assert_eq!(
            input.build_messages(&State::default(), &request),
            vec![
                Message::text(Role::User, "initial task"),
                Message::text(Role::User, "latest follow-up"),
            ]
        );
        request.llm_request.messages = vec![result];
        assert!(input.build_messages(&State::default(), &request).is_empty());
    }

    /// A count-based window can begin on a tool result, which leaves the call that
    /// introduced its id outside the window and the classifier history invalid.
    #[test]
    fn trimming_keeps_the_call_that_introduced_a_kept_tool_result() {
        let messages = vec![
            Message::text(Role::System, "client instructions"),
            Message::text(Role::User, "initial task"),
            Message::text(Role::Assistant, "old response"),
            tool_call("call-1"),
            tool_result("call-1"),
            Message::text(Role::Assistant, "recent 1"),
            Message::text(Role::User, "recent 2"),
            Message::text(Role::Assistant, "recent 3"),
            Message::text(Role::User, "recent 4"),
        ];

        // The five-message tail begins exactly on the tool result.
        let kept: Vec<_> = trim_messages(&messages, 5, DEFAULT_JUDGE_CHAR_BUDGET, true, None)
            .0
            .into_iter()
            .map(|(_, message)| message)
            .collect();

        assert_eq!(
            kept,
            vec![
                Message::text(Role::System, "client instructions"),
                Message::text(Role::User, "initial task"),
                tool_call("call-1"),
                tool_result("call-1"),
                Message::text(Role::Assistant, "recent 1"),
                Message::text(Role::User, "recent 2"),
                Message::text(Role::Assistant, "recent 3"),
                Message::text(Role::User, "recent 4"),
            ]
        );
    }

    /// Ids repeat across a conversation, so a later call must not stand in for the one that
    /// answers an earlier result.
    #[test]
    fn trimming_pairs_a_repeated_id_with_the_call_that_precedes_it() {
        let messages = vec![
            Message::text(Role::System, "client instructions"),
            Message::text(Role::User, "initial task"),
            tool_call("x"),
            tool_result("x"),
            Message::text(Role::Assistant, "later"),
            tool_call("x"),
            tool_result("x"),
        ];

        // The four-message tail begins on the first result, whose own call sits one earlier.
        let kept: Vec<_> = trim_messages(&messages, 4, DEFAULT_JUDGE_CHAR_BUDGET, true, None)
            .0
            .into_iter()
            .map(|(_, message)| message)
            .collect();

        assert_eq!(
            kept,
            vec![
                Message::text(Role::System, "client instructions"),
                Message::text(Role::User, "initial task"),
                tool_call("x"),
                tool_result("x"),
                Message::text(Role::Assistant, "later"),
                tool_call("x"),
                tool_result("x"),
            ]
        );
    }

    /// A result whose call precedes the opening task can never be paired, because trimming
    /// never reaches behind the task. The window must not widen hunting for it.
    #[test]
    fn trimming_keeps_the_counted_window_when_a_result_cannot_be_paired() {
        let messages = vec![
            Message::text(Role::System, "client instructions"),
            tool_call("orphan"),
            Message::text(Role::User, "initial task"),
            Message::text(Role::Assistant, "old response"),
            tool_result("orphan"),
            Message::text(Role::Assistant, "recent 1"),
            Message::text(Role::User, "recent 2"),
        ];

        let kept: Vec<_> = trim_messages(&messages, 3, DEFAULT_JUDGE_CHAR_BUDGET, true, None)
            .0
            .into_iter()
            .map(|(_, message)| message)
            .collect();

        assert_eq!(
            kept,
            vec![
                Message::text(Role::System, "client instructions"),
                Message::text(Role::User, "initial task"),
                tool_result("orphan"),
                Message::text(Role::Assistant, "recent 1"),
                Message::text(Role::User, "recent 2"),
            ]
        );
    }

    #[test]
    fn a_window_restates_the_routing_instruction_last() -> Result<()> {
        let contents = judged_contents(2)?;

        // Last, not merely present: the instruction only works in final position,
        // after the conversation content it is meant to outrank.
        assert_eq!(
            contents.last().map(String::as_str),
            Some(TRAILING_ROUTING_INSTRUCTION)
        );
        Ok(())
    }

    /// Reasoning is provider-private and some upstreams reject it replayed without the
    /// opaque state it was issued with, so it must not reach a windowed classifier
    /// request. Visible assistant text and complete tool pairs still do, and a turn
    /// whose only content was reasoning is dropped rather than left behind empty.
    #[test]
    fn a_window_drops_reasoning_but_keeps_visible_text_and_tool_pairs() {
        let messages = vec![
            Message::text(Role::System, "client instructions"),
            Message::text(Role::User, "initial task"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::Reasoning {
                        text: "private chain of thought".to_string(),
                        signature: None,
                        details: Vec::new(),
                    },
                    ContentBlock::Text {
                        text: "visible answer".to_string(),
                    },
                ],
            ),
            tool_call("call-1"),
            tool_result("call-1"),
            Message::new(
                Role::Assistant,
                vec![ContentBlock::Reasoning {
                    text: "reasoning-only turn".to_string(),
                    signature: None,
                    details: Vec::new(),
                }],
            ),
            Message::text(Role::User, "follow-up"),
        ];
        let request = Request {
            llm_request: LlmRequest {
                messages,
                ..LlmRequest::default()
            },
            raw_request: None,
            metadata: None,
        };

        let built = TaskInput {
            recent_turn_window: Some(10),
            judge_max_images: None,
            omit_inline_instructions: false,
            judge_char_budget: DEFAULT_JUDGE_CHAR_BUDGET,
        }
        .build_messages(&State::default(), &request);

        assert!(
            !built
                .iter()
                .flat_map(|message| &message.content)
                .any(|block| matches!(block, ContentBlock::Reasoning { .. })),
            "{built:?}"
        );
        assert!(
            built
                .iter()
                .any(|message| message.text_content("\n").as_deref() == Some("visible answer"))
        );
        assert!(built.contains(&tool_call("call-1")));
        assert!(built.contains(&tool_result("call-1")));
        // Six of the seven fixtures survive — the reasoning-only turn is gone entirely
        // rather than left behind empty — plus the trailing routing instruction.
        assert_eq!(built.len(), 7);
        assert!(built.iter().all(|message| !message.content.is_empty()));
    }

    #[test]
    fn a_window_drops_a_turn_left_empty_once_its_reasoning_is_removed() {
        // OpenAI Chat decoding places an empty text placeholder beside the reasoning of
        // an assistant message that carries `reasoning_content` alone. Removing the
        // reasoning has to take the placeholder with it: an Anthropic judge rejects a
        // message whose text is empty, and the whole client request then fails.
        let body = serde_json::json!({
            "model": "qa/windowed",
            "messages": [
                {"role": "user", "content": "Reply with the number four."},
                {"role": "assistant", "reasoning_content": "private chain of thought"},
                {"role": "user", "content": "This is still a simple number lookup."}
            ]
        });
        let request = Request {
            llm_request: switchyard_translation::decode_request(
                switchyard_translation::WireFormat::OpenAiChat,
                &body,
            )
            .expect("client request decodes"),
            ..Request::default()
        };

        let built = TaskInput {
            judge_max_images: None,
            omit_inline_instructions: false,
            recent_turn_window: Some(8),
            judge_char_budget: DEFAULT_JUDGE_CHAR_BUDGET,
        }
        .build_messages(&State::default(), &request);

        assert_eq!(
            built,
            vec![
                Message::text(Role::User, "Reply with the number four."),
                Message::text(Role::User, "This is still a simple number lookup."),
                Message::text(Role::User, TRAILING_ROUTING_INSTRUCTION),
            ]
        );
        let judge_request = LlmRequest {
            messages: built,
            ..LlmRequest::default()
        };
        let encoded = switchyard_translation::encode_request(
            &judge_request,
            switchyard_translation::WireFormat::AnthropicMessages,
        )
        .expect("judge request encodes");
        let has_empty_text = encoded["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .flat_map(|message| match &message["content"] {
                Value::Array(blocks) => blocks.iter().map(|block| &block["text"]).collect(),
                content => vec![content],
            })
            .any(|text| text.as_str().is_some_and(str::is_empty));
        assert!(!has_empty_text, "{encoded}");
    }

    fn payload_chars(messages: &[Message]) -> usize {
        messages
            .iter()
            .map(|message| message_chars(message, false))
            .sum()
    }

    fn messages_request(messages: Vec<Message>) -> Request {
        Request {
            llm_request: LlmRequest {
                messages,
                ..LlmRequest::default()
            },
            ..Request::default()
        }
    }

    fn budgeted_input(recent_turn_window: Option<usize>, judge_char_budget: usize) -> TaskInput {
        TaskInput {
            recent_turn_window,
            judge_max_images: None,
            omit_inline_instructions: false,
            judge_char_budget,
        }
    }

    #[test]
    fn a_window_caps_payload_to_the_default_char_budget() -> Result<()> {
        let judge = capability_judge(Some(6))?;
        let mut messages = vec![Message::text(Role::User, "initial task")];
        for i in 0..6 {
            messages.push(Message::text(
                Role::Assistant,
                format!("turn-{i} {}", "x".repeat(6_000)),
            ));
        }

        let built = judge.build_request(&State::default(), &messages_request(messages));
        let total_chars = payload_chars(&built.llm_request.messages);
        assert!(
            total_chars <= DEFAULT_JUDGE_CHAR_BUDGET,
            "windowed judge payload was {total_chars} chars, exceeding default {DEFAULT_JUDGE_CHAR_BUDGET} budget"
        );
        let texts: Vec<_> = built
            .llm_request
            .messages
            .iter()
            .filter_map(|message| message.text_content(""))
            .collect();
        assert_eq!(texts.first().map(String::as_str), Some("initial task"));
        assert_eq!(
            texts.last().map(String::as_str),
            Some(TRAILING_ROUTING_INSTRUCTION)
        );
        assert!(texts.iter().any(|text| text.starts_with("turn-5 ")));
        assert!(!texts.iter().any(|text| text.starts_with("turn-0 ")));
        Ok(())
    }

    #[test]
    fn a_window_drops_orphaned_tool_result_when_budget_cuts_pair() {
        let large_call = Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolCall(ToolCall {
                id: "call-big".to_string(),
                name: "write_file".to_string(),
                arguments: serde_json::json!({ "body": "a".repeat(300) }),
            })],
        );
        let request = messages_request(vec![
            Message::text(Role::User, "initial task"),
            large_call,
            tool_result("call-big"),
            Message::text(Role::Assistant, "newest reply"),
        ]);

        // Enough for anchor + trailing instruction + newest reply + tool_result,
        // but not enough to include `large_call` that introduced `call-big`.
        let built = budgeted_input(Some(6), 300).build_messages(&State::default(), &request);

        assert!(payload_chars(&built) <= 300);
        assert!(
            !built.contains(&tool_result("call-big")),
            "orphaned tool result must be dropped when its call does not fit: {built:?}"
        );
        assert!(built.contains(&Message::text(Role::Assistant, "newest reply")));
        assert_eq!(
            built.last(),
            Some(&Message::text(Role::User, TRAILING_ROUTING_INSTRUCTION))
        );
    }

    #[test]
    fn a_window_counts_reasoning_as_zero_and_ignores_omitted_inline_instructions() {
        let request = messages_request(vec![
            Message::text(Role::System, "s".repeat(2_000)),
            Message::text(Role::User, "initial task"),
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::Reasoning {
                        text: "r".repeat(5_000),
                        signature: None,
                        details: Vec::new(),
                    },
                    ContentBlock::Text {
                        text: "visible reply".to_string(),
                    },
                ],
            ),
        ]);

        let mut input = budgeted_input(Some(4), 300);
        input.omit_inline_instructions = true;
        let built = input.build_messages(&State::default(), &request);

        assert!(payload_chars(&built) <= 300);
        assert!(built.contains(&Message::text(Role::User, "initial task")));
        assert!(built.contains(&Message::text(Role::Assistant, "visible reply")));
    }

    #[test]
    fn oversized_tasks_and_anchors_clip_within_budget() {
        // Non-windowed path: short opening task stays intact while huge follow-up trims.
        let non_windowed_request = messages_request(vec![
            Message::text(Role::User, "short task"),
            Message::text(Role::Assistant, "ack"),
            Message::text(Role::User, "a".repeat(250) + &"z".repeat(250)),
        ]);
        let built =
            budgeted_input(None, 256).build_messages(&State::default(), &non_windowed_request);
        assert!(payload_chars(&built) <= 256);
        assert_eq!(built[0], Message::text(Role::User, "short task"));
        let clipped = built[1].text_content("").expect("follow-up text");
        assert!(clipped.starts_with('a') && clipped.ends_with('z'));
        assert!(clipped.contains(" ...[trimmed] "));

        // Windowed path with oversized anchors still reserves room for the trailing instruction.
        let oversized_anchors = messages_request(vec![
            Message::text(Role::System, "p".repeat(500)),
            Message::text(Role::User, "t".repeat(500)),
            Message::text(Role::Assistant, "later turn"),
        ]);
        let windowed_input = budgeted_input(Some(4), 256);
        let built = windowed_input.build_messages(&State::default(), &oversized_anchors);
        assert!(
            payload_chars(&built) <= 256,
            "got {} chars",
            payload_chars(&built)
        );
        assert_eq!(
            built.last(),
            Some(&Message::text(Role::User, TRAILING_ROUTING_INSTRUCTION))
        );

        // Multi-block message: fixed tool block is charged first; empty clipped text is removed.
        let mut mixed = vec![Message::new(
            Role::User,
            vec![
                ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "c1".to_string(),
                    content: vec![ContentBlock::Text {
                        text: "x".repeat(200),
                    }],
                    is_error: None,
                }),
                ContentBlock::Text {
                    text: "extra".to_string(),
                },
            ],
        )];
        clip_to_budget(&mut mixed, 150);
        assert_eq!(mixed.len(), 1);
        assert_eq!(mixed[0].content.len(), 1);
        assert!(matches!(mixed[0].content[0], ContentBlock::ToolResult(_)));

        // Windowed path with a single oversized newest turn keeps and middle-trims it
        // instead of dropping the entire tail.
        let oversized_latest = messages_request(vec![
            Message::text(Role::User, "initial task"),
            Message::text(Role::Assistant, "earlier reply"),
            Message::text(Role::User, "a".repeat(250) + &"z".repeat(250)),
        ]);
        let built = windowed_input.build_messages(&State::default(), &oversized_latest);
        assert!(payload_chars(&built) <= 256);
        assert_eq!(built[0], Message::text(Role::User, "initial task"));
        let clipped = built[1].text_content("").expect("trimmed latest turn");
        assert!(clipped.starts_with('a') && clipped.ends_with('z'));
        assert!(clipped.contains(" ...[trimmed] "));
        assert_eq!(
            built.last(),
            Some(&Message::text(Role::User, TRAILING_ROUTING_INSTRUCTION))
        );

        // Decision/direct callers use `messages()` without appending the trailing instruction,
        // so the full `judge_char_budget` goes to conversation messages.
        let decision_messages = windowed_input.messages(&oversized_latest);
        assert!(payload_chars(&decision_messages) <= 256);
        assert!(
            payload_chars(&decision_messages) > 256 - TRAILING_ROUTING_INSTRUCTION.chars().count()
        );
        assert_ne!(
            decision_messages.last(),
            Some(&Message::text(Role::User, TRAILING_ROUTING_INSTRUCTION))
        );
    }

    #[test]
    fn a_window_drops_an_oversized_opening_task_tool_result_and_keeps_the_task() {
        let request = messages_request(vec![
            Message::new(
                Role::User,
                vec![
                    ContentBlock::Text {
                        text: "initial task".to_string(),
                    },
                    ContentBlock::ToolResult(ToolResult {
                        tool_call_id: "call-big".to_string(),
                        content: vec![ContentBlock::Text {
                            text: "x".repeat(500),
                        }],
                        is_error: None,
                    }),
                ],
            ),
            Message::text(Role::Assistant, "later turn"),
        ]);

        let built = budgeted_input(Some(4), 256).build_messages(&State::default(), &request);

        assert!(
            payload_chars(&built) <= 256,
            "got {} chars: {built:?}",
            payload_chars(&built)
        );
        assert!(built.contains(&Message::text(Role::User, "initial task")));
        assert!(
            !built
                .iter()
                .flat_map(|message| &message.content)
                .any(|block| matches!(block, ContentBlock::ToolResult(_))),
            "oversized tool result must be dropped whole, not clipped: {built:?}"
        );
        assert_eq!(
            built.last(),
            Some(&Message::text(Role::User, TRAILING_ROUTING_INSTRUCTION))
        );
    }

    #[test]
    fn a_window_drops_an_orphaned_mcp_result_when_budget_cuts_pair() {
        let mcp_call = Message::new(
            Role::Assistant,
            vec![ContentBlock::Mcp(McpContent::Call {
                server_name: "server".to_string(),
                call: ToolCall {
                    id: "mcp-big".to_string(),
                    name: "write_file".to_string(),
                    arguments: serde_json::json!({ "body": "a".repeat(300) }),
                },
            })],
        );
        let mcp_result = Message::new(
            Role::Tool,
            vec![ContentBlock::Mcp(McpContent::Result(ToolResult {
                tool_call_id: "mcp-big".to_string(),
                content: vec![ContentBlock::Text {
                    text: "tool output".to_string(),
                }],
                is_error: None,
            }))],
        );
        let request = messages_request(vec![
            Message::text(Role::User, "initial task"),
            mcp_call,
            mcp_result.clone(),
            Message::text(Role::Assistant, "newest reply"),
        ]);

        let built = budgeted_input(Some(6), 300).build_messages(&State::default(), &request);

        assert!(payload_chars(&built) <= 300);
        assert!(
            !built.contains(&mcp_result),
            "orphaned MCP result must be dropped when its call does not fit: {built:?}"
        );
        assert!(built.contains(&Message::text(Role::Assistant, "newest reply")));
    }

    #[test]
    fn image_validation_uses_the_reserved_budget_build_messages_uses() -> Result<()> {
        let image = ContentBlock::Image {
            source: ImageSource::Url {
                url: "https://example.test/image.png".into(),
                detail: None,
            },
        };
        let latest = Message::new(
            Role::User,
            vec![
                ContentBlock::Text {
                    text: "u".repeat(100),
                },
                image.clone(),
                image,
            ],
        );
        let request = messages_request(vec![
            Message::text(Role::User, "initial task"),
            latest.clone(),
            Message::text(Role::Assistant, "a".repeat(100)),
        ]);
        let mut input = budgeted_input(Some(2), 256);
        input.judge_max_images = Some(1);

        // The latest message fits the full budget but not the budget left after
        // reserving the trailing instruction, so the judge never receives it.
        let built = input.build_messages(&State::default(), &request);
        assert!(!built.contains(&latest));
        input.validate_request(&request)?;

        // When the latest message does reach the judge, the image cap still applies.
        let kept_request = messages_request(vec![
            Message::text(Role::User, "initial task"),
            latest,
            Message::text(Role::Assistant, "ok"),
        ]);
        assert!(matches!(
            input.validate_request(&kept_request),
            Err(LibsyError::InvalidRequest { .. })
        ));
        Ok(())
    }

    #[test]
    fn judge_char_budget_validation_and_deserialization() {
        let default_parsed: TaskClassifierConfig = serde_json::from_value(serde_json::json!({
            "base_threshold": 0.5,
        }))
        .expect("default judge_char_budget parses");
        assert_eq!(default_parsed.judge_char_budget, DEFAULT_JUDGE_CHAR_BUDGET);

        let custom_parsed: TaskClassifierConfig = serde_json::from_value(serde_json::json!({
            "base_threshold": 0.5,
            "judge_char_budget": 4096,
        }))
        .expect("custom judge_char_budget parses");
        assert_eq!(custom_parsed.judge_char_budget, 4096);

        assert!(
            LlmTaskClassifier::new(LlmClassifierConfig::Capability {
                config: TaskClassifierConfig {
                    judge_char_budget: 256,
                    ..test_config(TEST_THRESHOLD)
                },
            })
            .is_ok()
        );

        for config in [
            LlmClassifierConfig::Capability {
                config: TaskClassifierConfig {
                    judge_char_budget: 255,
                    ..test_config(TEST_THRESHOLD)
                },
            },
            LlmClassifierConfig::Custom {
                default_target: Category::Capable,
                config: CustomClassifierConfig {
                    judge_char_budget: 255,
                    ..CustomClassifierConfig::new(
                        "Route by topic.",
                        serde_json::json!({"type": "object"}),
                        CustomClassifierPolicy::target_selector("/target"),
                    )
                },
            },
            LlmClassifierConfig::Escalation {
                contract: ClassifierContractConfig::default(),
                config: EscalationJudgeConfig {
                    judge_char_budget: 255,
                    ..EscalationJudgeConfig::default()
                },
                max_output_tokens: DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
                judge_deadline_ms: None,
            },
            LlmClassifierConfig::Direct {
                default_target: Category::Efficient,
                config: DirectClassifierConfig {
                    options: vec![Category::Efficient, Category::Capable],
                    fail_open: true,
                    classify_trigger: ClassifyTrigger::EveryRequest,
                    message_hash_fallback: false,
                    recent_turn_window: None,
                    judge_char_budget: 255,
                },
            },
        ] {
            let error = LlmTaskClassifier::new(config)
                .err()
                .expect("budget below 256 must fail");
            assert!(
                error
                    .to_string()
                    .contains("judge_char_budget must be at least 256"),
                "{error}"
            );
        }
    }

    #[test]
    fn the_default_path_is_left_unchanged() -> Result<()> {
        // No window means no conversation to be distracted by, so the default
        // request shape stays exactly as it was.
        let judge = capability_judge(None)?;
        let request = Request {
            llm_request: LlmRequest {
                messages: vec![Message::text(Role::User, "the task")],
                ..LlmRequest::default()
            },
            raw_request: None,
            metadata: None,
        };

        let built = judge.build_request(&State::default(), &request);

        // The task message alone; the rubric reaches the judge as an instruction block
        // rather than a message, so nothing was dropped by it not being counted here.
        assert_eq!(built.llm_request.messages.len(), 1);
        assert!(!built.llm_request.instructions.is_empty());
        assert!(
            !built
                .llm_request
                .messages
                .iter()
                .filter_map(|message| message.text_content("\n"))
                .any(|text| text.contains(TRAILING_ROUTING_INSTRUCTION))
        );
        Ok(())
    }

    #[test]
    fn capability_judge_builds_a_structured_request() -> Result<()> {
        let judge = capability_judge(None)?;
        let request = Request {
            llm_request: LlmRequest {
                model: Some("inbound".to_string()),
                messages: vec![
                    Message::text(Role::System, "client instructions"),
                    Message::text(Role::Developer, "client developer instructions"),
                    Message::text(Role::User, "initial task"),
                    Message::text(Role::Assistant, "old response"),
                    Message::text(Role::User, "old follow-up"),
                    Message::text(Role::Assistant, "recent 1"),
                    Message::text(Role::User, "recent 2"),
                    Message::text(Role::Assistant, "recent 3"),
                    Message::text(Role::User, "recent 4"),
                    Message::text(Role::Assistant, "recent 5"),
                ],
                ..LlmRequest::default()
            },
            raw_request: None,
            metadata: None,
        };
        let judge_request = judge.build_request(&State::default(), &request);

        assert_eq!(judge_request.llm_request.model, request.llm_request.model);
        assert_eq!(judge_request.llm_request.instructions.len(), 1);
        assert_eq!(judge_request.llm_request.instructions[0].role, Role::System);
        assert_eq!(
            judge_request.llm_request.instructions[0].content,
            InstructionBlock {
                role: Role::System,
                content: Message::text(Role::System, judge.contract().system_prompt()).content,
            }
            .content,
        );
        assert_eq!(judge_request.llm_request.messages.len(), 2);
        let contents = judge_request
            .llm_request
            .messages
            .iter()
            .filter_map(|message| message.text_content("\n"))
            .collect::<Vec<_>>();
        assert!(contents.contains(&"recent 4".to_string()));
        assert!(contents.contains(&"initial task".to_string()));
        assert!(!contents.contains(&"recent 5".to_string()));
        assert!(!contents.contains(&"client instructions".to_string()));
        assert_eq!(
            judge_request.llm_request.output.response_format,
            Some(judge.contract().response_format().clone())
        );
        assert_eq!(
            judge_request.llm_request.output.max_output_tokens,
            Some(DEFAULT_JUDGE_MAX_OUTPUT_TOKENS)
        );
        Ok(())
    }

    fn sample_value(spec: &Value) -> Value {
        if let Some(first) = spec
            .get("enum")
            .and_then(Value::as_array)
            .and_then(|values| values.first())
        {
            return first.clone();
        }
        match spec.get("type").and_then(Value::as_str) {
            Some("number") => serde_json::json!(0.5),
            Some("boolean") => serde_json::json!(false),
            _ => serde_json::json!("sample"),
        }
    }

    fn schema_shaped_verdict(schema: &Value) -> Result<String> {
        let properties = schema
            .pointer("/json_schema/schema/properties")
            .and_then(Value::as_object)
            .ok_or_else(|| LibsyError::AlgorithmError {
                message: "packaged schema declares no properties".to_string(),
            })?;
        Ok(Value::Object(
            properties
                .iter()
                .map(|(name, spec)| (name.clone(), sample_value(spec)))
                .collect(),
        )
        .to_string())
    }

    /// Built from the schema so a property added there fails here rather than silently
    /// rejecting every production verdict.
    #[test]
    fn every_schema_property_round_trips_through_the_judge_parser() -> Result<()> {
        let contract =
            LlmTaskClassifier::load_capability_contract(&ClassifierContractConfig::default())?;
        let schema = contract.response_format();
        let reply = schema_shaped_verdict(schema)?;
        let judge: CapabilityJudge = StructuredJudge::new(
            TaskInput {
                recent_turn_window: None,
                judge_max_images: None,
                omit_inline_instructions: false,
                judge_char_budget: DEFAULT_JUDGE_CHAR_BUDGET,
            },
            contract,
            SerdeDecoder::new(),
            JudgeRuntimeConfig::new(DEFAULT_JUDGE_MAX_OUTPUT_TOKENS)?,
        );

        let verdict = judge.parse(&text_response(None, reply))?;

        assert!(verdict.is_valid());
        assert!((0.0..=1.0).contains(&verdict.p_solve));
        Ok(())
    }

    #[test]
    fn packaged_prompt_keeps_the_schema_in_the_structured_request() -> Result<()> {
        let contract =
            LlmTaskClassifier::load_capability_contract(&ClassifierContractConfig::default())?;
        let prompt = contract.system_prompt();
        let schema_name = contract
            .response_format()
            .pointer("/json_schema/name")
            .and_then(Value::as_str)
            .ok_or_else(|| LibsyError::AlgorithmError {
                message: "packaged response schema has no name".to_string(),
            })?;
        assert_eq!(schema_name, "CapabilityClassifierDecision");
        assert!(prompt.contains("SUP-1 [supported]"));
        assert!(prompt.contains("SUP-5 [supported]"));
        assert!(!prompt.contains("{{RESPONSE_SCHEMA}}"));
        assert!(!prompt.contains("\"type\": \"object\""));
        assert!(!prompt.contains("\"json_schema\""));
        assert!(!prompt.contains(schema_name));
        let rule_values = contract
            .response_format()
            .pointer("/json_schema/schema/properties/primary_rule/enum")
            .and_then(Value::as_array)
            .ok_or_else(|| LibsyError::AlgorithmError {
                message: "rendered response schema has no primary rule enum".to_string(),
            })?;
        assert!(
            rule_values
                .iter()
                .any(|value| value.as_str() == Some("SUP-1"))
        );
        assert!(
            rule_values
                .iter()
                .any(|value| value.as_str() == Some("none"))
        );
        Ok(())
    }
}
