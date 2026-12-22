// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One-way capable-to-efficient handoff using complete tool history and a decision judge.

use std::collections::{BTreeMap, HashMap, HashSet, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use switchyard_protocol::{
    BooleanEstimate, Category, ContentBlock, DecisionKind, DecisionQuestion, DecisionRequest,
    DecisionValue, Message, Metadata, Request, Response, Role, ToolCall,
};

use super::fall_through::{FallThrough, session_from_prompt_cache_key};
use super::util::affinity::is_environment_context;
use super::util::llm_judge::{libsy_error_reason, report_fail_open};
use super::util::robustness::safe_error_summary;
use crate::{
    Algorithm, Classification, Classifier, Driver, LibsyError, Result, RoutingOutcome, Score,
    State, StateValue,
};

const POLICY: &str = include_str!("../prompts/handoff/instructions.txt");
const NOT_READY: &str = r#"{"judgement": "HANDOFF_NOT_READY"}"#;
const FALSE_DESCRIPTION: &str = "HANDOFF_NOT_READY: pivotal uncertainty remains.";
const TRUE_DESCRIPTION: &str =
    "HANDOFF_READY: the grounded approach can be executed by a capable smaller agent.";
/// Time after which one request starts no new judge call. Later requests judge the
/// remaining tool turns, so a long unjudged history catches up over several requests.
const JUDGE_BUDGET: Duration = Duration::from_secs(30);

/// How the history reaches the decision model. Use the format it was trained with.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffStateFormat {
    /// Python-compatible JSON text, passed to the decision model verbatim.
    #[default]
    JsonString,
    /// Structured history, serialized by the decision model's endpoint.
    JsonObject,
}

/// Starts on capable and retains efficient after a valid readiness judgment.
pub struct HandoffRouter {
    route: FallThrough,
}

impl HandoffRouter {
    /// `ready_threshold` applies to P(READY); ties stay capable. The runner default is
    /// 0.5. Choose any other threshold on development data.
    /// `state_format` selects the state representation the decision model expects.
    pub fn new(ready_threshold: f64, state_format: HandoffStateFormat) -> Result<Self> {
        Self::with_judge_budget(ready_threshold, state_format, JUDGE_BUDGET)
    }

    fn with_judge_budget(
        ready_threshold: f64,
        state_format: HandoffStateFormat,
        judge_budget: Duration,
    ) -> Result<Self> {
        if !(0.0..=1.0).contains(&ready_threshold) {
            return Err(LibsyError::AlgorithmError {
                message: "handoff ready_threshold must be between 0 and 1".into(),
            });
        }
        Ok(Self {
            route: FallThrough::new_with_state()
                .with_name("handoff")
                .with_classifier(Arc::new(HandoffClassifier {
                    ready_threshold,
                    state_format,
                    judge_budget,
                })),
        })
    }
}

#[async_trait]
impl Algorithm for HandoffRouter {
    fn name(&self) -> &str {
        "handoff"
    }

    async fn route(
        self: Arc<Self>,
        driver: Driver,
        mut request: Request,
    ) -> Result<RoutingOutcome> {
        let capable = driver.models_for(&Category::Capable).to_vec();
        let original_metadata = session_from_prompt_cache_key(&mut request);
        let metadata = request.metadata.get_or_insert_default();
        if let Some(session) = metadata.session_id.as_deref().filter(|s| !s.is_empty()) {
            // Scope both the lock and session-final cleanup to this task/agent.
            // Restore the public metadata before forwarding the actor request.
            // A child without its own ID gets no retained state, so it cannot
            // share or clear the parent's.
            metadata.session_id = (!missing_agent_identity(metadata))
                .then(|| json!([session, metadata.task_id, metadata.agent_id]).to_string());
        }
        let mut outcome = self.route.execute(driver, request).await?;
        outcome.request.metadata = original_metadata;
        // A failed capable call must not bypass the readiness gate through ordinary
        // completion fallback. After handoff, the host can still recover a failed
        // efficient request on capable without changing the retained routing phase.
        if outcome
            .selected_model_ids
            .first()
            .is_some_and(|id| capable.contains(id))
        {
            outcome.selected_model_ids.retain(|id| capable.contains(id));
        }
        Ok(outcome)
    }
}

#[derive(Default, Serialize, Deserialize)]
struct HandoffState {
    task: Option<u64>,
    prefix: Vec<u64>,
    /// Set once the judge finds the task ready; the session stays on efficient after.
    handoff_turn: Option<usize>,
}

struct HandoffClassifier {
    ready_threshold: f64,
    state_format: HandoffStateFormat,
    judge_budget: Duration,
}

/// Sub-agent work without its own agent ID cannot be told apart from the parent.
fn missing_agent_identity(metadata: &Metadata) -> bool {
    metadata.subagent_identity_unsupported
        || ((metadata.is_subagent || metadata.is_subagent_work())
            && metadata.agent_id.as_deref().is_none_or(str::is_empty))
}

fn fingerprint(value: &str) -> u64 {
    let mut hash = DefaultHasher::new();
    value.hash(&mut hash);
    hash.finish()
}

fn state_key(request: &Request) -> String {
    let metadata = request.metadata.as_ref();
    // FallThrough owns the session scope; task and agent remain independent inside it.
    format!(
        "handoff:{}",
        json!([
            metadata.and_then(|m| m.task_id.as_deref()),
            metadata.and_then(|m| m.agent_id.as_deref()),
        ])
    )
}

/// Match Python json.dumps(..., ensure_ascii=False), including spacing and key
/// order. A string state reaches the decision model verbatim; a Rust JSON
/// object would reorder the role/content keys and change the trained prompt.
fn state_text(history: &[(&str, &str)]) -> String {
    let messages = history
        .iter()
        .map(|(role, content)| {
            format!(
                r#"{{"role": {}, "content": {}}}"#,
                json!(role),
                json!(content)
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(r#"{{"history": [{messages}]}}"#)
}

fn decision_request(history: &[(&str, &str)], state_format: HandoffStateFormat) -> DecisionRequest {
    let input = match state_format {
        HandoffStateFormat::JsonString => Value::String(state_text(history)),
        HandoffStateFormat::JsonObject => {
            // Role before content, as in Python's training dictionaries (preserve_order).
            // The decision model's endpoint escapes and serializes this object.
            let history: Vec<_> = history
                .iter()
                .map(|(role, content)| json!({"role": role, "content": content}))
                .collect();
            json!({"history": history})
        }
    };
    DecisionRequest {
        model: None,
        input,
        questions: BTreeMap::from([(
            "handoff".into(),
            DecisionQuestion {
                instructions: Value::String(POLICY.trim_end().into()),
                kind: DecisionKind::Boolean {
                    false_description: Some(Value::String(FALSE_DESCRIPTION.into())),
                    true_description: Some(Value::String(TRUE_DESCRIPTION.into())),
                },
            },
        )]),
    }
}

impl HandoffClassifier {
    /// Judges each tool turn past `saved.prefix` until one is READY, a call fails, or
    /// the judge budget runs out. Returns the reason code, the last READY probability,
    /// and the judge call count.
    async fn judge(
        &self,
        driver: &Driver,
        saved: &mut HandoffState,
        observations: &[String],
        fingerprints: &[u64],
    ) -> Result<(&'static str, Option<f64>, usize)> {
        let judge = driver.first_model_for(&Category::Judge)?;
        let deadline = Instant::now() + self.judge_budget;
        let processed = saved.prefix.len();
        let mut history = Vec::new();
        let mut probability = None;
        let mut calls = 0;
        for (index, observation) in observations.iter().enumerate() {
            history.push(("user", observation.as_str()));
            if index >= processed {
                // Always make one call so every request makes progress.
                if calls > 0 && Instant::now() >= deadline {
                    return Ok(("judge_budget_exhausted", probability, calls));
                }
                calls += 1;
                let response = driver
                    .call_decision(decision_request(&history, self.state_format), judge.clone())
                    .await;
                let score = response.and_then(|response| {
                    match response.answers.get("handoff").map(|a| &a.value) {
                        Some(DecisionValue::Boolean(BooleanEstimate::ProbabilityTrue(p)))
                            if (0.0..=1.0).contains(&p.0) =>
                        {
                            Ok(p.0)
                        }
                        _ => Err(LibsyError::invalid_decision(
                            judge.clone(),
                            "handoff requires a finite READY probability",
                        )),
                    }
                });
                match score {
                    Ok(p) => {
                        probability = Some(p);
                        saved.prefix.push(fingerprints[index]);
                        if p > self.ready_threshold {
                            saved.handoff_turn = Some(index + 1);
                            return Ok(("handoff_ready", probability, calls));
                        }
                    }
                    Err(error) => {
                        // Leave this boundary unprocessed so a later request can retry.
                        // Never insert a fabricated NOT_READY answer.
                        let reason = libsy_error_reason(&error);
                        report_fail_open(judge.as_str(), safe_error_summary(&error), reason);
                        return Ok((reason, probability, calls));
                    }
                }
            }
            history.push(("assistant", NOT_READY));
        }
        Ok(("not_ready", probability, calls))
    }
}

#[async_trait]
impl Classifier for HandoffClassifier {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let mut probability = None;
        let mut ready = false;
        let mut handoff_turn = None;
        let mut tool_turns = 0;
        let mut judge_calls = 0;
        let key = state_key(request);
        let saved = match state.extra.get(&key) {
            Some(StateValue::String(value)) => serde_json::from_str(value),
            None => Ok(HandoffState::default()),
            _ => Err(serde::de::Error::custom("invalid handoff state")),
        };
        let view = if request
            .metadata
            .as_ref()
            .is_some_and(missing_agent_identity)
        {
            Err("missing_agent_identity")
        } else {
            observations(&request.llm_request.messages)
        };
        let reason = match (saved, view) {
            (Err(_), _) => "invalid_state",
            (_, Err(error)) => error,
            (Ok(mut saved), Ok((task, observations))) => {
                tool_turns = observations.len();
                let task = fingerprint(&task);
                let fingerprints: Vec<_> = observations.iter().map(|s| fingerprint(s)).collect();
                let changed = saved.task.is_some_and(|old| old != task)
                    || !fingerprints.starts_with(&saved.prefix);
                let reason = if changed && !request.llm_request.has_compaction {
                    "history_changed"
                } else {
                    if changed {
                        // Compaction replaced earlier turns with a summary. Restart the
                        // history but keep a handoff that already happened.
                        saved.prefix.clear();
                    }
                    saved.task = Some(task);
                    let reason = if saved.handoff_turn.is_some() {
                        "handoff_retained"
                    } else {
                        let reason;
                        (reason, probability, judge_calls) = self
                            .judge(driver, &mut saved, &observations, &fingerprints)
                            .await?;
                        reason
                    };
                    ready = saved.handoff_turn.is_some();
                    if ready {
                        saved.prefix = fingerprints;
                    }
                    let serialized = serde_json::to_string(&saved).map_err(|error| {
                        LibsyError::external("serializing handoff state", error)
                    })?;
                    state.extra.insert(key, StateValue::String(serialized));
                    reason
                };
                handoff_turn = saved.handoff_turn;
                reason
            }
        };
        let category = if ready {
            Category::Efficient
        } else {
            Category::Capable
        };
        let selected = Score {
            target: driver.first_model_for(&category)?.clone(),
            confidence: 1.0,
            category: Some(category.clone()),
            target_locked: false,
        };
        let evidence = json!({"source": "handoff", "reason_code": reason,
            "verdict": category.as_str(), "ready_probability": probability,
            "ready_threshold": self.ready_threshold, "tool_turns": tool_turns,
            "judge_calls": judge_calls, "handoff_tool_turn": handoff_turn});
        driver.record_judgment(Some(selected.clone()), Some(evidence.clone()));
        driver.set_evidence(evidence);
        Ok((Classification::Scores(vec![selected]), None))
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// `task` is set only for the first turn, which opens the judge session.
fn format_observation(task: Option<&str>, turn: usize, call: &ToolCall, output: &str) -> String {
    let id = escape(&call.id);
    let name = escape(&call.name);
    let arguments = escape(&call.arguments.to_string());
    let output = escape(output);
    let session = task.map_or_else(String::new, |task| {
        format!(
            "<handoff_judge_session>\n  <input_type>original_task</input_type>\n  <original_task>\n{}\n    </original_task>\n</handoff_judge_session>\n\n",
            escape(task)
        )
    });
    format!(
        "{session}<handoff_judge_observation>\n  <input_type>large_agent_tool_turn</input_type>\n  <turn_index>\n{turn}\n    </turn_index>\n\n  <tool_call>\n    <tool_call_id>\n{id}\n    </tool_call_id>\n    <tool_name>\n{name}\n    </tool_name>\n    <tool_arguments>\n{arguments}\n    </tool_arguments>\n  </tool_call>\n  <tool_response>\n    <tool_call_id>\n{id}\n    </tool_call_id>\n    <content>\n{output}\n    </content>\n  </tool_response>\n</handoff_judge_observation>"
    )
}

/// Only the judge view is reconstructed. The actor request remains untouched.
fn observations(messages: &[Message]) -> std::result::Result<(String, Vec<String>), &'static str> {
    let mut task = Vec::new();
    let mut pending = HashMap::new();
    let mut seen = HashSet::new();
    let mut observations = Vec::new();
    for message in messages {
        if matches!(message.role, Role::System | Role::Developer) {
            continue;
        }
        for block in &message.content {
            match block {
                ContentBlock::Text { text } if message.role == Role::User => {
                    if !seen.is_empty() {
                        // Codex re-sends its environment, e.g. when the date changes.
                        if text.trim().is_empty() || is_environment_context(block) {
                            continue;
                        }
                        return Err("user_followup");
                    }
                    task.push(text.as_str());
                }
                ContentBlock::ToolCall(call) => {
                    if call.id.is_empty() || !seen.insert(call.id.as_str()) {
                        return Err("invalid_tool_history");
                    }
                    pending.insert(call.id.as_str(), call);
                }
                ContentBlock::ToolResult(result) => {
                    let call = pending
                        .remove(result.tool_call_id.as_str())
                        .ok_or("incomplete_tool_history")?;
                    let output = result
                        .content
                        .iter()
                        .map(|block| match block {
                            ContentBlock::Text { text } => Ok(text.as_str()),
                            _ => Err("unsupported_tool_content"),
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()?
                        .join("");
                    let output = if result.is_error == Some(true) {
                        format!("[tool_error=true]\n{output}")
                    } else {
                        output
                    };
                    let first_task = observations.is_empty().then(|| task.join("\n"));
                    observations.push(format_observation(
                        first_task.as_deref(),
                        observations.len() + 1,
                        call,
                        &output,
                    ));
                }
                ContentBlock::Text { .. }
                | ContentBlock::Reasoning { .. }
                | ContentBlock::Refusal { .. } => {}
                _ => return Err("unsupported_content"),
            }
        }
    }
    if !pending.is_empty() {
        return Err("pending_tool_calls");
    }
    let task = task.join("\n");
    if task.trim().is_empty() {
        return Err("missing_task");
    }
    Ok((task, observations))
}

#[cfg(test)]
mod tests;
