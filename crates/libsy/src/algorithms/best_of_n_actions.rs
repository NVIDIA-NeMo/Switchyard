// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sample alternative next actions, select one, and return that assistant response unchanged.
//!
//! This follows Mid-Harness (<https://arxiv.org/abs/2609.39982>): sample several
//! responses from the same history, drop the ones that cannot run or repeat another
//! sample, and let a verifier model compare the rest in pairs.

mod candidate;
mod context;
mod judgment;
mod prompts;
mod tournament;

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::future::join_all;
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{Value, json};
use switchyard_protocol::{
    Category, ChoiceOption, ContentBlock, DecisionKind, DecisionQuestion, DecisionRequest,
    InstructionBlock, LlmClientError, LlmRequest, Message, ModelId, OutputParams, Request, Role,
    SamplingParams, Tool, Usage, completion_text,
};

use self::candidate::Candidate;
use self::context::{CANDIDATE_MAX_CHARS, VerifierContext, truncate_middle};
use self::judgment::{DECISION_QUESTION, Preference, decision_preference, score_preference};
use self::tournament::{Pair, Schedule};
use super::util::buffered_response::buffer_response;
use super::util::llm_judge::libsy_error_reason;
use super::util::prompts::drop_exact_replay;
use crate::{Algorithm, Driver, LibsyError, Result, RoutingOutcome};

/// Largest sample count that still compares every pair of candidates.
const ROUND_ROBIN_MAX_CANDIDATES: usize = 4;
const VERIFIER_MAX_OUTPUT_TOKENS: u64 = 2048;

/// How the verifier is asked to compare two candidate actions.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum VerifierMode {
    /// A chat model scores both candidates and names a winner in JSON.
    #[default]
    Score,
    /// A decision model chooses A or B. Called through [`Driver::call_decision`].
    Decision,
}

impl VerifierMode {
    fn name(self) -> &'static str {
        match self {
            Self::Score => "score",
            Self::Decision => "decision",
        }
    }
}

/// Settings for sampling candidate actions from one generator.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BestOfNActionsConfig {
    /// Number of independent model calls per request.
    pub num_candidates: usize,
    /// Overrides the caller's sampling temperature, including when sampling once.
    pub temperature: f64,
    /// Deadline for each sampled call and its complete stream when sampling more than once.
    pub candidate_timeout_ms: u64,
    /// Kind of verifier model in [`Category::Judge`]. Unused when that category is empty.
    pub verifier_mode: VerifierMode,
    /// Deadline for one comparison by the verifier.
    pub verifier_timeout_ms: u64,
}

impl Default for BestOfNActionsConfig {
    fn default() -> Self {
        Self {
            num_candidates: 4,
            temperature: 0.8,
            candidate_timeout_ms: 60_000,
            verifier_mode: VerifierMode::Score,
            verifier_timeout_ms: 120_000,
        }
    }
}

/// Samples next actions concurrently and returns one of them.
///
/// With a model in [`Category::Judge`], that model compares the distinct valid samples
/// and the most preferred one is returned. Without one, the first valid sample is returned.
pub struct BestOfNActions {
    config: BestOfNActionsConfig,
}

/// The chosen candidate and how it was chosen.
struct Selection {
    /// Position in the list of completed samples.
    position: usize,
    fallback_reason: Option<&'static str>,
    valid: usize,
    unique: usize,
    /// Verifier record, when a verifier ran. Holds no conversation or candidate text.
    verifier: Option<Value>,
    /// Weighted win rate by position in the list of completed samples.
    scores: Vec<(usize, f64)>,
}

impl BestOfNActions {
    /// Creates a sampler with positive sample count and deadlines, and temperature in `0..=2`.
    pub fn new(config: BestOfNActionsConfig) -> Result<Self> {
        let invalid = if config.num_candidates == 0 {
            Some("num_candidates must be at least 1")
        } else if !(0.0..=2.0).contains(&config.temperature) {
            Some("temperature must be finite and between 0 and 2")
        } else if config.candidate_timeout_ms == 0 {
            Some("candidate_timeout_ms must be at least 1")
        } else if config.verifier_timeout_ms == 0 {
            Some("verifier_timeout_ms must be at least 1")
        } else {
            None
        };
        if let Some(message) = invalid {
            return Err(LibsyError::AlgorithmError {
                message: format!("best_of_n_actions: {message}"),
            });
        }
        Ok(Self { config })
    }

    /// Chooses among completed samples. Always returns one of them: every failure of
    /// the verifier falls back to the first distinct valid sample.
    async fn select(
        &self,
        driver: &Driver,
        request: &Request,
        candidates: &[Candidate],
    ) -> Selection {
        let valid = (0..candidates.len())
            .filter(|&position| candidates[position].is_valid)
            .collect::<Vec<_>>();
        let mut seen = HashSet::new();
        let unique = valid
            .iter()
            .copied()
            .filter(|&position| seen.insert(candidates[position].signature.as_str()))
            .collect::<Vec<_>>();
        let mut selection = Selection {
            position: unique.first().copied().unwrap_or(0),
            fallback_reason: None,
            valid: valid.len(),
            unique: unique.len(),
            verifier: None,
            scores: Vec::new(),
        };
        if valid.is_empty() {
            // Let the harness handle the response as it would in a single-sample run.
            selection.fallback_reason = Some("all_invalid");
            return selection;
        }
        if unique.len() == 1 {
            if valid.len() > 1 {
                selection.fallback_reason = Some("skipped_identical");
            }
            return selection;
        }
        let Some(verifier) = driver.models_for(&Category::Judge).first().cloned() else {
            return selection;
        };

        let context = VerifierContext::new(&request.llm_request);
        let rendered = unique
            .iter()
            .map(|&position| truncate_middle(&candidates[position].render(), CANDIDATE_MAX_CHARS))
            .collect::<Vec<_>>();
        let schedule = if self.config.num_candidates <= ROUND_ROBIN_MAX_CANDIDATES {
            Schedule::RoundRobin
        } else {
            Schedule::RingPivot
        };
        // The same request gives the same schedule, so a run can be reproduced from logs.
        let session_id = request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.session_id.as_deref())
            .unwrap_or_default();
        let seed = format!("{session_id}:{}", request.llm_request.messages.len());
        let usage = Mutex::new((0, 0));
        let tournament = tournament::run(unique.len(), schedule, &seed, |pair: Pair| {
            self.compare(
                driver,
                request,
                &verifier,
                schedule,
                context.pair_prompt(self.user_template(), &rendered[pair.a], &rendered[pair.b]),
                &usage,
            )
        })
        .await;

        let sample = |unique_position: usize| candidates[unique[unique_position]].index;
        let comparisons = tournament
            .comparisons
            .iter()
            .map(|comparison| {
                json!({
                    "stage": comparison.stage,
                    "a": sample(comparison.pair.a),
                    "b": sample(comparison.pair.b),
                    "is_valid": comparison.preference.is_some(),
                    "p_a": comparison.preference.map(|preference| preference.p_a),
                    "weight": comparison.preference.map(|preference| preference.weight),
                    "scores": comparison.preference.and_then(|preference| preference.scores),
                })
            })
            .collect::<Vec<_>>();
        let failed = tournament
            .comparisons
            .iter()
            .filter(|comparison| comparison.preference.is_none())
            .count();
        let (input_tokens, output_tokens) = *usage.lock();
        selection.verifier = Some(json!({
            "model": verifier,
            "mode": self.config.verifier_mode.name(),
            "schedule": schedule.name(),
            "n_comparisons": comparisons.len(),
            "n_failed": failed,
            "comparisons": comparisons,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }));
        selection.scores = tournament
            .scores
            .iter()
            .enumerate()
            .filter_map(|(unique_position, score)| Some((unique[unique_position], (*score)?)))
            .collect();
        selection.position = unique[tournament.winner];
        selection.fallback_reason = tournament.fallback_reason;
        selection
    }

    fn user_template(&self) -> &'static str {
        match self.config.verifier_mode {
            VerifierMode::Score => prompts::score_user(),
            VerifierMode::Decision => prompts::decision_user(),
        }
    }

    /// Asks the verifier which of two candidates is better. Returns `None` when the
    /// call fails, runs past its deadline, or gives an invalid reply.
    async fn compare(
        &self,
        driver: &Driver,
        request: &Request,
        verifier: &ModelId,
        schedule: Schedule,
        user_prompt: String,
        usage: &Mutex<(u64, u64)>,
    ) -> Option<Preference> {
        let deadline = Duration::from_millis(self.config.verifier_timeout_ms);
        let judged = match self.config.verifier_mode {
            VerifierMode::Score => {
                let verifier_request = score_request(request, schedule, user_prompt);
                tokio::time::timeout(deadline, async {
                    let response = driver
                        .call_model_with_error_recovery(
                            verifier_request,
                            vec![verifier.clone()],
                            true,
                        )
                        .await?;
                    let reply = response
                        .llm_response
                        .into_agg()
                        .await
                        .map_err(|source| LibsyError::client_call(verifier.clone(), source))?;
                    Ok((score_preference(&completion_text(&reply)), reply.usage))
                })
                .await
            }
            VerifierMode::Decision => {
                tokio::time::timeout(deadline, async {
                    let response = driver
                        .call_decision(decision_request(user_prompt), verifier.clone())
                        .await?;
                    Ok((decision_preference(&response), response.usage))
                })
                .await
            }
        };
        let (preference, reason) = match judged {
            Ok(Ok((preference, call_usage))) => {
                add_usage(usage, &call_usage);
                (
                    preference,
                    preference.is_none().then_some("invalid_verdict"),
                )
            }
            Ok(Err(error)) => (None, Some(libsy_error_reason(&error))),
            Err(_) => (None, Some("timeout")),
        };
        if let Some(reason_code) = reason {
            tracing::debug!(
                verifier = %verifier,
                reason_code,
                "action comparison gave no preference"
            );
        }
        preference
    }
}

fn add_usage(total: &Mutex<(u64, u64)>, usage: &Usage) {
    let mut total = total.lock();
    total.0 += usage.input_tokens.unwrap_or(0);
    total.1 += usage.output_tokens.unwrap_or(0);
}

/// A fresh chat request for one scored comparison. It carries no tools and none of the
/// generator's history beyond the text in `user_prompt`.
fn score_request(request: &Request, schedule: Schedule, user_prompt: String) -> Request {
    let system = match schedule {
        Schedule::RoundRobin => prompts::SCORE_SYSTEM,
        Schedule::RingPivot => prompts::SCORE_SYSTEM_2048,
    };
    Request {
        llm_request: LlmRequest {
            instructions: vec![InstructionBlock {
                role: Role::System,
                content: vec![ContentBlock::Text {
                    text: system.to_string(),
                }],
            }],
            messages: vec![Message::text(Role::User, user_prompt)],
            sampling: SamplingParams {
                temperature: Some(0.0),
                ..SamplingParams::default()
            },
            output: OutputParams {
                max_output_tokens: Some(VERIFIER_MAX_OUTPUT_TOKENS),
                response_format: Some(prompts::score_response_format()),
                ..OutputParams::default()
            },
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: request.metadata.clone(),
    }
}

/// One A or B choice question for a decision model.
fn decision_request(user_prompt: String) -> DecisionRequest {
    let options = ["A", "B"]
        .into_iter()
        .map(|label| ChoiceOption {
            id: label.to_string(),
            description: Some(json!(format!(
                "Candidate {label} is the better next action"
            ))),
        })
        .collect();
    DecisionRequest {
        model: None,
        input: json!({"comparison": user_prompt}),
        questions: BTreeMap::from([(
            DECISION_QUESTION.to_string(),
            DecisionQuestion {
                instructions: json!(prompts::decision_system()),
                kind: DecisionKind::Choice { options },
            },
        )]),
    }
}

#[async_trait::async_trait]
impl Algorithm for BestOfNActions {
    fn name(&self) -> &str {
        "best_of_n_actions"
    }

    fn prepare_request(&self, request: &mut Request) -> Result<()> {
        if self.config.num_candidates > 1 {
            let fields = &request.llm_request.extensions.fields;
            // TODO: Materialize provider-owned history and isolate state for each candidate.
            let invalid = if ["previous_response_id", "conversation"]
                .iter()
                .any(|key| fields.get(*key).is_some_and(|value| !value.is_null()))
            {
                Some(
                    "sampling requires history in the request, without previous_response_id or conversation",
                )
            } else if request
                .llm_request
                .tools
                .iter()
                .any(|tool| !matches!(tool, Tool::Function(_)))
            {
                // Provider tools can execute before selection, including on discarded samples.
                Some("sampling supports only harness-executed function tools")
            } else if fields
                .get("n")
                .is_some_and(|value| !value.is_null() && value.as_u64() != Some(1))
            {
                Some("sampling requires the provider n field to be absent or 1")
            } else {
                None
            };
            if let Some(message) = invalid {
                return Err(LibsyError::client_call(
                    request.model_id().unwrap_or_default(),
                    LlmClientError::InvalidRequest {
                        message: format!("best_of_n_actions: {message}"),
                    },
                ));
            }
        }
        request.llm_request.sampling.temperature = Some(self.config.temperature);
        // Same-format replay would otherwise silently restore the caller's temperature.
        drop_exact_replay(&mut request.llm_request);
        request.raw_request = None;
        Ok(())
    }

    async fn route(
        self: Arc<Self>,
        driver: Driver,
        mut request: Request,
    ) -> Result<RoutingOutcome> {
        self.prepare_request(&mut request)?;
        // TODO: Sample from an ordered allocation of multiple generator models.
        let generator = driver.first_model_for(&Category::Any)?.clone();
        // `prepare_request` has rejected every tool that the harness does not run.
        let has_tools = !request.llm_request.tools.is_empty();
        // Without tools every reply ends the turn, so extra samples would all count as
        // the same action.
        if self.config.num_candidates == 1 || !has_tools {
            return Ok(RoutingOutcome::route_to(generator, vec![], request));
        }

        let deadline = Duration::from_millis(self.config.candidate_timeout_ms);
        let samples = join_all((0..self.config.num_candidates).map(|index| {
            let driver = driver.clone();
            let generator = generator.clone();
            let request = request.clone();
            async move {
                let started = Instant::now();
                let result = tokio::time::timeout(deadline, async {
                    let response = driver
                        .call_model_with_error_recovery(request, vec![generator.clone()], true)
                        .await?;
                    buffer_response(generator.as_str(), response).await
                })
                .await
                .unwrap_or_else(|source| {
                    Err(LibsyError::client_call(
                        generator,
                        LlmClientError::Timeout {
                            source: Box::new(source),
                        },
                    ))
                });
                let reason = result.as_ref().err().map(libsy_error_reason);
                let duration_ms = started.elapsed().as_secs_f64() * 1_000.0;
                tracing::debug!(
                    candidate_index = index,
                    duration_ms,
                    is_success = result.is_ok(),
                    reason_code = reason,
                    "action sample completed"
                );
                let evidence = json!({
                    "index": index,
                    "is_success": result.is_ok(),
                    "duration_ms": duration_ms,
                    "reason_code": reason,
                    "usage": result.as_ref().ok().map(|response| &response.agg.usage),
                });
                (result, evidence)
            }
        }))
        .await;

        // join_all retains request order, so completion speed cannot change the selection.
        let tools = request
            .llm_request
            .tools
            .iter()
            .filter_map(|tool| match tool {
                Tool::Function(definition) => Some(definition.name.as_str()),
                _ => None,
            })
            .collect::<HashSet<_>>();
        let mut evidence = Vec::with_capacity(samples.len());
        let mut candidates = Vec::new();
        let mut first_error = None;
        for (index, (result, sample_evidence)) in samples.into_iter().enumerate() {
            evidence.push(sample_evidence);
            match result {
                Ok(response) => candidates.push(Candidate::new(index, response, &tools)),
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        if candidates.is_empty() {
            return Err(first_error.unwrap_or(LibsyError::MissingFinalResponse));
        }

        let selection = self.select(&driver, &request, &candidates).await;
        for candidate in &candidates {
            evidence[candidate.index]["is_valid"] = json!(candidate.is_valid);
        }
        for (position, score) in &selection.scores {
            evidence[candidates[*position].index]["score"] = json!(score);
        }
        driver.set_evidence(json!({
            "source": "best_of_n_actions",
            "num_candidates": self.config.num_candidates,
            "temperature": self.config.temperature,
            "selected_index": candidates[selection.position].index,
            "n_sampled": candidates.len(),
            "n_valid": selection.valid,
            "n_unique": selection.unique,
            "fallback_reason": selection.fallback_reason,
            "candidates": evidence,
            "verifier": selection.verifier,
        }));

        let selected = candidates.swap_remove(selection.position);
        Ok(RoutingOutcome::answered(
            generator,
            request,
            selected.response.into_response(),
        ))
    }
}

#[cfg(test)]
mod tests;
