// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Veto a switch when the added prefill exceeds 10% of the destination's
//! estimated peak KV tokens. The routing utility owns estimation and policy. The
//! Switchyard cost API provides the completed call records and prompt measurements.

mod prefill;

use opentelemetry::KeyValue;
use switchyard_costs::session::prompt_bytes;
use switchyard_protocol::{Category, ModelId, Request};

use self::prefill::{Calibration, predict};
use super::prompts::{append_note, prepend_system_prompt};
use crate::Result;
use crate::algorithms::fall_through::PostProcessor;
use crate::core::algorithm::Driver;
use crate::core::classifier::Score;
use crate::core::state::State;
use crate::observability::meter;

/// Maximum extra prefill as a share of the destination's peak KV tokens.
const PREFILL_OVERHEAD: f64 = 0.10;

/// Counts vetoes by decision and the provider model that keeps the agent.
const DECISIONS_METRIC: &str = "switchyard.cache_aware.decisions";

/// Keeps an agent on the model that has its conversation cached when a move adds
/// too much prefill.
#[derive(Default)]
pub(crate) struct CacheAware {
    /// Bounds the historical evidence used in each prefill estimate.
    calibration: Calibration,
    /// Stage's system instructions for a capable-tier pick.
    capable_prompt: Option<String>,
    /// Stage's system instructions for an efficient-tier pick.
    efficient_prompt: Option<String>,
}

impl CacheAware {
    /// Uses Stage's tier prompts and the default session calibration windows.
    pub(crate) fn new(capable_prompt: Option<String>, efficient_prompt: Option<String>) -> Self {
        Self {
            capable_prompt,
            efficient_prompt,
            ..Self::default()
        }
    }

    /// Measures the candidate's normalized prompt without changing the request.
    fn candidate_bytes(
        &self,
        request: &Request,
        driver: &Driver,
        state: &State,
        target: &ModelId,
        category: Option<&Category>,
    ) -> u64 {
        let tier_prompt = match category {
            Some(Category::Capable) => self.capable_prompt.as_deref(),
            Some(Category::Efficient) => self.efficient_prompt.as_deref(),
            _ => None,
        };
        let target_prompt = driver.target_prompt(target);
        let note = state
            .pick_note
            .as_ref()
            .filter(|(recipient, _)| recipient == target);
        if tier_prompt.is_none() && target_prompt.is_none() && note.is_none() {
            return prompt_bytes(&request.llm_request);
        }

        // Mirror the final request edits before using the same cost API byte
        // measurement that run.rs records for the call that actually served.
        let mut prepared = request.llm_request.clone();
        if let Some((_, note)) = note {
            append_note(&mut prepared, note);
        }
        for prompt in [tier_prompt, target_prompt].into_iter().flatten() {
            prepend_system_prompt(&mut prepared, prompt);
        }
        prompt_bytes(&prepared)
    }
}

impl PostProcessor for CacheAware {
    /// The check reads the agent's earlier calls from [`State::session`].
    fn tracks_calls(&self) -> bool {
        true
    }

    /// Runs the rule on `pick` and replaces its target and tier when the rule
    /// returns another model. Every early return keeps the pick.
    fn process(
        &self,
        state: &mut State,
        request: &Request,
        driver: &Driver,
        pick: &mut Score,
    ) -> Result<()> {
        let Some(session) = state.session.as_ref() else {
            return Ok(());
        };
        let metadata = request.metadata.as_ref();
        let agent = metadata.and_then(|metadata| metadata.agent_id.as_deref());
        let Some(served) = session.last_model(agent) else {
            return Ok(());
        };

        if pick.target == *served {
            return Ok(());
        }

        let Some((tier, current)) = [Category::Capable, Category::Efficient]
            .into_iter()
            .find_map(|tier| {
                let current = driver.models_for(&tier).iter().find(|t| *t == served)?;
                Some((tier, current))
            })
        else {
            return Ok(());
        };
        let destination = &pick.target;
        let estimate = |target, category| {
            predict(
                session,
                agent,
                target,
                self.candidate_bytes(request, driver, state, target, category),
                &self.calibration,
            )
        };
        let Some(current_prefill) = estimate(current, Some(&tier)) else {
            return Ok(());
        };
        let Some(destination_prefill) =
            estimate(destination, pick.category.as_ref()).filter(|prediction| prediction.input > 0)
        else {
            return Ok(());
        };
        // Use the prompt alone until the destination has enough output samples.
        let destination_tokens = destination_prefill
            .peak_kv_tokens
            .unwrap_or(destination_prefill.input);
        let overhead = (destination_prefill.uncached as f64 - current_prefill.uncached as f64)
            / destination_tokens as f64;

        let stay = overhead > PREFILL_OVERHEAD;
        let decision = if stay { "cache_stay" } else { "keep_pick" };
        let evidence = serde_json::json!({
            "decision": decision,
            "current": driver.provider_model(current),
            "destination": driver.provider_model(destination),
            "stay": current_prefill,
            "move": destination_prefill,
            "overhead": overhead,
        });
        let session_id = session.session_id();
        if stay {
            tracing::info!(session_id, agent_id = agent, decision, cache = %evidence, "cache-aware check");
        } else {
            tracing::debug!(session_id, agent_id = agent, cache = %evidence, "cache-aware check");
        }
        if !stay {
            return Ok(());
        }
        meter().u64_counter(DECISIONS_METRIC).build().add(
            1,
            &[
                KeyValue::new("decision", decision),
                KeyValue::new("target_name", driver.provider_model(current).to_string()),
            ],
        );
        pick.target = current.clone();
        pick.category = Some(tier);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use switchyard_costs::session::{SessionCall, SessionState};
    use switchyard_protocol::{Metadata, ModelId, Usage, text_request};

    use super::*;
    use crate::core::algorithm::RuntimeModels;

    #[test]
    fn measures_the_instructions_and_note_for_each_candidate() {
        let mut models = RuntimeModels::default();
        models.set_target_prompts(Arc::new(
            [("strong".into(), "target instructions".into())].into(),
        ));
        let (driver, _) = Driver::new("cache_test", Arc::new(models));
        let router = CacheAware::new(Some("tier instructions".into()), None);
        let request = Request {
            llm_request: text_request(None, "fix the build"),
            ..Default::default()
        };
        let state = State {
            pick_note: Some(("strong".into(), "handoff note".into())),
            ..Default::default()
        };
        let mut strong = request.llm_request.clone();
        append_note(&mut strong, "handoff note");
        prepend_system_prompt(&mut strong, "tier instructions");
        prepend_system_prompt(&mut strong, "target instructions");
        assert_eq!(
            router.candidate_bytes(
                &request,
                &driver,
                &state,
                &"strong".into(),
                Some(&Category::Capable)
            ),
            prompt_bytes(&strong)
        );
        assert_eq!(
            router.candidate_bytes(
                &request,
                &driver,
                &state,
                &"weak".into(),
                Some(&Category::Efficient)
            ),
            prompt_bytes(&request.llm_request)
        );
    }

    /// The agent is on the efficient model. The check keeps the agent there when a
    /// move to the capable model adds more prefill than a tenth of its predicted
    /// peak KV tokens.
    #[test]
    fn a_pick_follows_the_prefill_of_the_next_call() -> Result<()> {
        let (driver, _) = Driver::new(
            "cache_test",
            Arc::new(RuntimeModels::new(
                [
                    (Category::Capable, vec![ModelId::from("strong")]),
                    (Category::Efficient, vec![ModelId::from("weak")]),
                ]
                .into(),
            )),
        );
        let request = Request {
            llm_request: text_request(None, "fix the build"),
            ..Default::default()
        };
        // Every recorded prompt has the size of this request.
        let bytes = prompt_bytes(&request.llm_request);
        // The routing history: the efficient model read `stayed` of its 20,000 prompt
        // tokens each time it kept the agent. Each return to the capable model read
        // `returned` of the `prompt` tokens that the capable model counts.
        let short = Some(500);
        let long = Some(1_000);
        let session = |prompt: u64, (stayed, returned): (u64, u64), output, calls: usize| {
            let (stay, visit) = (("weak", stayed), ("strong", returned));
            let history = [
                ("strong", 0),
                ("weak", 0),
                stay,
                visit,
                stay,
                stay,
                visit,
                stay,
                stay,
                ("retired", 0),
            ];
            let mut session = SessionState::new("s", vec![]);
            for (target, read) in &history[..calls] {
                let tokens = if *target == "strong" { prompt } else { 20_000 };
                let mut call = SessionCall::new(switchyard_observability::ModelCallObservation {
                    selected_model: format!("provider/{target}").into(),
                    is_success: true,
                    duration: std::time::Duration::ZERO,
                    usage: Some(Usage {
                        input_tokens: Some(tokens - read),
                        output_tokens: if *target == "strong" { output } else { short },
                        cache: Usage::cache_details(Some(*read), None),
                        ..Default::default()
                    }),
                });
                call.request_metadata = Some(Metadata::default());
                call.response_metadata = Some(Metadata {
                    served_model: Some((*target).into()),
                    ..Default::default()
                });
                call.record_sent_request(bytes);
                session.append_call(call).unwrap();
            }
            session
        };
        let pick = |target: &str| Score {
            target: target.into(),
            confidence: 0.6,
            category: None,
            forced: false,
        };
        for (pick, prompt, reads, output, calls, expected) in [
            // A stay leaves 1,000 tokens uncached. The move leaves 3,051, adding
            // 2,051 against a budget of 2,050.
            (pick("strong"), 20_000, (19_000, 16_949), short, 9, "weak"),
            // With the same prefill, more output raises the budget above the cost.
            (pick("strong"), 20_000, (19_000, 16_949), long, 9, "strong"),
            // An extra 2,050 is exactly 10% of the 20,500 peak KV estimate.
            (pick("strong"), 20_000, (19_000, 16_950), short, 9, "strong"),
            // Missing output falls back to the 2,000-token prompt-only budget.
            (pick("strong"), 20_000, (19_000, 16_950), None, 9, "weak"),
            // The destination has a longer prompt. The extra 3,000 fits its budget.
            (pick("strong"), 40_000, (19_000, 36_000), short, 9, "strong"),
            // After six calls the capable model has returned once, so its reuse is
            // unknown and the pick stands.
            (pick("strong"), 20_000, (19_000, 2_000), short, 6, "strong"),
            // The tenth call came from a model that the route no longer has, so the
            // pick stands.
            (pick("strong"), 20_000, (19_000, 2_000), short, 10, "strong"),
            // A move would save 85% of the prompt. The pick already stays on weak.
            (pick("weak"), 20_000, (2_000, 19_000), short, 9, "weak"),
        ] {
            let mut state = State {
                session: Some(session(prompt, reads, output, calls)),
                ..Default::default()
            };
            let mut decided = pick.clone();
            CacheAware::default().process(&mut state, &request, &driver, &mut decided)?;
            assert_eq!(
                decided.target.as_str(),
                expected,
                "{pick:?} {reads:?} {output:?} {calls}"
            );
            if decided.target != pick.target {
                assert_eq!(decided.category, Some(Category::Efficient));
            }
        }
        Ok(())
    }
}
