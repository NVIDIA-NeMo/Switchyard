// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Veto a switch when its extra estimated cost exceeds a share of the
//! destination's bill. Switchyard's cost API prices both candidates.

use opentelemetry::KeyValue;
use switchyard_costs::Pricing;
use switchyard_costs::session::{PredictionMethod, PredictionRequest, SessionState, prompt_bytes};
use switchyard_protocol::{Category, Request};

use crate::core::algorithm::Driver;
use crate::core::classifier::Score;
use crate::observability::meter;
use crate::{LibsyError, Result};

/// Counts vetoes by decision and the provider model that keeps the agent.
const DECISIONS_METRIC: &str = "switchyard.cache_aware.decisions";

/// Keeps an agent on its current model when a switch costs too much.
pub(crate) struct CacheAware {
    /// Maximum extra charge for switching, as a fraction of the destination's
    /// predicted bill. A switch at the limit is allowed.
    max_overhead: f64,
    /// Used by library callers and hosts that supply no pricing override.
    bundled_pricing: Pricing,
}

impl CacheAware {
    pub(crate) fn new(max_overhead: f64) -> Result<Self> {
        Ok(Self {
            max_overhead,
            bundled_pricing: Pricing::bundled()
                .map_err(|message| LibsyError::AlgorithmError { message })?,
        })
    }
    /// Keeps the classifier's pick unless the agent's history and both prices
    /// show that switching exceeds the limit.
    pub(crate) fn revise_pick(
        &self,
        session: &SessionState,
        request: &Request,
        driver: &Driver,
        pick: &mut Score,
    ) {
        let metadata = request.metadata.as_ref();
        let agent = metadata.and_then(|metadata| metadata.agent_id.as_deref());
        let Some(current) = session.last_model(agent) else {
            return;
        };

        if pick.target == *current {
            return;
        }

        let Some(category) = [Category::Capable, Category::Efficient]
            .into_iter()
            .find(|category| driver.models_for(category).contains(current))
        else {
            return;
        };
        let destination = &pick.target;
        // Use the original prompt for both estimates. We assume the tier and target
        // instructions and handoff note added later are small relative to the prompt.
        let bytes = prompt_bytes(&request.llm_request);
        let estimate = |target| {
            session
                .predict_cost(PredictionRequest::NextCall {
                    agent_id: agent,
                    target,
                    prompt_bytes: bytes,
                    method: PredictionMethod::CalibrationSamples,
                })
                .usage
        };
        let (Some(current_usage), Some(destination_usage)) =
            (estimate(current), estimate(destination))
        else {
            return;
        };
        let current_model = driver.provider_model(current);
        let destination_model = driver.provider_model(destination);
        let pricing = driver.pricing().unwrap_or(&self.bundled_pricing);
        let Some(cost) = pricing.compare_estimates(
            (current_model.as_str(), &current_usage),
            (destination_model.as_str(), &destination_usage),
        ) else {
            return;
        };
        // Stage owns the cutoff. Comparing dollar amounts handles free moves and
        // lets the rounding tolerance preserve equality at the boundary.
        let rounding = 4.0 * f64::EPSILON * cost.candidate_usd.max(cost.baseline_usd);
        let stay = cost.delta_usd - self.max_overhead * cost.candidate_usd > rounding;
        let decision = if stay { "cache_stay" } else { "keep_pick" };
        let evidence = serde_json::json!({
            "decision": decision,
            "current": current_model,
            "destination": destination_model,
            "stay": current_usage,
            "move": destination_usage,
            "cost": {
                "stay_usd": cost.baseline_usd,
                "switch_usd": cost.candidate_usd,
                "delta_usd": cost.delta_usd,
                "overhead": cost.relative_delta,
                "includes_output": cost.includes_output,
            },
            "max_overhead": self.max_overhead,
        });
        let session_id = session.session_id();
        let turn_id = metadata.and_then(|metadata| metadata.turn_id.as_deref());
        if stay {
            tracing::info!(session_id, agent_id = agent, turn_id, decision, cache = %evidence, "cache-aware check");
        } else {
            tracing::debug!(session_id, agent_id = agent, turn_id, cache = %evidence, "cache-aware check");
        }
        if !stay {
            return;
        }
        meter().u64_counter(DECISIONS_METRIC).build().add(
            1,
            &[
                KeyValue::new("decision", decision),
                KeyValue::new("target_name", current_model.to_string()),
            ],
        );
        pick.target = current.clone();
        pick.category = Some(category);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use switchyard_costs::session::SessionCall;
    use switchyard_protocol::{Metadata, ModelId, Usage, text_request};

    use super::*;
    use crate::core::algorithm::RuntimeModels;

    #[test]
    fn cost_veto_includes_output_and_allows_the_boundary() -> Result<()> {
        let pricing = Pricing::parse(
            br#"{"prices":[{"models":["weak","strong"],
            "input":1,"output":1,"cache_read":0,"cache_write":1}]}"#,
        )
        .map_err(|message| LibsyError::AlgorithmError { message })?;
        let (driver, _) = Driver::new(
            "cache_test",
            Arc::new(
                RuntimeModels::new(
                    [
                        (Category::Capable, vec![ModelId::from("strong")]),
                        (Category::Efficient, vec![ModelId::from("weak")]),
                    ]
                    .into(),
                )
                .with_pricing(Arc::new(pricing)),
            ),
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
                let mut call = SessionCall::new(switchyard_observability::ObservedCall {
                    outcome: switchyard_observability::ModelCallObservation {
                        selected_model: format!("provider/{target}").into(),
                        is_success: true,
                        duration: std::time::Duration::ZERO,
                        usage: Some(Usage {
                            input_tokens: Some(tokens - read),
                            output_tokens: if *target == "strong" { output } else { short },
                            cache: Usage::cache_details(Some(*read), None),
                            ..Default::default()
                        }),
                    },
                    request: Default::default(),
                    response: None,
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
            target_locked: false,
        };
        let cache = CacheAware::new(0.10)?;
        for (pick, prompt, reads, output, calls, expected) in [
            // A stay costs $0.001800. The move costs $0.002001, above the limit.
            (pick("strong"), 20_000, (18_700, 18_499), short, 9, "weak"),
            // A $0.002000 move adds exactly 10% of its bill.
            (pick("strong"), 20_000, (18_700, 18_500), short, 9, "strong"),
            // The same input with more destination output costs $0.002500.
            (pick("strong"), 20_000, (18_700, 18_500), long, 9, "weak"),
            // With missing output, the check compares $0.0013 with $0.0015.
            (pick("strong"), 20_000, (18_700, 18_500), None, 9, "weak"),
            // A better cache hit can make a move cheaper even with a longer prompt.
            (pick("strong"), 40_000, (18_700, 39_000), short, 9, "strong"),
            // After six calls the capable model has returned once, so its reuse is
            // unknown and the pick stands.
            (pick("strong"), 20_000, (19_000, 2_000), short, 6, "strong"),
            // The tenth call came from a model that the route no longer has, so the
            // pick stands.
            (pick("strong"), 20_000, (19_000, 2_000), short, 10, "strong"),
            // A move would save 85% of the prompt. The pick already stays on weak.
            (pick("weak"), 20_000, (2_000, 19_000), short, 9, "weak"),
        ] {
            let mut decided = pick.clone();
            cache.revise_pick(
                &session(prompt, reads, output, calls),
                &request,
                &driver,
                &mut decided,
            );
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
