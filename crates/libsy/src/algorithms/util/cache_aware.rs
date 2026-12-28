// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Veto a switch that costs more than staying when its cache penalty is above a
//! limit. The penalty is the destination's estimated bill divided by the bill
//! for the current model's predicted tokens at the destination's rates.
//! Switchyard's cost API estimates each bill.

use opentelemetry::KeyValue;
use switchyard_costs::Pricing;
use switchyard_costs::session::{PredictionMethod, PredictionRequest, SessionState, prompt_bytes};
use switchyard_protocol::{Category, Request};

use super::target_pool::TargetPool;
use crate::core::algorithm::Driver;
use crate::core::classifier::Score;
use crate::observability::meter;
use crate::{LibsyError, Result};

/// Counts vetoes by decision and the provider model that keeps the agent.
const DECISIONS_METRIC: &str = "switchyard.cache_aware.decisions";

/// Keeps an agent on its current model when a switch costs too much.
pub(crate) struct CacheAware {
    /// Largest allowed cache penalty: the destination's predicted bill divided
    /// by the bill for the current model's predicted tokens at the
    /// destination's rates. A switch at the limit is allowed.
    max_penalty: f64,
    /// Used by library callers and hosts that supply no pricing override.
    bundled_pricing: Pricing,
}

impl CacheAware {
    pub(crate) fn new(max_penalty: f64) -> Result<Self> {
        Ok(Self {
            max_penalty,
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
        pool: Option<&TargetPool>,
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

        let (allowed, category) = if let Some(pool) = pool {
            (pool.contains(current), pool.category_for(current))
        } else {
            let category = [Category::Capable, Category::Efficient]
                .into_iter()
                .find(|category| driver.models_for(category).contains(current));
            (category.is_some(), category)
        };
        if !allowed {
            return;
        }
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
        // Price the current model's prediction at the destination's rates too.
        // The ratio of the two bills at those rates does not depend on the
        // price difference between the two models.
        let mut baseline_usage = current_usage.usage(cost.includes_output);
        let Some(same_usage_usd) = pricing
            .estimate(destination_model.as_str(), &baseline_usage)
            .or_else(|| {
                // The first estimate can return `None` here only when the current model's
                // prediction has one-hour cache writes and the destination's price entry
                // has no one-hour cache-write rate. With the one-hour count cleared, the
                // retry prices all of those writes at the destination's ordinary
                // cache-write rate.
                baseline_usage
                    .cache
                    .as_mut()?
                    .cache_creation_1h_input_tokens = None;
                pricing.estimate(destination_model.as_str(), &baseline_usage)
            })
            .map(|estimate| estimate.usd)
        else {
            return;
        };
        let cache_penalty = (same_usage_usd > 0.0).then(|| cost.candidate_usd / same_usage_usd);
        // Stage owns the cutoff. Comparing dollar amounts avoids division by zero
        // and lets the rounding tolerance preserve equality at the boundary.
        let allowed_usd = cost.baseline_usd.max(self.max_penalty * same_usage_usd);
        let stay = cost.candidate_usd - allowed_usd > 4.0 * f64::EPSILON * cost.candidate_usd;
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
                "same_usage_usd": same_usage_usd,
                "cache_penalty": cache_penalty,
                "includes_output": cost.includes_output,
            },
            "max_cache_penalty": self.max_penalty,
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
        pick.category = category;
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
    fn cost_veto_uses_the_cache_penalty_and_allows_a_move_at_the_limit() -> Result<()> {
        // `strong` costs `rate` times as much as `weak` for every kind of token.
        let driver = |rate: f64| -> Result<Driver> {
            let price = |model: &str, rate: f64| {
                serde_json::json!({"models": [model], "input": rate, "output": rate,
                    "cache_read": 0, "cache_write": rate})
            };
            // Only `weak` has a rate for one-hour cache writes.
            let mut weak = price("weak", 1.0);
            weak["cache_write_1h"] = 2.into();
            let prices = serde_json::json!({"prices": [weak, price("strong", rate)]});
            let pricing = Pricing::parse(prices.to_string().as_bytes())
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
            Ok(driver)
        };
        let request = Request {
            llm_request: text_request(None, "fix the build"),
            ..Default::default()
        };
        // Every recorded prompt has the size of this request.
        let bytes = prompt_bytes(&request.llm_request);
        // The routing history: the efficient model read `stayed` of its 20,000 prompt
        // tokens each time it kept the agent. Each return to the capable model read
        // `returned` of the `prompt` tokens that the capable model counts.
        // On each of its calls, the efficient model also wrote `hour` of its prompt
        // tokens to a one-hour cache.
        let short = Some(500);
        let long = Some(1_000);
        let session = |prompt: u64, (stayed, returned): (u64, u64), hour, output, calls: usize| {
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
                let written: u64 = if *target == "weak" { hour } else { 0 };
                let mut cache = Usage::cache_details(Some(*read), Some(written));
                cache.as_mut().unwrap().cache_creation_1h_input_tokens = Some(written);
                let mut call = SessionCall::new(switchyard_observability::ObservedCall {
                    outcome: switchyard_observability::ModelCallObservation {
                        logical_call_id: None,
                        selected_model: format!("provider/{target}").into(),
                        is_success: true,
                        duration: std::time::Duration::ZERO,
                        usage: Some(Usage {
                            input_tokens: Some(tokens - read - written),
                            output_tokens: if *target == "strong" { output } else { short },
                            cache,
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
        let cache = CacheAware::new(1.25)?;
        let (weak, strong) = ("weak", "strong");
        for (rate, target, prompt, reads, hour, output, calls, expected) in [
            // A stay costs $0.001800. The move costs $0.002251, above 1.25 times that.
            (1.0, strong, 20_000, (18_700, 18_249), 0, short, 9, weak),
            // A $0.002250 move costs exactly 1.25 times as much as the stay and goes through.
            (1.0, strong, 20_000, (18_700, 18_250), 0, short, 9, strong),
            // The penalty divides two bills that both use the destination's rates, so
            // a destination with rates 100 times higher gets the same two decisions.
            (100.0, strong, 20_000, (18_700, 18_249), 0, short, 9, weak),
            (100.0, strong, 20_000, (18_700, 18_250), 0, short, 9, strong),
            // When `strong`'s rates are a hundredth of `weak`'s, the move costs less
            // than the stay and goes through.
            (0.01, strong, 20_000, (18_700, 18_249), 0, short, 9, strong),
            // `weak` writes 100 of its uncached tokens to a one-hour cache, and `strong`
            // has no one-hour write rate. At `strong`'s ordinary write rate the stay's
            // tokens still cost $0.001800, so the $0.002251 move is above the limit.
            (1.0, strong, 20_000, (18_700, 18_249), 100, short, 9, weak),
            // The same input with more destination output costs $0.002750.
            (1.0, strong, 20_000, (18_700, 18_250), 0, long, 9, weak),
            // With missing output, the check compares $0.00130 with $0.00175.
            (1.0, strong, 20_000, (18_700, 18_250), 0, None, 9, weak),
            // With missing output and every prompt token read from its cache, the
            // stay is free. Its tokens are also free at the destination's rates, so
            // any charge for the move is above the limit.
            (1.0, strong, 20_000, (20_000, 19_999), 0, None, 9, weak),
            // A better cache hit can make a move cheaper even with a longer prompt.
            (1.0, strong, 40_000, (18_700, 39_000), 0, short, 9, strong),
            // After six calls the capable model has returned once, so its reuse is
            // unknown and the pick stands.
            (1.0, strong, 20_000, (19_000, 2_000), 0, short, 6, strong),
            // The tenth call came from a model that the route no longer has, so the
            // pick stands.
            (1.0, strong, 20_000, (19_000, 2_000), 0, short, 10, strong),
            // A move would save 85% of the prompt. The pick already stays on weak.
            (1.0, weak, 20_000, (2_000, 19_000), 0, short, 9, weak),
        ] {
            let mut decided = pick(target);
            cache.revise_pick(
                &session(prompt, reads, hour, output, calls),
                &request,
                &driver(rate)?,
                None,
                &mut decided,
            );
            assert_eq!(
                decided.target.as_str(),
                expected,
                "rate {rate} {target} {reads:?} {hour} {output:?} {calls}"
            );
            if decided.target.as_str() != target {
                assert_eq!(decided.category, Some(Category::Efficient));
            }
        }
        Ok(())
    }
}
