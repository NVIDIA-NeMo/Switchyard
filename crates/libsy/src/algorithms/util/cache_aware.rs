// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache-aware routing: a post-processor that may change a route's pick when a
//! move would cost or save enough prefill on the agent's next call.
//!
//! The prefill of a call is the prompt tokens that a model cannot read from its
//! cache and has to process again. When a route moves an agent to a model that
//! holds little of the conversation, that model processes most of a long prompt
//! again. Stage adds [`CacheAware`] to its route when `cache_aware` is set. It
//! runs after the route's classifiers have picked a model, and it works on any
//! route whose targets form a capable tier and an efficient tier.
//!
//! # The rule
//!
//! Let the route choose the model. For a discretionary pick, change it only when
//! the predicted prefill difference exceeds 10% of the destination model's
//! prompt. The threshold scales with the request, so the route sets none.
//! [`CacheAware::process`] runs these lines in order, and each line appears there
//! as a comment above the code that does it:
//!
//! ```text
//! pick, reason = Stage.pick(request)
//! current = last model that served this agent in this session
//!
//! if no eligible current model, or Stage triggered a hard override or hold:
//!     return pick
//!
//! if pick != current:
//!     destination = pick
//! else if Stage used its default and the other tier is eligible:
//!     destination = the other tier
//! else:
//!     return pick
//!
//! stay = predict_prefill(current)       # predicted total input and uncached input
//! move = predict_prefill(destination)
//!
//! if either estimate is missing or move.input == 0:
//!     return pick
//!
//! overhead = (move.uncached - stay.uncached) / move.input
//!
//! if pick != current and overhead > 10%:
//!     return current                    # Switching costs too much extra prefill.
//!
//! if pick == current and overhead < -10%:
//!     return destination                # Switching saves enough prefill.
//!
//! return pick                           # Includes a tie at exactly 10%.
//! ```
//!
//! # Where each part lives
//!
//! - `reason` is [`Score::commitment`], which every classifier sets, not
//!   only Stage. [`Commitment::Forced`] covers Stage's hard overrides and holds,
//!   and also affinity and sub-agent overrides. [`Commitment::Chosen`] covers a
//!   score or a judge's verdict. [`Commitment::Fallback`] covers the picker's
//!   default, and also the default category of other routes. Only a fallback
//!   pick can move the agent off the current model.
//! - The session's completed calls are in [`State::session`]. The host reports
//!   the model call that answered each request, and `FallThrough` appends it there.
//! - The cost API in `switchyard-costs` (`session/cache.rs`) does all the
//!   measuring. `SessionState::last_model` finds `current`, and
//!   `SessionState::compare_prefill` runs both `predict_prefill` lines, returns
//!   `None` when either estimate is missing or `move.input == 0`, and computes
//!   `overhead`. Its module documentation explains each prediction step.
//! - This file holds only the parts that the cost API leaves to the router: which
//!   targets form each tier, which picks may change, and the 10% threshold.
//!
//! The check sizes both calls from the request that the route picked for. A
//! target's own `system_prompt`, a tier prompt and a classifier's note are added
//! to the request after this check, so the prediction leaves them out.

use opentelemetry::KeyValue;
use switchyard_costs::session::prompt_bytes;
use switchyard_protocol::{Category, Request};

use crate::Result;
use crate::core::algorithm::Driver;
use crate::core::classifier::{Commitment, Score};
use crate::core::processor::PostProcessor;
use crate::core::state::State;
use crate::observability::meter;

/// The 10% of the rule: the pick changes only when a move changes the prefill by
/// more than this share of the destination's prompt.
const PREFILL_OVERHEAD: f64 = 0.10;

/// Counts the picks that the check changed, by decision and by the provider model
/// of the new target.
const DECISIONS_METRIC: &str = "switchyard.cache_aware.decisions";

/// Keeps an agent on the model that has its conversation cached when a move adds
/// too much prefill, and moves the agent off a fallback pick when a move saves
/// enough. The module documentation gives the rule.
pub(crate) struct CacheAware;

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
        // pick, reason = Stage.pick(request)
        // `reason` decides which picks may change: a forced pick never does, a chosen
        // pick may only keep the agent where it is, and a default may also move it.
        let by_default = match pick.commitment {
            Commitment::Forced => return Ok(()),
            Commitment::Chosen => false,
            Commitment::Fallback => true,
        };

        // current = last model that served this agent in this session
        // The cost API reads it from the session's completed calls. A route that
        // records no calls has no session history.
        let Some(session) = state.session.as_ref() else {
            return Ok(());
        };
        let metadata = request.metadata.as_ref();
        let agent = metadata.and_then(|metadata| metadata.agent_id.as_deref());
        let Some(served) = session.last_model(agent) else {
            return Ok(());
        };

        // if no eligible current model: return pick
        // An eligible current model is still a target of this route. Its tier tells
        // which tier is the other one.
        let Some((tier, current)) = [Category::Capable, Category::Efficient]
            .into_iter()
            .find_map(|tier| {
                let current = driver.models_for(&tier).iter().find(|t| *t == served)?;
                Some((tier, current))
            })
        else {
            return Ok(());
        };
        let other_tier = match tier {
            Category::Capable => Category::Efficient,
            _ => Category::Capable,
        };
        let other = driver.first_model_for(&other_tier).ok();

        // if pick != current: destination = pick
        // else if Stage used its default and the other tier is eligible:
        //     destination = the other tier
        // else: return pick
        let moves = pick.target != *current;
        let destination = if moves {
            &pick.target
        } else if by_default && let Some(other) = other {
            other
        } else {
            return Ok(());
        };

        // stay = predict_prefill(current); move = predict_prefill(destination)
        // if either estimate is missing or move.input == 0: return pick
        // overhead = (move.uncached - stay.uncached) / move.input
        // The cost API runs all three lines. Each model gets the reasoning effort
        // that the request would reach it with.
        let bytes = prompt_bytes(&request.llm_request);
        let effort = |target| driver.effort(target, &request.llm_request);
        let Some(comparison) = session.compare_prefill(
            agent,
            bytes,
            (current, effort(current)),
            (destination, effort(destination)),
        ) else {
            return Ok(());
        };
        let overhead = comparison.overhead;

        let change = if moves && overhead > PREFILL_OVERHEAD {
            // if pick != current and overhead > 10%: return current
            // Switching costs too much extra prefill.
            Some((tier, current, "cache_stay"))
        } else if !moves && overhead < -PREFILL_OVERHEAD {
            // if pick == current and overhead < -10%: return destination
            // Switching saves enough prefill. `destination` is `other` here.
            other.map(|other| (other_tier, other, "cache_switch"))
        } else {
            // return pick, which includes a tie at exactly 10%.
            None
        };

        // The decision's evidence and log carry both predictions under the names
        // of the rule, `stay` and `move`.
        let decision = change
            .as_ref()
            .map_or("keep_pick", |(_, _, decision)| *decision);
        let evidence = serde_json::json!({
            "decision": decision,
            "current": driver.provider_model(current),
            "destination": driver.provider_model(destination),
            "stay": comparison.current,
            "move": comparison.destination,
            "overhead": overhead,
        });
        let session_id = session.session_id();
        if change.is_some() {
            tracing::info!(session_id, agent_id = agent, decision, cache = %evidence, "cache-aware check");
        } else {
            tracing::debug!(session_id, agent_id = agent, cache = %evidence, "cache-aware check");
        }
        driver.add_evidence("cache", evidence);
        let Some((category, target, decision)) = change else {
            return Ok(());
        };
        meter().u64_counter(DECISIONS_METRIC).build().add(
            1,
            &[
                KeyValue::new("decision", decision),
                KeyValue::new("target_name", driver.provider_model(target).to_string()),
            ],
        );
        pick.target = target.clone();
        pick.category = Some(category);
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

    /// The agent is on the efficient model. The check keeps the agent there when a
    /// move to the capable model adds more than a tenth of the capable model's prompt
    /// as prefill, and moves it off a fallback pick when a move saves more than a
    /// tenth. Most cases give each model a 20,000-token prompt, so a tenth is 2,000.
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
        let session = |prompt: u64, (stayed, returned): (u64, u64), calls: usize| {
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
                        output_tokens: Some(500),
                        cache: Usage::cache_details(Some(*read), None),
                        ..Default::default()
                    }),
                });
                call.request_metadata = Some(Metadata::default());
                call.response_metadata = Some(Metadata {
                    served_model: Some((*target).into()),
                    ..Default::default()
                });
                call.record_sent_request(bytes, None);
                session.append_call(call).unwrap();
            }
            session
        };
        let pick = |target: &str, commitment| Score {
            target: target.into(),
            confidence: 0.6,
            category: None,
            commitment,
        };
        for (pick, prompt, reads, calls, expected) in [
            // A stay leaves 1,000 tokens uncached and the move leaves 3,001.
            (
                pick("strong", Commitment::Chosen),
                20_000,
                (19_000, 16_999),
                9,
                "weak",
            ),
            // The move adds exactly a tenth, so the pick stands.
            (
                pick("strong", Commitment::Chosen),
                20_000,
                (19_000, 17_000),
                9,
                "strong",
            ),
            // The share is of the capable model's prompt, which has 40,000 tokens
            // here: the move adds 3,000, which is 7.5%.
            (
                pick("strong", Commitment::Chosen),
                40_000,
                (19_000, 36_000),
                9,
                "strong",
            ),
            // A forced pick moves the agent whatever it adds.
            (
                pick("strong", Commitment::Forced),
                20_000,
                (19_000, 2_000),
                9,
                "strong",
            ),
            // After six calls the capable model has returned once, so its reuse is
            // unknown and the pick stands.
            (
                pick("strong", Commitment::Chosen),
                20_000,
                (19_000, 2_000),
                6,
                "strong",
            ),
            // The tenth call came from a model that the route no longer has, so the
            // pick stands.
            (
                pick("strong", Commitment::Chosen),
                20_000,
                (19_000, 2_000),
                10,
                "strong",
            ),
            // A move to the capable model would save 85% of the prompt. A chosen pick
            // that keeps the agent stands.
            (
                pick("weak", Commitment::Chosen),
                20_000,
                (2_000, 19_000),
                9,
                "weak",
            ),
            // The check moves the agent off a fallback pick that keeps it.
            (
                pick("weak", Commitment::Fallback),
                20_000,
                (2_000, 19_000),
                9,
                "strong",
            ),
            // A move that saves exactly a tenth leaves the fallback pick alone.
            (
                pick("weak", Commitment::Fallback),
                20_000,
                (17_000, 19_000),
                9,
                "weak",
            ),
        ] {
            let mut state = State {
                session: Some(session(prompt, reads, calls)),
                ..Default::default()
            };
            let mut decided = pick.clone();
            CacheAware.process(&mut state, &request, &driver, &mut decided)?;
            assert_eq!(
                decided.target.as_str(),
                expected,
                "{pick:?} {reads:?} {calls}"
            );
            if decided.target != pick.target {
                let tier = if expected == "weak" {
                    Category::Efficient
                } else {
                    Category::Capable
                };
                assert_eq!(decided.category, Some(tier));
            }
        }
        Ok(())
    }
}
