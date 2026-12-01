// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache reuse estimates from completed calls, separated by agent and model.

use std::collections::VecDeque;

use super::{ModelId, SessionCall, SessionState, Usage};

const RECENT_CALLS: usize = 8;

fn agent_calls<'a, 'b>(
    session: &'a SessionState,
    agent: Option<&'b str>,
) -> impl DoubleEndedIterator<Item = &'a SessionCall> + use<'a, 'b> {
    session.calls().iter().filter(move |call| {
        call.request_metadata
            .as_ref()
            .and_then(|m| m.agent_id.as_deref())
            .unwrap_or_default()
            == agent.unwrap_or_default()
    })
}

fn input_tokens(usage: &Usage) -> Option<(u64, u64)> {
    let cached = usage.cached_input_tokens()?;
    let total = usage
        .input_tokens?
        .checked_add(cached)?
        .checked_add(usage.cache_creation_input_tokens().unwrap_or(0))?;
    (total > 0).then_some((total, cached))
}

impl SessionState {
    /// Last serving model for this agent. `None` identifies the root agent.
    pub fn last_model(&self, agent: Option<&str>) -> Option<&ModelId> {
        Some(&agent_calls(self, agent).next_back()?.outcome.selected_model)
    }

    /// Estimate cache reads for a next prompt containing `total` input tokens.
    ///
    /// Uses up to eight recent calls to this model and agent. For the last serving
    /// model, two or more consecutive-call observations take precedence. The
    /// estimate is a token-weighted cache fraction scaled to the supplied prompt
    /// size. It can be fractional. Missing cache usage invalidates earlier evidence
    /// for that model. Cache expiry and changes to prompt content are not modeled.
    pub fn estimated_cached_input_tokens(
        &self,
        agent: Option<&str>,
        model: &ModelId,
        total: u64,
    ) -> Option<f64> {
        let (observed, cached) = self.input_history(agent, model)?;
        Some(total as f64 * (cached as f64 / observed as f64))
    }

    /// Estimate next-call input cost in USD using this session's pricing.
    /// Cache reads pay the read rate; remaining tokens pay the input rate.
    /// Missing observations or model rates leave the estimate unknown.
    pub fn estimated_input_cost(
        &self,
        agent: Option<&str>,
        model: &ModelId,
        total: u64,
    ) -> Option<f64> {
        let (observed, cached) = self.input_history(agent, model)?;
        Some(
            self.pricing
                .estimate_input_cost(model.as_str(), observed, cached)?
                / observed as f64
                * total as f64,
        )
    }

    fn input_history(&self, agent: Option<&str>, model: &ModelId) -> Option<(u64, u64)> {
        let mut window = VecDeque::new();
        let mut previous = None;
        for call in agent_calls(self, agent) {
            let outcome = &call.outcome;
            let continued = previous == Some(&outcome.selected_model);
            previous = Some(&outcome.selected_model);
            if &outcome.selected_model != model {
                continue;
            }
            if let Some(tokens) = outcome
                .usage
                .as_ref()
                .and_then(input_tokens)
                .filter(|_| outcome.is_success)
            {
                if window.len() == RECENT_CALLS {
                    window.pop_front();
                }
                window.push_back((tokens, continued));
            } else {
                window.clear();
            }
        }
        if window.is_empty() {
            return None;
        }
        let continuations_only = previous == Some(model)
            && window.iter().filter(|(_, continued)| *continued).count() >= 2;
        window
            .iter()
            .filter(|(_, continued)| !continuations_only || *continued)
            .try_fold((0_u64, 0_u64), |(total, cached), ((input, read), _)| {
                Some((total.checked_add(*input)?, cached.checked_add(*read)?))
            })
    }
}
