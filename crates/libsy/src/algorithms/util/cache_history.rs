// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, VecDeque};

use switchyard_costs::Pricing;
use switchyard_protocol::{ModelId, Usage};

const RECENT_TURNS: usize = 8;

/// Per-agent input usage observed inside one Stage session.
#[derive(Clone, Debug, Default)]
pub struct StageCacheHistory(HashMap<String, AgentHistory>);

#[derive(Clone, Debug, Default)]
struct AgentHistory {
    served: ModelId,
    models: HashMap<ModelId, VecDeque<InputTokens>>,
}

#[derive(Clone, Copy, Debug, Default)]
struct InputTokens {
    total: u64,
    cached: u64,
}

impl InputTokens {
    fn from_usage(usage: &Usage) -> Option<Self> {
        let cached = usage.cached_input_tokens()?;
        let total = usage
            .input_tokens?
            .checked_add(cached)?
            .checked_add(usage.cache_creation_input_tokens().unwrap_or(0))?;
        (total > 0).then_some(Self { total, cached })
    }
}

impl StageCacheHistory {
    pub(crate) fn record(&mut self, agent: Option<&str>, model: &ModelId, usage: Option<&Usage>) {
        let history = self
            .0
            .entry(agent.unwrap_or_default().to_owned())
            .or_default();
        history.served.clone_from(model);
        if let Some(tokens) = usage.and_then(InputTokens::from_usage) {
            let window = history.models.entry(model.clone()).or_default();
            if window.len() == RECENT_TURNS {
                window.pop_front();
            }
            window.push_back(tokens);
        } else {
            history.models.remove(model);
        }
    }

    /// Compares both models for the same next prompt, so its token count cancels.
    pub(crate) fn fraction_saved(
        &self,
        agent: Option<&str>,
        stay: &ModelId,
        switch: &ModelId,
        pricing: &Pricing,
    ) -> Option<f64> {
        let history = self.0.get(agent.unwrap_or_default())?;
        if history.served != *stay || stay == switch {
            return None;
        }
        let unit_cost = |model: &ModelId| {
            let tokens = history.models.get(model)?.iter().try_fold(
                InputTokens::default(),
                |sum, turn| {
                    Some(InputTokens {
                        total: sum.total.checked_add(turn.total)?,
                        cached: sum.cached.checked_add(turn.cached)?,
                    })
                },
            )?;
            Some(
                pricing.estimate_input_cost(model.as_str(), tokens.total, tokens.cached)?
                    / tokens.total as f64,
            )
        };
        let stay_cost = unit_cost(stay)?;
        let switch_cost = unit_cost(switch)?;
        (switch_cost > stay_cost).then(|| (switch_cost - stay_cost) / switch_cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prices_recent_input_per_model_and_agent_and_requires_reported_usage() {
        let a = ModelId::from("a");
        let b = ModelId::from("b");
        let prices = Pricing::parse(br#"{"prices":[{"models":["a","b"],"input":10,"cache_read":0,"output":50,"cache_write":20}]}"#).unwrap();
        let mut history = StageCacheHistory::default();
        let usage = |input, cached, writes| Usage {
            input_tokens: Some(input),
            cache: Usage::cache_details(cached, writes),
            ..Usage::default()
        };
        // Both models must have observations, and a reported zero is usable.
        history.record(None, &b, Some(&usage(500, Some(0), None)));
        assert!(history.fraction_saved(None, &b, &a, &prices).is_none());
        history.record(None, &a, Some(&usage(0, Some(200), Some(100))));
        history.record(None, &a, Some(&usage(100, Some(0), None)));
        let saved = history.fraction_saved(None, &a, &b, &prices).unwrap();
        assert!((saved - 0.5).abs() < 1e-10);
        assert!(
            history
                .fraction_saved(Some("child"), &a, &b, &prices)
                .is_none()
        );
        assert!(history.fraction_saved(None, &b, &a, &prices).is_none());
        assert!(
            history
                .fraction_saved(None, &a, &b, &Pricing::default())
                .is_none()
        );

        for _ in 0..RECENT_TURNS {
            history.record(None, &a, Some(&usage(2, Some(0), None)));
        }
        assert!(history.fraction_saved(None, &a, &b, &prices).is_none());
        history.record(None, &a, Some(&usage(0, Some(1_000), None)));
        assert!(history.fraction_saved(None, &a, &b, &prices).is_some());
        history.record(None, &b, Some(&usage(10, None, None)));
        history.record(None, &a, Some(&usage(0, Some(1_000), None)));
        assert!(history.fraction_saved(None, &a, &b, &prices).is_none());
    }
}
