// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet, VecDeque};

use switchyard_costs::Pricing;
use switchyard_protocol::{ModelId, Usage};

const RECENT_TURNS: usize = 8;

/// Per-agent input usage observed inside one Stage session.
#[derive(Clone, Debug, Default)]
pub struct StageCacheHistory(HashMap<String, AgentHistory>);

#[derive(Clone, Debug, Default)]
struct AgentHistory {
    served: Option<ModelId>,
    deferred_first: HashSet<ModelId>,
    models: HashMap<ModelId, VecDeque<InputTokens>>,
}

#[derive(Clone, Copy, Debug)]
struct InputTokens {
    total: u64,
    cached: u64,
    continued: bool,
}

pub(crate) struct DollarSavings {
    pub usd: f64,
    pub first_use: bool,
    pub defer: bool,
}

impl InputTokens {
    fn from_usage(usage: &Usage, continued: bool) -> Option<Self> {
        let cached = usage.cached_input_tokens()?;
        let total = usage
            .input_tokens?
            .checked_add(cached)?
            .checked_add(usage.cache_creation_input_tokens().unwrap_or(0))?;
        (total > 0).then_some(Self {
            total,
            cached,
            continued,
        })
    }
}

impl StageCacheHistory {
    pub(crate) fn record(&mut self, agent: Option<&str>, model: &ModelId, usage: Option<&Usage>) {
        let history = self
            .0
            .entry(agent.unwrap_or_default().to_owned())
            .or_default();
        let continued = history.served.as_ref() == Some(model);
        history.served = Some(model.clone());
        history.deferred_first.remove(model);
        if let Some(tokens) = usage.and_then(|usage| InputTokens::from_usage(usage, continued)) {
            let window = history.models.entry(model.clone()).or_default();
            if window.len() == RECENT_TURNS {
                window.pop_front();
            }
            window.push_back(tokens);
        } else {
            history.models.entry(model.clone()).or_default().clear();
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
        if history.served.as_ref() != Some(stay) || stay == switch {
            return None;
        }
        let stay_cost = history.unit_cost(stay, true, pricing)?;
        let switch_cost = history.unit_cost(switch, false, pricing)?;
        (switch_cost > stay_cost).then(|| (switch_cost - stay_cost) / switch_cost)
    }

    /// Prices the previous completed prompt at each model's expected input rate.
    pub(crate) fn dollar_savings(
        &mut self,
        agent: Option<&str>,
        stay: &ModelId,
        switch: &ModelId,
        pricing: &Pricing,
        minimum: f64,
    ) -> Option<DollarSavings> {
        let history = self.0.get_mut(agent.unwrap_or_default())?;
        if history.served.as_ref() != Some(stay) || stay == switch {
            return None;
        }
        let tokens = history.models.get(stay)?.back()?.total;
        let stay_cost = history.unit_cost(stay, true, pricing)?;
        let first_use = !history.models.contains_key(switch);
        let switch_cost = if first_use {
            pricing.estimate_input_cost(switch.as_str(), 1, 0)?
        } else {
            history.unit_cost(switch, false, pricing)?
        };
        let savings = ((switch_cost - stay_cost) * tokens as f64).max(0.0);
        let defer = savings > 0.0
            && savings >= minimum
            && (!first_use || history.deferred_first.insert(switch.clone()));
        Some(DollarSavings {
            usd: savings,
            first_use,
            defer,
        })
    }
}

impl AgentHistory {
    fn unit_cost(&self, model: &ModelId, stay: bool, pricing: &Pricing) -> Option<f64> {
        let window = self.models.get(model)?;
        let continuations_only = stay && window.iter().filter(|turn| turn.continued).count() >= 2;
        let (total, cached) = window
            .iter()
            .filter(|turn| !continuations_only || turn.continued)
            .try_fold((0_u64, 0_u64), |(total, cached), turn| {
                Some((
                    total.checked_add(turn.total)?,
                    cached.checked_add(turn.cached)?,
                ))
            })?;
        if total == 0 {
            return None;
        }
        Some(pricing.estimate_input_cost(model.as_str(), total, cached)? / total as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stay_uses_two_recent_continuations_and_return_uses_the_full_window() {
        let a = ModelId::from("a");
        let b = ModelId::from("b");
        let prices = Pricing::parse(br#"{"prices":[{"models":["a","b"],"input":1,"cache_read":0,"output":1,"cache_write":1}]}"#).unwrap();
        let mut history = StageCacheHistory::default();
        let record = |history: &mut StageCacheHistory, model: &ModelId, regular, cached| {
            history.record(
                None,
                model,
                Some(&Usage {
                    input_tokens: Some(regular),
                    cache: Usage::cache_details(Some(cached), None),
                    ..Default::default()
                }),
            );
        };
        let saved =
            |history: &StageCacheHistory| history.fraction_saved(None, &a, &b, &prices).unwrap();
        record(&mut history, &b, 100, 0);
        record(&mut history, &b, 0, 100);
        record(&mut history, &b, 0, 100);
        record(&mut history, &a, 60, 40);
        record(&mut history, &a, 0, 100);
        assert!((saved(&history) - 0.1).abs() < 1e-10);

        record(&mut history, &a, 60, 140);
        assert!((saved(&history) - 0.4).abs() < 1e-10);
        record(&mut history, &b, 100, 0);
        record(&mut history, &a, 100, 0);
        assert!((saved(&history) - 0.6).abs() < 1e-10);

        for _ in 0..RECENT_TURNS {
            record(&mut history, &b, 100, 0);
            record(&mut history, &a, 50, 50);
        }
        assert!((saved(&history) - 0.5).abs() < 1e-10);
        history.record(None, &a, None);
        assert!(history.fraction_saved(None, &a, &b, &prices).is_none());
    }

    #[test]
    fn dollar_rule_prices_last_completed_prompt_and_distinguishes_missing_from_cold() {
        let a = ModelId::from("a");
        let b = ModelId::from("b");
        let rates = Pricing::parse(br#"{"prices":[{"models":["a","b"],"input":10,"cache_read":0,"cache_write":20,"output":50}]}"#).unwrap();
        let usage = |uncached, cached, writes| Usage {
            input_tokens: Some(uncached),
            cache: Usage::cache_details(Some(cached), Some(writes)),
            ..Usage::default()
        };
        let mut history = StageCacheHistory::default();
        history.record(None, &a, Some(&usage(1_000, 0, 0)));
        history.record(None, &a, Some(&usage(1_000, 20_000, 4_000)));
        let quote = history.dollar_savings(None, &a, &b, &rates, 1.0).unwrap();
        let expected = 25_000.0 * (20_000.0 / 26_000.0) * 10.0 / 1_000_000.0;
        assert!((quote.usd - expected).abs() < 1e-12);
        assert!(quote.first_use && !quote.defer);
        assert!(
            history
                .dollar_savings(Some("other"), &a, &b, &rates, 0.0)
                .is_none()
        );
        assert!(
            history
                .dollar_savings(None, &a, &b, &Pricing::default(), 0.0)
                .is_none()
        );
        assert!(
            history
                .dollar_savings(None, &a, &b, &rates, 0.1)
                .unwrap()
                .defer
        );
        assert!(
            !history
                .dollar_savings(None, &a, &b, &rates, 0.1)
                .unwrap()
                .defer
        );
        history.record(None, &b, None);
        history.record(None, &a, Some(&usage(1_000, 20_000, 4_000)));
        assert!(history.dollar_savings(None, &a, &b, &rates, 0.1).is_none());
        history.record(None, &b, Some(&usage(0, 25_000, 0)));
        history.record(None, &a, Some(&usage(1_000, 20_000, 4_000)));
        let quote = history.dollar_savings(None, &a, &b, &rates, 0.0).unwrap();
        assert!(!quote.first_use && !quote.defer);
        assert_eq!(quote.usd, 0.0);
    }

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
