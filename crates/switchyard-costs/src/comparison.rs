// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::Pricing;
use crate::session::UsagePrediction;

/// Compares two estimates with the same billing components.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct EstimatedCostComparison {
    /// Estimated baseline bill.
    pub baseline_usd: f64,
    /// Estimated candidate bill.
    pub candidate_usd: f64,
    /// Candidate bill minus the baseline bill.
    pub delta_usd: f64,
    /// Signed difference as a share of the candidate bill, when it is positive.
    pub relative_delta: Option<f64>,
    /// Whether both quotes include output tokens.
    pub includes_output: bool,
}

impl Pricing {
    /// Prices two usage predictions with each provider model's catalog rates.
    /// Uses input-only quotes if either predictor lacked an output estimate, so
    /// the difference always compares the same billing components.
    pub fn compare_estimates(
        &self,
        (baseline_model, baseline): (&str, &UsagePrediction),
        (candidate_model, candidate): (&str, &UsagePrediction),
    ) -> Option<EstimatedCostComparison> {
        let includes_output = baseline.output.is_some() && candidate.output.is_some();
        let baseline_usd = self
            .estimate(baseline_model, &baseline.usage(includes_output))?
            .usd;
        let candidate_usd = self
            .estimate(candidate_model, &candidate.usage(includes_output))?
            .usd;
        let delta_usd = candidate_usd - baseline_usd;
        Some(EstimatedCostComparison {
            baseline_usd,
            candidate_usd,
            delta_usd,
            relative_delta: (candidate_usd > 0.0).then(|| delta_usd / candidate_usd),
            includes_output,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_keep_the_same_basis_for_both_candidates() {
        let pricing = Pricing::parse(
            br#"{"prices":[
            {"models":["current"],"input":2,"output":5,"cache_read":1,"cache_write":2},
            {"models":["destination"],"input":1,"output":3,"cache_read":0,"cache_write":1},
            {"models":["free"],"input":0,"output":0,"cache_read":0,"cache_write":0}
        ]}"#,
        )
        .unwrap();
        let tokens = serde_json::json!({
            "input": 1_000_000,
            "uncached": 500_000,
            "output": 1_000_000,
            "cache_write": 0,
            "cache_write_1h": 0,
        });
        let usage: UsagePrediction = serde_json::from_value(tokens.clone()).unwrap();
        assert_eq!(serde_json::to_value(usage).unwrap(), tokens);
        let compare =
            |model, prediction| pricing.compare_estimates(("current", &usage), (model, prediction));
        let quote = compare("destination", &usage).unwrap();
        assert!(quote.includes_output);
        assert_eq!(
            (quote.baseline_usd, quote.candidate_usd, quote.delta_usd),
            (6.5, 3.5, -3.0)
        );
        assert_eq!(quote.relative_delta, Some(-3.0 / 3.5));

        let mut no_output = usage;
        no_output.output = None;
        let quote = compare("destination", &no_output).unwrap();
        assert!(!quote.includes_output);
        assert_eq!((quote.baseline_usd, quote.candidate_usd), (1.5, 0.5));
        assert_eq!(compare("free", &usage).unwrap().relative_delta, None);
        assert!(compare("unknown", &usage).is_none());
    }
}
