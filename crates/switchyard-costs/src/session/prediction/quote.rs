// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Serialize;

use crate::Pricing;

use super::UsagePrediction;

/// Compares like-for-like catalog quotes for staying and switching.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct EstimatedCostComparison {
    /// Estimated bill for staying on the current target.
    pub stay_usd: f64,
    /// Estimated bill for switching to the destination.
    pub switch_usd: f64,
    /// Estimated switch bill minus the stay bill.
    pub delta_usd: f64,
    /// Signed difference as a share of the switch bill, when that bill is positive.
    pub overhead: Option<f64>,
    /// Whether both quotes include output tokens.
    pub includes_output: bool,
}

impl Pricing {
    /// Prices two usage predictions with each provider model's catalog rates.
    /// Uses input-only quotes if either predictor lacked an output estimate, so
    /// the difference always compares the same billing components.
    pub fn compare_estimates(
        &self,
        (current_model, current): (&str, &UsagePrediction),
        (destination_model, destination): (&str, &UsagePrediction),
    ) -> Option<EstimatedCostComparison> {
        let includes_output = current.output.is_some() && destination.output.is_some();
        let stay_usd = self
            .estimate(current_model, &current.usage(includes_output))?
            .usd;
        let switch_usd = self
            .estimate(destination_model, &destination.usage(includes_output))?
            .usd;
        let delta_usd = switch_usd - stay_usd;
        Some(EstimatedCostComparison {
            stay_usd,
            switch_usd,
            delta_usd,
            overhead: (switch_usd > 0.0).then(|| delta_usd / switch_usd),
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
        let usage = UsagePrediction {
            input: 1_000_000,
            uncached: 500_000,
            output: Some(1_000_000),
            cache_write: 0,
            cache_write_1h: 0,
            size_samples: 3,
            reuse_samples: 2,
        };
        let compare =
            |model, prediction| pricing.compare_estimates(("current", &usage), (model, prediction));
        let quote = compare("destination", &usage).unwrap();
        assert!(quote.includes_output);
        assert_eq!(
            (quote.stay_usd, quote.switch_usd, quote.delta_usd),
            (6.5, 3.5, -3.0)
        );
        assert_eq!(quote.overhead, Some(-3.0 / 3.5));

        let no_output = UsagePrediction {
            output: None,
            ..usage
        };
        let quote = compare("destination", &no_output).unwrap();
        assert!(!quote.includes_output);
        assert_eq!((quote.stay_usd, quote.switch_usd), (1.5, 0.5));
        assert_eq!(compare("free", &usage).unwrap().overhead, None);
        assert!(compare("unknown", &usage).is_none());
    }
}
