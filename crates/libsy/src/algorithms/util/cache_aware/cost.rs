// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Serialize;
use switchyard_costs::Pricing;
use switchyard_costs::session::UsagePrediction;

/// Compares like-for-like catalog quotes for staying and switching.
#[derive(Serialize)]
pub(super) struct SwitchCost {
    stay_usd: f64,
    switch_usd: f64,
    delta_usd: f64,
    /// Undefined when the proposed target is free.
    overhead: Option<f64>,
    includes_output: bool,
}

impl SwitchCost {
    pub(super) fn quote(
        pricing: &Pricing,
        current: (&str, &UsagePrediction),
        destination: (&str, &UsagePrediction),
    ) -> Option<Self> {
        // If either reply size is unknown, compare input cost on both targets.
        let includes_output = current.1.output.is_some() && destination.1.output.is_some();
        let stay_usd = pricing
            .estimate(current.0, &current.1.usage(includes_output))?
            .usd;
        let switch_usd = pricing
            .estimate(destination.0, &destination.1.usage(includes_output))?
            .usd;
        let delta_usd = switch_usd - stay_usd;
        let overhead = if switch_usd > 0.0 {
            Some(delta_usd / switch_usd)
        } else {
            None
        };
        Some(Self {
            stay_usd,
            switch_usd,
            delta_usd,
            overhead,
            includes_output,
        })
    }

    pub(super) fn exceeds(&self, limit: f64) -> bool {
        // Comparing USD avoids division by zero. Allow equality to within
        // rounding error from pricing the two token counts.
        let rounding = 4.0 * f64::EPSILON * self.switch_usd.max(self.stay_usd);
        self.delta_usd - limit * self.switch_usd > rounding
    }
}
