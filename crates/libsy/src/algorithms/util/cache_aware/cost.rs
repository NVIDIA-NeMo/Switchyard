// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Serialize;
use switchyard_costs::Pricing;
use switchyard_costs::session::UsagePrediction;

/// Holds the estimated bills for a stay, for a switch, and for the current
/// model's predicted tokens at the destination's rates.
#[derive(Serialize)]
pub(super) struct SwitchCost {
    stay_usd: f64,
    switch_usd: f64,
    /// Cost of the current model's predicted tokens at the destination's rates.
    same_usage_usd: f64,
    /// `switch_usd / same_usage_usd`. `None`, logged as `null`, when `same_usage_usd` is zero.
    cache_penalty: Option<f64>,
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
        let mut current_usage = current.1.usage(includes_output);
        let stay_usd = pricing.estimate(current.0, &current_usage)?.usd;
        let switch_usd = pricing
            .estimate(destination.0, &destination.1.usage(includes_output))?
            .usd;
        // Price the current model's prediction at the destination's rates too.
        // The ratio of the two bills at those rates does not depend on the
        // price difference between the two models.
        let same_usage_usd = pricing
            .estimate(destination.0, &current_usage)
            .or_else(|| {
                // The first estimate can return `None` here only when the current model's
                // prediction has one-hour cache writes and the destination's price entry
                // has no one-hour cache-write rate. With the one-hour count cleared, the
                // retry prices all of those writes at the destination's ordinary
                // cache-write rate.
                current_usage.cache.as_mut()?.cache_creation_1h_input_tokens = None;
                pricing.estimate(destination.0, &current_usage)
            })?
            .usd;
        let cache_penalty = (same_usage_usd > 0.0).then(|| switch_usd / same_usage_usd);
        Some(Self {
            stay_usd,
            switch_usd,
            same_usage_usd,
            cache_penalty,
            includes_output,
        })
    }

    /// Returns true when the move costs more than staying and its cache penalty is above `limit`.
    pub(super) fn exceeds(&self, limit: f64) -> bool {
        // Comparing USD amounts avoids a division by zero. A move passes when it
        // is above the allowed amount only by the rounding error from pricing
        // the token counts.
        let allowed_usd = self.stay_usd.max(limit * self.same_usage_usd);
        self.switch_usd - allowed_usd > 4.0 * f64::EPSILON * self.switch_usd
    }
}
