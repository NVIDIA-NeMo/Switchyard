// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-memory usage totals for a client or host.

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use parking_lot::Mutex;
use serde::Serialize;
use switchyard_costs::{CostTotals, Pricing, RecordedCost};
use switchyard_protocol::{
    AttemptOutcome, AttemptUsage, CallPurpose, CallUsageContext, ModelId, RequestUsageContext,
};

const MAX_MODELS: usize = 128;
const MAX_MODEL_BYTES: usize = 256;
static BUNDLED: LazyLock<Option<Pricing>> = LazyLock::new(|| {
    Pricing::bundled()
        .inspect_err(
            |error| tracing::warn!(%error, "Failed to load bundled pricing; estimates disabled"),
        )
        .ok()
});

/// Token subtotal and observation count.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Counter {
    /// Sum of reported values that did not overflow `u64`.
    pub known: u64,
    /// True if any addition overflowed `u64::MAX`.
    pub overflow: bool,
    /// Number of attempts that reported this field, including zero.
    pub observations: u64,
}

impl Counter {
    fn add(&mut self, value: Option<u64>) {
        let Some(value) = value else { return };
        match self.known.checked_add(value) {
            Some(sum) => self.known = sum,
            None => self.overflow = true,
        }
        self.observations += 1;
    }
}

/// Totals across provider attempts, including failures and cancellations.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AttemptTotals {
    /// Total provider dispatches, including retries.
    pub attempts: u64,
    /// Retry dispatches after the first attempt.
    pub retries: u64,
    /// Attempts that ended in error.
    pub errors: u64,
    /// Attempts dropped before finishing.
    pub cancelled: u64,
    /// Attempts without final usage counts.
    pub missing_final_usage: u64,
    /// Sum of attempt durations in milliseconds, excluding retry delays.
    pub duration_ms: f64,
    /// Input tokens not read from or written to cache.
    pub uncached_input: Counter,
    /// Input tokens read from cache.
    pub cache_read: Counter,
    /// Input tokens written to cache.
    pub cache_write: Counter,
    /// Output tokens, including reasoning when billed as output.
    pub output: Counter,
    /// Reasoning tokens reported separately.
    pub reasoning: Counter,
    /// Costs reported by providers.
    pub reported: CostTotals,
    /// Costs estimated from final token counts.
    pub estimated: CostTotals,
}

impl AttemptTotals {
    fn add(
        &mut self,
        attempt: &AttemptUsage,
        reported: Option<RecordedCost>,
        estimate: Option<RecordedCost>,
    ) {
        self.attempts += 1;
        self.retries += u64::from(attempt.retry);
        self.errors += u64::from(attempt.outcome == AttemptOutcome::Error);
        self.cancelled += u64::from(attempt.outcome == AttemptOutcome::Cancelled);
        self.missing_final_usage += u64::from(!attempt.usage_final);
        self.duration_ms += attempt.duration_ms;
        if let Some(usage) = &attempt.usage {
            self.uncached_input.add(usage.input_tokens);
            self.cache_read.add(usage.cached_input_tokens());
            self.cache_write.add(usage.cache_creation_input_tokens());
            self.output.add(usage.output_tokens);
            self.reasoning.add(usage.reasoning_tokens);
        }
        self.reported.add(reported);
        self.estimated.add(estimate);
    }
}

/// Point-in-time usage totals grouped by overall, model, and purpose.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct UsageSnapshot {
    /// All attempts since the last reset.
    pub total: AttemptTotals,
    /// Per-model totals for the first 128 models up to 256 bytes each.
    pub models: BTreeMap<ModelId, AttemptTotals>,
    /// Totals grouped by call purpose.
    pub purposes: BTreeMap<CallPurpose, AttemptTotals>,
    /// Attempts omitted from `models` after hitting the model count or name length cap.
    pub ungrouped_attempts: u64,
}

/// Shared usage counters. Set `SWITCHYARD_ACCOUNTING_OPT_OUT=1` to disable.
#[derive(Clone)]
pub struct UsageStats(Option<Arc<Mutex<UsageSnapshot>>>);

impl Default for UsageStats {
    fn default() -> Self {
        let disabled = std::env::var("SWITCHYARD_ACCOUNTING_OPT_OUT").is_ok_and(|v| {
            let v = v.trim();
            ["1", "true", "yes", "on"]
                .iter()
                .any(|s| v.eq_ignore_ascii_case(s))
        });
        Self((!disabled).then(Arc::default))
    }
}

impl UsageStats {
    /// Returns a snapshot, or `None` when counters are disabled.
    pub fn snapshot(&self) -> Option<UsageSnapshot> {
        self.0.as_ref().map(|stats| stats.lock().clone())
    }

    /// Clears all counters. In-flight calls still record when they finish.
    pub fn reset(&self) {
        if let Some(stats) = &self.0 {
            *stats.lock() = UsageSnapshot::default();
        }
    }

    /// Creates a request context that records attempts with the given pricing.
    pub fn request(&self, pricing: Option<Arc<Pricing>>) -> Option<RequestUsageContext> {
        self.0.as_ref()?;
        let stats = self.clone();
        Some(RequestUsageContext::new(Arc::new(move |attempt| {
            stats.record(&attempt, pricing.as_deref());
        })))
    }

    /// Starts a standalone call where target and provider model share one ID.
    pub fn call(&self, model: &ModelId, purpose: CallPurpose) -> Option<CallUsageContext> {
        self.request(None)
            .map(|request| request.call(model.clone(), model.clone(), purpose))
    }

    /// Records an attempt and returns the provider cost, or the estimate if none was reported.
    pub fn record(
        &self,
        attempt: &AttemptUsage,
        pricing: Option<&Pricing>,
    ) -> Option<RecordedCost> {
        let model = &attempt.provider_model;
        let usage = attempt.usage.as_ref();
        let reported = usage.and_then(RecordedCost::from_provider);
        let estimate = usage
            .filter(|_| attempt.usage_final)
            .and_then(|usage| pricing.or_else(|| BUNDLED.as_ref())?.estimate(model, usage));
        let cost = reported.or(estimate);
        let Some(stats) = &self.0 else { return cost };
        let mut stats = stats.lock();
        let add = |totals: &mut AttemptTotals| totals.add(attempt, reported, estimate);
        add(&mut stats.total);
        add(stats.purposes.entry(attempt.purpose).or_default());
        if let Some(bucket) = stats.models.get_mut(model) {
            add(bucket);
        } else if stats.models.len() < MAX_MODELS && model.len() <= MAX_MODEL_BYTES {
            add(stats.models.entry(model.clone()).or_default());
        } else {
            stats.ungrouped_attempts += 1;
        }
        cost
    }
}
