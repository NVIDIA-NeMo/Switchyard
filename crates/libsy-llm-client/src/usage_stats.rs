// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Aggregates in-memory usage and cost totals for a client or host.

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use parking_lot::Mutex;
use serde::Serialize;
use switchyard_costs::{CostTotals, Pricing, RecordedCost};
use switchyard_protocol::{
    AttemptOutcome, AttemptUsage, CallPurpose, CallUsageContext, ModelId, RequestUsageContext,
};

// A client can receive arbitrary model IDs. These limits leave room for all the IDs
// in the bundled price table and keep at most 32 KiB of ID text per counter owner.
const MAX_TRACKED_MODELS: usize = 128;
const MAX_MODEL_ID_BYTES: usize = 256;

static BUNDLED_PRICING: LazyLock<Option<Pricing>> = LazyLock::new(|| {
    Pricing::bundled()
        .inspect_err(|error| {
            tracing::warn!(%error, "Failed to load bundled pricing; estimates disabled");
        })
        .ok()
});

/// Tracks one token subtotal and how many attempts reported it.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Counter {
    /// This subtotal skips values that would exceed `u64::MAX`. Later values can still fit.
    pub known: u64,
    /// This flag stays true after the first skipped value, until reset.
    pub overflow: bool,
    /// This count includes zeroes and skipped values, but excludes missing values.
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

/// Tracks totals across provider attempts, including errors and cancellations.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AttemptTotals {
    /// Counts all provider dispatches, including retries.
    pub attempts: u64,
    /// Counts retry dispatches after the first attempt.
    pub retries: u64,
    /// Counts attempts that ended in error.
    pub errors: u64,
    /// Counts attempts dropped before finishing.
    pub cancelled: u64,
    /// Counts attempts that ended without final usage counts.
    pub missing_final_usage: u64,
    /// Sums attempt durations in milliseconds, excluding retry delays.
    pub duration_ms: f64,
    /// Counts input tokens that were neither read from nor written to cache.
    pub uncached_input: Counter,
    /// Counts input tokens read from cache.
    pub cache_read: Counter,
    /// Counts input tokens written to cache.
    pub cache_write: Counter,
    /// Counts output tokens, including reasoning tokens when billed as output.
    pub output: Counter,
    /// Counts reasoning tokens reported separately.
    pub reasoning: Counter,
    /// Sums costs reported by providers.
    pub reported: CostTotals,
    /// Sums costs estimated from final token counts.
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

/// Captures a point-in-time view of usage totals overall, per model, and per purpose.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct UsageSnapshot {
    /// Holds totals for all attempts since the last reset.
    pub total: AttemptTotals,
    /// The first 128 distinct provider IDs of at most 256 bytes keep their entries until reset.
    pub models: BTreeMap<ModelId, AttemptTotals>,
    /// Maps each call purpose to its attempt totals.
    pub purposes: BTreeMap<CallPurpose, AttemptTotals>,
    /// Attempts for longer or additional IDs count here and in `total` and `purposes`.
    pub ungrouped_attempts: u64,
}

/// Stores shared usage counters. Set `SWITCHYARD_ACCOUNTING_OPT_OUT=1` to disable collection.
#[derive(Clone)]
pub struct UsageStats(Option<Arc<Mutex<UsageSnapshot>>>);

impl Default for UsageStats {
    fn default() -> Self {
        let disabled = std::env::var("SWITCHYARD_ACCOUNTING_OPT_OUT").is_ok_and(|value| {
            let value = value.trim();
            ["1", "true", "yes", "on"]
                .iter()
                .any(|flag| value.eq_ignore_ascii_case(flag))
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
            .map(|request| request.call(Some(model.clone()), model.clone(), purpose))
    }

    /// The routing log uses the provider charge or, if absent, the estimate.
    /// This method returns that cost even when the caller disabled counters.
    pub fn record(
        &self,
        attempt: &AttemptUsage,
        pricing: Option<&Pricing>,
    ) -> Option<RecordedCost> {
        let model = &attempt.provider_model;
        let usage = attempt.usage.as_ref();
        let reported = usage.and_then(RecordedCost::from_provider);
        // Partial stream counts can understate the bill. Only estimate from final counts.
        let estimate = match usage {
            Some(usage) if attempt.usage_final => {
                let rates = pricing.or_else(|| BUNDLED_PRICING.as_ref());
                rates.and_then(|rates| rates.estimate(model, usage))
            }
            _ => None,
        };

        if let Some(stats) = &self.0 {
            let mut stats = stats.lock();
            let add = |totals: &mut AttemptTotals| totals.add(attempt, reported, estimate);
            add(&mut stats.total);
            add(stats.purposes.entry(attempt.purpose).or_default());
            if let Some(totals) = stats.models.get_mut(model) {
                add(totals);
            } else if stats.models.len() < MAX_TRACKED_MODELS && model.len() <= MAX_MODEL_ID_BYTES {
                add(stats.models.entry(model.clone()).or_default());
            } else {
                stats.ungrouped_attempts += 1;
            }
        }
        reported.or(estimate)
    }
}
