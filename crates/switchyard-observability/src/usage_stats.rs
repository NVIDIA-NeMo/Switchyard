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

const MAX_MODELS: usize = 128;
const MAX_MODEL_BYTES: usize = 256;
static BUNDLED: LazyLock<Option<Pricing>> = LazyLock::new(|| {
    Pricing::bundled()
        .inspect_err(
            |error| tracing::warn!(%error, "Failed to load bundled pricing; estimates disabled"),
        )
        .ok()
});

/// Tracks one token subtotal and how many attempts reported it.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Counter {
    /// Holds the sum of reported values that did not overflow `u64`.
    pub known: u64,
    /// Reports whether any addition overflowed `u64::MAX`.
    pub overflow: bool,
    /// Counts attempts that reported this field, including zero values.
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
    /// Maps each tracked model ID to its attempt totals, up to 128 models of at most 256 bytes each.
    pub models: BTreeMap<ModelId, AttemptTotals>,
    /// Maps each call purpose to its attempt totals.
    pub purposes: BTreeMap<CallPurpose, AttemptTotals>,
    /// Counts attempts omitted from `models` after hitting the model count or name length cap.
    pub ungrouped_attempts: u64,
}

/// Stores shared usage counters. Set `SWITCHYARD_ACCOUNTING_OPT_OUT=1` to disable collection.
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

    /// Records an attempt and returns the provider cost, or the estimate when the provider omits a cost.
    pub fn record(
        &self,
        attempt: &AttemptUsage,
        pricing: Option<&Pricing>,
    ) -> Option<RecordedCost> {
        let model = &attempt.provider_model;
        let usage = attempt.usage.as_ref();
        let reported = usage.and_then(RecordedCost::from_provider);
        // Estimate token cost only from final usage counts so partial mid-stream counts from
        // failed or cancelled attempts do not understate spend.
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
