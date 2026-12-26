// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-memory totals for the client or host that owns a request.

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
static BUNDLED: LazyLock<Option<Pricing>> = LazyLock::new(|| Pricing::bundled().ok());

/// Each token field reports a known subtotal and the number of observations behind it.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Counter {
    /// This subtotal excludes missing counts and additions that would overflow.
    pub known: u64,
    /// This flag records whether any addition exceeded `u64::MAX`.
    pub overflow: bool,
    /// This count includes each attempt that reported the field, even if it reported zero.
    pub observations: u64,
}

impl Counter {
    fn add(&mut self, value: Option<u64>) {
        if let Some(value) = value {
            if let Some(sum) = self.known.checked_add(value) {
                self.known = sum;
            } else {
                self.overflow = true;
            }
            self.observations += 1;
        }
    }
}

/// Provider attempts include failed and cancelled dispatches. Durations can overlap.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct AttemptTotals {
    /// Each provider dispatch counts as one attempt, including retries.
    pub attempts: u64,
    /// This count excludes the first attempt of each call.
    pub retries: u64,
    /// These attempts ended in an error.
    pub errors: u64,
    /// The caller dropped these attempts before they finished.
    pub cancelled: u64,
    /// These attempts ended without final usage counts.
    pub missing_final_usage: u64,
    /// The sum of attempt durations excludes delays between retries.
    pub duration_ms: f64,
    /// This counter excludes tokens read from or written to the cache.
    pub uncached_input: Counter,
    /// The provider read these input tokens from its cache.
    pub cache_read: Counter,
    /// The provider wrote these input tokens to its cache.
    pub cache_write: Counter,
    /// This count includes reasoning tokens when the provider counts them as output.
    pub output: Counter,
    /// The provider reported these reasoning tokens separately.
    pub reasoning: Counter,
    /// These totals use the charges that providers reported.
    pub reported: CostTotals,
    /// These totals use token prices only when the provider supplied final usage.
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

/// These are separate views of the same attempts. The total includes ungrouped models.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct UsageSnapshot {
    /// These totals cover all attempts since the last reset.
    pub total: AttemptTotals,
    /// The first 128 distinct provider model IDs of at most 256 bytes get separate totals.
    pub models: BTreeMap<ModelId, AttemptTotals>,
    /// These totals group all attempts by the reason for the call.
    pub purposes: BTreeMap<CallPurpose, AttemptTotals>,
    /// These attempts exceeded the model count or ID length limit.
    pub ungrouped_attempts: u64,
}

/// Clients, hosts, and outstanding streams share counters through clones.
/// Set `SWITCHYARD_ACCOUNTING_OPT_OUT=1` before creating the counters to disable them.
#[derive(Clone)]
pub struct UsageStats(Option<Arc<Mutex<UsageSnapshot>>>);

impl Default for UsageStats {
    fn default() -> Self {
        let disabled = std::env::var("SWITCHYARD_ACCOUNTING_OPT_OUT").is_ok_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });
        Self((!disabled).then(Arc::default))
    }
}

impl UsageStats {
    /// Returns `None` when the owner opted out of local measurement.
    pub fn snapshot(&self) -> Option<UsageSnapshot> {
        self.0.as_ref().map(|stats| stats.lock().clone())
    }

    /// In-flight calls contribute when they finish.
    pub fn reset(&self) {
        if let Some(stats) = &self.0 {
            *stats.lock() = UsageSnapshot::default();
        }
    }

    /// Captures the deployment's pricing for the lifetime of this request.
    pub fn request(&self, pricing: Option<Arc<Pricing>>) -> Option<RequestUsageContext> {
        self.0.as_ref()?;
        let stats = self.clone();
        Some(RequestUsageContext::new(Arc::new(move |attempt| {
            stats.record(&attempt, pricing.as_deref());
        })))
    }

    /// Starts a standalone call that uses the same ID for the target and provider model.
    pub fn call(&self, model: &ModelId, purpose: CallPurpose) -> Option<CallUsageContext> {
        self.request(None)
            .map(|request| request.call(model.clone(), model.clone(), purpose))
    }

    /// Return the charge for the routing log even when local counters are disabled.
    /// A provider charge, including zero, takes precedence over a final token estimate.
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
        stats.total.add(attempt, reported, estimate);
        stats
            .purposes
            .entry(attempt.purpose)
            .or_default()
            .add(attempt, reported, estimate);
        if let Some(bucket) = stats.models.get_mut(model) {
            bucket.add(attempt, reported, estimate);
        } else if stats.models.len() < MAX_MODELS && model.len() <= MAX_MODEL_BYTES {
            stats
                .models
                .entry(model.clone())
                .or_default()
                .add(attempt, reported, estimate);
        } else {
            stats.ungrouped_attempts += 1;
        }
        cost
    }
}
