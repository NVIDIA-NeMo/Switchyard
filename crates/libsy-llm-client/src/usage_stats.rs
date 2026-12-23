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
    Usage,
};

const MAX_MODELS: usize = 128;
const MAX_MODEL_BYTES: usize = 256;
static BUNDLED: LazyLock<Option<Pricing>> = LazyLock::new(|| Pricing::bundled().ok());

/// Each token field reports a known subtotal and the number of observations behind it.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Counter {
    pub known: u64,
    pub overflow: bool,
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
    pub attempts: u64,
    pub retries: u64,
    pub errors: u64,
    pub cancelled: u64,
    pub missing_final_usage: u64,
    pub duration_ms: f64,
    pub uncached_input: Counter,
    pub cache_read: Counter,
    pub cache_write: Counter,
    pub output: Counter,
    pub reasoning: Counter,
    pub reported: CostTotals,
    pub estimated: CostTotals,
}

impl AttemptTotals {
    fn add(&mut self, attempt: &AttemptUsage, estimate: Option<RecordedCost>) {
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
        self.reported
            .add(attempt.usage.as_ref().and_then(RecordedCost::from_provider));
        self.estimated.add(estimate);
    }
}

/// These are separate views of the same attempts. The total includes ungrouped models.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct UsageSnapshot {
    pub total: AttemptTotals,
    pub models: BTreeMap<ModelId, AttemptTotals>,
    pub purposes: BTreeMap<CallPurpose, AttemptTotals>,
    pub ungrouped_attempts: u64,
}

/// Clones share counters. The last owner releases them, including outstanding streams.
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

    pub(crate) fn call(&self, model: &ModelId, purpose: CallPurpose) -> Option<CallUsageContext> {
        Some(
            self.request(None)?
                .call(model.clone(), model.clone(), purpose),
        )
    }

    /// A host with an explicit observer can update the same counters without another observer.
    pub fn record(&self, attempt: &AttemptUsage, pricing: Option<&Pricing>) {
        let Some(stats) = &self.0 else { return };
        let model = &attempt.provider_model;
        let estimate = attempt
            .usage
            .as_ref()
            .filter(|_| attempt.usage_final)
            .and_then(|usage: &Usage| pricing.or_else(|| BUNDLED.as_ref())?.estimate(model, usage));
        let mut stats = stats.lock();
        stats.total.add(attempt, estimate);
        stats
            .purposes
            .entry(attempt.purpose)
            .or_default()
            .add(attempt, estimate);
        if let Some(bucket) = stats.models.get_mut(model) {
            bucket.add(attempt, estimate);
        } else if stats.models.len() < MAX_MODELS && model.len() <= MAX_MODEL_BYTES {
            stats
                .models
                .entry(model.clone())
                .or_default()
                .add(attempt, estimate);
        } else {
            stats.ungrouped_attempts += 1;
        }
    }
}
