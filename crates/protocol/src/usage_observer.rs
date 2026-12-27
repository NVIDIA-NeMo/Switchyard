// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model call and provider attempt usage reports.

use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::{AggLlmResponse, LlmRequest, ModelId, Usage};

/// Outcome of one model call. Streams may report dispatch before EOF.
#[derive(Clone, Debug)]
pub struct ModelCallObservation {
    /// Links this call to its provider attempts when usage tracking is on.
    pub logical_call_id: Option<String>,
    /// Model selected for the call.
    pub selected_model: ModelId,
    /// True if the call succeeded at report time.
    pub is_success: bool,
    /// Elapsed time up to the report.
    pub duration: Duration,
    /// Provider usage counts available at report time.
    pub usage: Option<Usage>,
}

/// Completed model call with shared request and response handles.
#[derive(Clone, Debug)]
pub struct ObservedCall {
    /// Final status, elapsed time, model, and usage.
    pub outcome: ModelCallObservation,
    /// Normalized request sent to the provider.
    pub request: Arc<LlmRequest>,
    /// Final or partial response; check `outcome.is_success` for success.
    pub response: Option<Arc<AggLlmResponse>>,
}

/// Reason the caller issued a model call.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CallPurpose {
    /// Generate the routed answer.
    Answer,
    /// Run LLM routing, classification, or judging.
    Routing,
    /// Evaluate a typed decision request.
    Decision,
    /// Run a model endpoint outside completions.
    Auxiliary,
}

/// Final state of one dispatched provider attempt.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptOutcome {
    /// Provider call succeeded.
    Success,
    /// Transport, provider, or decoding failed.
    Error,
    /// Caller dropped the call or stream before it finished.
    Cancelled,
}

/// Usage recorded for one dispatched provider attempt.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AttemptUsage {
    /// Internal ID for the incoming request.
    pub request_id: String,
    /// ID for the logical call, shared across retries.
    pub logical_call_id: String,
    /// Unique ID for this HTTP dispatch.
    pub attempt_id: String,
    /// True if this attempt retried an earlier dispatch.
    #[serde(default)]
    pub retry: bool,
    /// Why the call was made.
    pub purpose: CallPurpose,
    /// Configured target, or `None` when several aliases share a dispatch key.
    pub target: Option<ModelId>,
    /// Provider model sent in the outgoing request.
    pub provider_model: ModelId,
    /// Final attempt state.
    pub outcome: AttemptOutcome,
    /// HTTP status code if response headers arrived.
    pub status_code: Option<u16>,
    /// Normalized usage received before the attempt ended.
    pub usage: Option<Usage>,
    /// True if the provider sent final usage counts.
    pub usage_final: bool,
    /// Dispatch-to-finish time in milliseconds, excluding retry delays.
    pub duration_ms: f64,
}

/// Callback invoked once per finished attempt; must not block.
pub type UsageObserver = Arc<dyn Fn(AttemptUsage) + Send + Sync>;

/// Request ID and callback shared by all calls in one request.
#[derive(Clone)]
pub struct RequestUsageContext {
    /// Internal request ID.
    pub request_id: String,
    observer: UsageObserver,
}

impl RequestUsageContext {
    /// Creates a request context with a fresh request ID.
    pub fn new(observer: UsageObserver) -> Self {
        Self {
            request_id: uuid::Uuid::now_v7().to_string(),
            observer,
        }
    }

    /// Starts one logical call; retries reuse the returned context.
    pub fn call(
        &self,
        target: ModelId,
        provider_model: ModelId,
        purpose: CallPurpose,
    ) -> CallUsageContext {
        CallUsageContext {
            request_id: self.request_id.clone(),
            logical_call_id: uuid::Uuid::now_v7().to_string(),
            purpose,
            target: Some(target),
            provider_model,
            observer: Arc::clone(&self.observer),
        }
    }
}

/// Call identity and callback shared across retries and streaming.
#[derive(Clone)]
pub struct CallUsageContext {
    /// Incoming request ID.
    pub request_id: String,
    /// Logical call ID shared by retries.
    pub logical_call_id: String,
    /// Why the call was made.
    pub purpose: CallPurpose,
    /// Configured target, or `None` when several aliases share a dispatch key.
    pub target: Option<ModelId>,
    /// Provider model sent in the outgoing request.
    pub provider_model: ModelId,
    observer: UsageObserver,
}

impl CallUsageContext {
    /// Creates a pending attempt record right before HTTP dispatch.
    pub fn attempt(&self) -> AttemptUsage {
        AttemptUsage {
            request_id: self.request_id.clone(),
            logical_call_id: self.logical_call_id.clone(),
            attempt_id: uuid::Uuid::now_v7().to_string(),
            retry: false,
            purpose: self.purpose,
            target: self.target.clone(),
            provider_model: self.provider_model.clone(),
            outcome: AttemptOutcome::Cancelled,
            status_code: None,
            usage: None,
            usage_final: false,
            duration_ms: 0.0,
        }
    }

    /// Sends the finished attempt record to the observer.
    pub fn report(&self, attempt: AttemptUsage) {
        (self.observer)(attempt);
    }
}
