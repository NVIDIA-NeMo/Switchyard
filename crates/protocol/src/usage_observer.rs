// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Defines usage report types and observer contexts for model calls and provider attempts.

use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::{AggLlmResponse, LlmRequest, ModelId, Usage};

/// Summarizes the outcome of one model call. Streams may report dispatch before EOF.
#[derive(Clone, Debug)]
pub struct ModelCallObservation {
    /// Links this call to its provider attempts when usage tracking is enabled.
    pub logical_call_id: Option<String>,
    /// Identifies the model selected for this call.
    pub selected_model: ModelId,
    /// Reports whether the call succeeded at report time.
    pub is_success: bool,
    /// Measures elapsed time from call start to this report.
    pub duration: Duration,
    /// Holds the provider token and cost counts available at report time.
    pub usage: Option<Usage>,
}

/// Bundles a completed model call with its shared request and response handles.
#[derive(Clone, Debug)]
pub struct ObservedCall {
    /// Holds the call status, elapsed time, selected model, and usage counts.
    pub outcome: ModelCallObservation,
    /// Holds the internal `LlmRequest` sent to the provider.
    pub request: Arc<LlmRequest>,
    /// Holds the final or partial response; check `outcome.is_success` before treating it as complete.
    pub response: Option<Arc<AggLlmResponse>>,
}

/// Classifies why the caller issued a model call.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CallPurpose {
    /// Generates the routed answer.
    Answer,
    /// Runs LLM routing, classification, or judging.
    Routing,
    /// Evaluates a typed decision request.
    Decision,
    /// Calls a model endpoint outside completions.
    Auxiliary,
}

/// Records the final state of one dispatched provider attempt.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptOutcome {
    /// The provider call succeeded.
    Success,
    /// The HTTP request, provider response, or JSON decoder failed.
    Error,
    /// The caller dropped the call or stream before it finished.
    Cancelled,
}

/// Records usage, status, and timing for one dispatched provider attempt.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AttemptUsage {
    /// Identifies the incoming request.
    pub request_id: String,
    /// Identifies the logical call across every retry.
    pub logical_call_id: String,
    /// Uniquely identifies this HTTP dispatch.
    pub attempt_id: String,
    /// Reports whether this attempt retried an earlier dispatch.
    #[serde(default)]
    pub retry: bool,
    /// Records why the caller issued this model call.
    pub purpose: CallPurpose,
    /// Names the configured target, or holds `None` when several aliases share one dispatch key.
    pub target: Option<ModelId>,
    /// Names the provider model sent in the outgoing request.
    pub provider_model: ModelId,
    /// Records the final state of this attempt.
    pub outcome: AttemptOutcome,
    /// Holds the HTTP status code when response headers arrive.
    pub status_code: Option<u16>,
    /// Holds the token and cost counts received before the attempt ended.
    pub usage: Option<Usage>,
    /// Reports whether the provider sent final usage counts.
    pub usage_final: bool,
    /// Measures dispatch-to-finish time in milliseconds, excluding retry delays.
    pub duration_ms: f64,
}

/// Receives each finished `AttemptUsage` record; implementations must not block.
pub type UsageObserver = Arc<dyn Fn(AttemptUsage) + Send + Sync>;

/// Shares one request ID and observer callback across every call in a request.
#[derive(Clone)]
pub struct RequestUsageContext {
    /// Identifies this incoming request.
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

/// Shares call metadata and the observer callback across retries and streaming.
#[derive(Clone)]
pub struct CallUsageContext {
    /// Identifies the incoming request.
    pub request_id: String,
    /// Identifies the logical call across every retry.
    pub logical_call_id: String,
    /// Records why the caller issued this model call.
    pub purpose: CallPurpose,
    /// Names the configured target, or holds `None` when several aliases share one dispatch key.
    pub target: Option<ModelId>,
    /// Names the provider model sent in the outgoing request.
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
