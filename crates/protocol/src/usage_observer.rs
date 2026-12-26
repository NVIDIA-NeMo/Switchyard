// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clients report model calls and the individual provider attempts behind them.

use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::{AggLlmResponse, LlmRequest, ModelId, Usage};

/// The client or host reports the outcome of one model call.
/// For a live stream, the client can report a successful dispatch before the stream ends.
#[derive(Clone, Debug)]
pub struct ModelCallObservation {
    /// This ID links the call to its provider attempts when usage tracking is active.
    pub logical_call_id: Option<String>,
    /// The client selected this model for the call.
    pub selected_model: ModelId,
    /// The call had succeeded when the client or host reported it.
    pub is_success: bool,
    /// This duration covers the call up to the time of the report.
    pub duration: Duration,
    /// The provider had supplied these usage counts by the time of the report.
    pub usage: Option<Usage>,
}

/// The host records a call after retries and streaming finish.
/// Clones share the request and response rather than copying conversation history.
#[derive(Clone, Debug)]
pub struct ObservedCall {
    /// The outcome includes the final status, elapsed time, model, and usage.
    pub outcome: ModelCallObservation,
    /// The client sent this normalized request.
    pub request: Arc<LlmRequest>,
    /// A failed call may retain a partial response. Use `outcome.is_success`
    /// to check whether the call succeeded.
    pub response: Option<Arc<AggLlmResponse>>,
}

/// Why the caller issued a model call, independent of the task's activity phase.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CallPurpose {
    /// Generate the routed answer.
    Answer,
    /// Perform routing work through an LLM, including classification or judging.
    Routing,
    /// Evaluate a typed decision request.
    Decision,
    /// Perform a model-bearing operation outside the completion endpoint.
    Auxiliary,
}

/// Terminal state of one dispatched provider attempt.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptOutcome {
    /// The provider call finished successfully.
    Success,
    /// Transport, provider, or response processing failed.
    Error,
    /// The caller dropped an unfinished call or stream.
    Cancelled,
}

/// Usage observed during one provider attempt. Missing fields remain unknown.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AttemptUsage {
    /// Internal identity of the incoming request, separate from external correlation IDs.
    pub request_id: String,
    /// Identity of the logical model call, shared by its transport retries.
    pub logical_call_id: String,
    /// Unique identity of this actual provider dispatch.
    pub attempt_id: String,
    /// The transport dispatched this attempt after an earlier attempt of this logical call.
    #[serde(default)]
    pub retry: bool,
    /// Reason for issuing the call.
    pub purpose: CallPurpose,
    /// Configured Switchyard target, or unknown when dispatch keys identify several aliases.
    pub target: Option<ModelId>,
    /// Provider model resolved for the outgoing request.
    pub provider_model: ModelId,
    /// Terminal state, independent of usage completeness.
    pub outcome: AttemptOutcome,
    /// HTTP status when response headers arrived.
    pub status_code: Option<u16>,
    /// Normalized usage received before the attempt ended.
    pub usage: Option<Usage>,
    /// Whether final usage was received, independent of the attempt outcome.
    pub usage_final: bool,
    /// Time from provider dispatch to the terminal outcome, excluding retry backoff.
    pub duration_ms: f64,
}

/// Receives one terminal report per observed provider attempt.
/// Runs inline, including on stream drop; callbacks must be fast and non-blocking.
pub type UsageObserver = Arc<dyn Fn(AttemptUsage) + Send + Sync>;

/// Request-scoped sink shared by all logical calls in one execution.
#[derive(Clone)]
pub struct RequestUsageContext {
    /// Internal request identity, also used by the host's logical request records.
    pub request_id: String,
    observer: UsageObserver,
}

impl RequestUsageContext {
    /// Allocates a unique request identity without changing external correlation metadata.
    pub fn new(observer: UsageObserver) -> Self {
        Self {
            request_id: uuid::Uuid::now_v7().to_string(),
            observer,
        }
    }

    /// Starts a logical call. Transport retries retain the returned context.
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

/// Identity and sink for one logical call, retained across retries and streaming.
#[derive(Clone)]
pub struct CallUsageContext {
    /// Incoming request identity.
    pub request_id: String,
    /// Logical call identity shared by retries.
    pub logical_call_id: String,
    /// Reason for issuing the call.
    pub purpose: CallPurpose,
    /// Configured Switchyard target, or unknown when dispatch keys identify several aliases.
    pub target: Option<ModelId>,
    /// Provider model resolved for dispatch.
    pub provider_model: ModelId,
    observer: UsageObserver,
}

impl CallUsageContext {
    /// Builds the initial record only when an HTTP request is ready to be dispatched.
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

    /// Delivers a terminal record to the request's host.
    pub fn report(&self, attempt: AttemptUsage) {
        (self.observer)(attempt);
    }
}
