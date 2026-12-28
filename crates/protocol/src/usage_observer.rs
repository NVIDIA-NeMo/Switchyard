// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Defines usage report types and observer contexts for model calls and provider attempts.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{ModelId, Usage};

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
        target: Option<ModelId>,
        provider_model: ModelId,
        purpose: CallPurpose,
    ) -> CallUsageContext {
        CallUsageContext {
            request_id: self.request_id.clone(),
            logical_call_id: uuid::Uuid::now_v7().to_string(),
            purpose,
            target,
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
    /// Moves the call IDs and model names into one dispatch. Clone the context only
    /// if another retry might need it. Send the finished record to the returned observer.
    pub fn into_attempt(self) -> (UsageObserver, AttemptUsage) {
        let attempt = AttemptUsage {
            request_id: self.request_id,
            logical_call_id: self.logical_call_id,
            attempt_id: uuid::Uuid::now_v7().to_string(),
            retry: false,
            purpose: self.purpose,
            target: self.target,
            provider_model: self.provider_model,
            outcome: AttemptOutcome::Cancelled,
            status_code: None,
            usage: None,
            usage_final: false,
            duration_ms: 0.0,
        };
        (self.observer, attempt)
    }
}
