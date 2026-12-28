// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-scoped observations emitted while serving an algorithm run.

use std::sync::Arc;
use std::time::Duration;

use switchyard_protocol::{AggLlmResponse, LlmRequest, ModelId, RequestUsageContext, Usage};

use crate::OutcomeMetadata;

/// A model call outcome observed by the client or finalized by the host.
/// For a live stream, the client can report a successful dispatch before the stream ends.
#[derive(Clone, Debug)]
pub struct ModelCallObservation {
    /// This ID links the call to its provider attempts when usage tracking is enabled.
    pub logical_call_id: Option<String>,
    /// Model selected for the completed call.
    pub selected_model: ModelId,
    /// Whether the call succeeded at the observation point.
    pub is_success: bool,
    /// Elapsed time through the observation point.
    pub duration: Duration,
    /// Normalized usage available at the observation point.
    pub usage: Option<Usage>,
}

/// A finalized model call with the normalized traffic retained by the host.
/// Construct this after retries and any response stream have settled. Clones share
/// the request and response rather than copying conversation history.
#[derive(Clone, Debug)]
pub struct ObservedCall {
    /// Final success, elapsed time, selected model, and usage.
    pub outcome: ModelCallObservation,
    /// The normalized request sent for this call.
    pub request: Arc<LlmRequest>,
    /// The aggregate response, when one was received. A failed call may retain a
    /// partial response; `outcome.is_success` remains authoritative.
    pub response: Option<Arc<AggLlmResponse>>,
}

/// Events emitted inline while the client serves a routing request.
#[derive(Clone, Debug)]
pub enum RunObservation {
    /// Metadata attached to the completed routing outcome.
    Outcome(OutcomeMetadata),
    /// A completed model call requested by the algorithm for routing work.
    LlmCall(ModelCallObservation),
    /// A completed decision call requested by the algorithm for routing work.
    DecisionCall(ModelCallObservation),
    /// An answer attempt made from the routing outcome. A streaming attempt is
    /// reported when the client returns the stream. Terminal usage arrives in the stream.
    AnswerCall(ModelCallObservation),
    /// Routing time recorded by the `switchyard.routing_overhead_ms` metric.
    RoutingOverhead(Duration),
}

/// Request-scoped callback for algorithm-run observations.
///
/// The runner invokes this callback inline while resolving observations. Several
/// runs may invoke the same observer concurrently, so implementations must be
/// thread-safe, fast, and non-blocking.
pub type RunObserver = Arc<dyn Fn(RunObservation) + Send + Sync>;

/// A host can track routing events and provider attempts for the same request.
#[derive(Default)]
pub struct RequestAccounting {
    /// The runner sends routing events and model call outcomes to this observer.
    pub run: Option<RunObserver>,
    /// This observer replaces the router's counters and receives each attempt, including retries.
    pub attempts: Option<RequestUsageContext>,
}

impl From<Option<RunObserver>> for RequestAccounting {
    fn from(run: Option<RunObserver>) -> Self {
        Self {
            run,
            attempts: None,
        }
    }
}
