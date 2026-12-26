// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-scoped observations emitted while serving an algorithm run.

use std::sync::Arc;
use std::time::Duration;

use switchyard_protocol::{ModelCallObservation, RequestUsageContext};

use crate::OutcomeMetadata;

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
    /// The client reports each provider attempt, including retries, through this context.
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
