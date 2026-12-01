// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cost queries over a host-owned session history.

mod prediction;
mod trajectory;

use std::{collections::BTreeMap, fmt, ops::RangeInclusive};

pub use crate::{CallCost, CostSource, Pricing, RecordedCost};
pub use prediction::{ComplexityLabel, CostPrediction, HealthLabel, PredictionHorizon};
pub use switchyard_observability::ModelCallObservation;
pub use switchyard_protocol::{
    InputCacheUsage, LlmRequest, Message, Metadata, ModelId, ToolCall, Usage,
};
pub use trajectory::{
    TrajectoryArtifactState, TrajectoryExecutionState, TrajectoryIr, capture_ir_snapshot,
};

/// A completed harness call and the evidence retained for it.
pub struct SessionCall {
    // Assigned by the session on append, in completion order.
    call_index: Option<usize>,
    /// Metadata from the harness request.
    pub request_metadata: Option<Metadata>,
    /// Metadata from the response, when available.
    pub response_metadata: Option<Metadata>,
    /// Final outcome, including terminal usage and elapsed time when available.
    pub outcome: ModelCallObservation,
    /// Tool calls issued by the response. An empty list means zero observed.
    pub response_tool_calls: Option<Vec<ToolCall>>,
    /// Trajectory snapshot captured for this call, if available.
    pub trajectory_ir: Option<TrajectoryIr>,
}

impl SessionCall {
    /// Build a call record from the outcome at completion.
    pub fn new(outcome: ModelCallObservation) -> Self {
        Self {
            call_index: None,
            request_metadata: None,
            response_metadata: None,
            outcome,
            response_tool_calls: None,
            trajectory_ir: None,
        }
    }

    /// Read the charge already reported by the provider.
    pub fn spend(&self) -> CallCost {
        CallCost {
            cost: self
                .outcome
                .usage
                .as_ref()
                .and_then(RecordedCost::from_provider),
            ..CallCost::default()
        }
    }

    /// Zero-based append position, assigned when the session records the call.
    pub fn call_index(&self) -> Option<usize> {
        self.call_index
    }
}

/// The model pool is the ordered list declared by the host at session creation.
/// Each observed call retains the model actually selected.
pub struct SessionState {
    session_id: String,
    /// Models offered to the router.
    pub model_pool: Vec<ModelId>,
    calls: Vec<SessionCall>,
}

impl SessionState {
    /// Start a history owned by the host.
    pub fn new(session_id: impl Into<String>, model_pool: Vec<ModelId>) -> Self {
        Self {
            session_id: session_id.into(),
            model_pool,
            calls: Vec::new(),
        }
    }

    /// ID shared by the request and response metadata for this session.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Append once per completed harness call, after retries and any response stream
    /// have settled. Include the final status, elapsed time, and any reported usage.
    pub fn append_call(&mut self, mut call: SessionCall) -> Result<&SessionCall, SessionMismatch> {
        for metadata in [&call.request_metadata, &call.response_metadata]
            .into_iter()
            .flatten()
        {
            if let Some(id) = &metadata.session_id
                && *id != self.session_id
            {
                return Err(SessionMismatch {
                    expected: self.session_id.clone(),
                    actual: id.clone(),
                });
            }
        }
        let call_index = self.calls.len();
        call.call_index = Some(call_index);
        self.calls.push(call);
        Ok(&self.calls[call_index])
    }

    /// Completed calls in append order.
    pub fn calls(&self) -> &[SessionCall] {
        &self.calls
    }

    /// Index of the latest appended call, if any.
    pub fn last_call_index(&self) -> Option<usize> {
        self.calls.len().checked_sub(1)
    }

    /// Borrow completed calls in an inclusive range, including the latest call.
    pub fn snapshot(&self, range: RangeInclusive<usize>) -> Option<&[SessionCall]> {
        if range.is_empty() {
            return None;
        }
        self.calls().get(range)
    }

    /// Group the range by phase, falling back to stage. Unlabeled calls share the None group.
    pub fn snapshot_by_phase(
        &self,
        range: RangeInclusive<usize>,
    ) -> Option<BTreeMap<Option<&str>, Vec<&SessionCall>>> {
        let mut phases = BTreeMap::<_, Vec<_>>::new();
        for call in self.snapshot(range)? {
            let phase = call
                .request_metadata
                .as_ref()
                .and_then(|metadata| metadata.extra_metadata.as_ref())
                .and_then(|fields| {
                    fields
                        .get("phase")
                        .or_else(|| fields.get("stage"))
                        .map(String::as_str)
                });
            phases.entry(phase).or_default().push(call);
        }
        Some(phases)
    }
}

/// A call carried a different session ID in its envelope metadata.
#[derive(Debug, PartialEq, Eq)]
pub struct SessionMismatch {
    /// ID of this session.
    pub expected: String,
    /// ID from the mismatched envelope.
    pub actual: String,
}

impl fmt::Display for SessionMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "call metadata belongs to session {:?}, expected {:?}",
            self.actual, self.expected
        )
    }
}
impl std::error::Error for SessionMismatch {}
