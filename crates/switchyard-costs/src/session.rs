// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cost queries over a host-owned session history.

mod cache;
mod prediction;
mod prefill;
mod trajectory;

use std::{fmt, ops::RangeInclusive};

pub use crate::{CallCost, CostSource, Pricing, RecordedCost};
pub use cache::prompt_bytes;
pub use prediction::{ComplexityLabel, CostPrediction, HealthLabel, PredictionHorizon};
pub use prefill::UsagePrediction;
pub use switchyard_observability::{ModelCallObservation, ObservedCall};
pub use switchyard_protocol::{
    AggLlmResponse, InputCacheUsage, LlmRequest, Metadata, ModelId, ToolCall, ToolResult, Usage,
};
pub use trajectory::CallAnnotations;

use crate::trajectory::ToolResultUpdate;
use trajectory::TrajectoryHistory;

/// A completed harness call and the evidence retained for it.
#[derive(Clone)]
pub struct SessionCall {
    // Assigned by the session on append, in completion order.
    call_index: Option<usize>,
    /// Metadata from the harness request.
    pub request_metadata: Option<Metadata>,
    /// Metadata from the response, when available.
    pub response_metadata: Option<Metadata>,
    /// Finalized outcome and the request and response IR supplied by the host.
    pub observed: ObservedCall,
    annotations: CallAnnotations,
}

impl SessionCall {
    /// Build a record from finalized observed traffic.
    pub fn new(observed: ObservedCall) -> Self {
        Self {
            call_index: None,
            request_metadata: None,
            response_metadata: None,
            observed,
            annotations: CallAnnotations::default(),
        }
    }

    /// Events and activity labels computed when this call was appended.
    pub fn annotations(&self) -> &CallAnnotations {
        &self.annotations
    }

    /// Borrow the original IR blocks referenced by this call's event.
    pub fn event_content(
        &self,
        event: &crate::trajectory::Event,
    ) -> Option<&[switchyard_protocol::ContentBlock]> {
        event.source.as_ref()?.content(&self.observed)
    }

    /// Harness turn identity. Several calls may share the same turn.
    pub fn turn_id(&self) -> Option<&str> {
        [&self.request_metadata, &self.response_metadata]
            .into_iter()
            .flatten()
            .filter_map(|metadata| metadata.turn_id.as_deref())
            .find(|id| !id.is_empty())
    }

    fn agent_id(&self) -> Option<&str> {
        [&self.request_metadata, &self.response_metadata]
            .into_iter()
            .flatten()
            .filter_map(|metadata| metadata.agent_id.as_deref())
            .find(|id| !id.is_empty())
    }

    /// Tool calls borrowed from the observed assistant response.
    pub fn response_tool_calls(&self) -> impl Iterator<Item = &ToolCall> {
        self.observed
            .response
            .iter()
            .flat_map(|response| &response.outputs)
            .filter(|output| output.role == switchyard_protocol::Role::Assistant)
            .flat_map(|output| &output.content)
            .filter_map(|block| match block {
                switchyard_protocol::ContentBlock::ToolCall(call) => Some(call),
                _ => None,
            })
    }

    /// Read the provider charge, preferring outcome usage over response usage.
    pub fn spend(&self) -> CallCost {
        CallCost {
            cost: self
                .observed
                .outcome
                .usage
                .as_ref()
                .and_then(RecordedCost::from_provider)
                .or_else(|| {
                    self.observed
                        .response
                        .as_ref()
                        .and_then(|response| RecordedCost::from_provider(&response.usage))
                }),
            ..CallCost::default()
        }
    }

    /// Zero-based append position, assigned when the session records the call.
    pub fn call_index(&self) -> Option<usize> {
        self.call_index
    }

    /// The route target that answered this call, from the response metadata. With the
    /// agent ID and turn ID of `request_metadata`, it records which model served each
    /// turn. When the host supplies only the provider model ID, this returns that
    /// ID as a fallback.
    pub fn served_model(&self) -> &ModelId {
        let served = self.response_metadata.as_ref();
        served
            .and_then(|metadata| metadata.served_model.as_ref())
            .unwrap_or(&self.observed.outcome.selected_model)
    }
}

/// The model pool is the ordered list declared by the host at session creation.
/// Each observed call retains the model actually selected.
#[derive(Clone)]
pub struct SessionState {
    session_id: String,
    /// Models offered to the router.
    pub model_pool: Vec<ModelId>,
    calls: Vec<SessionCall>,
    trajectory: TrajectoryHistory,
}

impl SessionState {
    /// Start a history owned by the host.
    pub fn new(session_id: impl Into<String>, model_pool: Vec<ModelId>) -> Self {
        Self {
            session_id: session_id.into(),
            model_pool,
            calls: Vec::new(),
            trajectory: TrajectoryHistory::default(),
        }
    }

    /// ID shared by the request and response metadata for this session.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Observe a tool result before routing the next model call. Use the same
    /// agent identity as the call that issued the tool. A replay of a recorded
    /// result returns its existing update. An unknown tool ID returns `None`.
    pub fn observe_tool_result(
        &mut self,
        metadata: Option<&Metadata>,
        result: &ToolResult,
    ) -> Result<Option<&ToolResultUpdate>, SessionMismatch> {
        self.validate_metadata(metadata)?;
        let agent_id = metadata
            .and_then(|metadata| metadata.agent_id.as_deref())
            .filter(|id| !id.is_empty());
        let turn_id = metadata
            .and_then(|metadata| metadata.turn_id.as_deref())
            .filter(|id| !id.is_empty());
        Ok(self.trajectory.observe_result(agent_id, turn_id, result))
    }

    /// Borrow the session's append-only tool evidence in result-arrival order.
    /// A prefix ending at an update gives the evidence available at that point.
    pub fn tool_result_updates(&self) -> &[ToolResultUpdate] {
        &self.trajectory.result_updates
    }

    fn validate_metadata(&self, metadata: Option<&Metadata>) -> Result<(), SessionMismatch> {
        if let Some(id) = metadata.and_then(|metadata| metadata.session_id.as_ref())
            && *id != self.session_id
        {
            return Err(SessionMismatch {
                expected: self.session_id.clone(),
                actual: id.clone(),
            });
        }
        Ok(())
    }

    /// Append once per completed harness call, after retries and any response stream
    /// have settled. Include the final status, elapsed time, and any reported usage.
    pub fn append_call(&mut self, mut call: SessionCall) -> Result<&SessionCall, SessionMismatch> {
        self.validate_metadata(call.request_metadata.as_ref())?;
        self.validate_metadata(call.response_metadata.as_ref())?;
        let call_index = self.calls.len();
        call.call_index = Some(call_index);
        call.annotations = self.trajectory.annotate(&call, call_index);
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

impl fmt::Debug for SessionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionState")
            .field("session_id", &self.session_id)
            .field("model_pool", &self.model_pool)
            .field("call_count", &self.calls.len())
            .finish_non_exhaustive()
    }
}
