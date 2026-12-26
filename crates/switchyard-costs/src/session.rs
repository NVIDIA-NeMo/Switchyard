// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cost queries over a host-owned session history.

mod cache;
mod prediction;
mod trajectory;

use std::{
    collections::BTreeMap,
    fmt,
    ops::RangeInclusive,
    sync::{Arc, LazyLock},
};

use serde::Serialize;

pub use crate::{CallCost, CostSource, Pricing, RecordedCost};
pub use cache::prompt_bytes;
pub use prediction::{
    ComplexityLabel, CostPrediction, HealthLabel, PredictionHorizon, PredictionMethod,
    PredictionRequest, UsagePrediction,
};
pub use switchyard_observability::{ModelCallObservation, ObservedCall};
pub use switchyard_protocol::{
    AggLlmResponse, InputCacheUsage, LlmRequest, Metadata, ModelId, ToolCall, Usage,
};
pub use trajectory::CallAnnotations;

use crate::trajectory::Category;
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
    // A stripped call can still need a different usage record for catalog pricing.
    fallback_usage: Option<Box<Usage>>,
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
            fallback_usage: None,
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

    fn priced_spend(&self, pricing: Option<&Pricing>) -> Option<RecordedCost> {
        self.spend().cost.or_else(|| {
            let pricing = pricing?;
            let model = self.observed.outcome.selected_model.as_str();
            self.observed
                .outcome
                .usage
                .as_ref()
                .and_then(|usage| pricing.estimate(model, usage))
                .or_else(|| {
                    let usage = self
                        .observed
                        .response
                        .as_ref()
                        .map(|response| &response.usage)
                        .or(self.fallback_usage.as_deref())?;
                    pricing.estimate(model, usage)
                })
        })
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

    /// Returns a shared empty request for payload-free call records.
    pub fn empty_request() -> Arc<LlmRequest> {
        static EMPTY: LazyLock<Arc<LlmRequest>> = LazyLock::new(|| Arc::new(LlmRequest::default()));
        Arc::clone(&EMPTY)
    }

    /// Drops request and response payloads and HTTP headers, keeping the IDs,
    /// served model, outcome, and recorded prompt size needed for routing.
    pub fn strip_payload(&mut self) {
        let prompt_bytes = self.sent_prompt_bytes();
        if let Some(response) = self.observed.response.take() {
            self.preserve_usage(&response.usage);
        }
        self.observed.request = Self::empty_request();
        self.annotations = CallAnnotations::default();
        if let Some(metadata) = &mut self.request_metadata {
            *metadata = Metadata {
                session_id: metadata.session_id.take(),
                agent_id: metadata.agent_id.take(),
                turn_id: metadata.turn_id.take(),
                ..Default::default()
            };
        }
        if let Some(bytes) = prompt_bytes {
            self.record_sent_request(bytes);
        }
        if let Some(metadata) = &mut self.response_metadata {
            *metadata = Metadata {
                session_id: metadata.session_id.take(),
                agent_id: metadata.agent_id.take(),
                turn_id: metadata.turn_id.take(),
                served_model: metadata.served_model.take(),
                ..Default::default()
            };
        }
    }

    /// Returns a copy without request or response payloads or HTTP headers.
    pub fn without_payload(&self) -> Self {
        let mut stripped = Self {
            call_index: self.call_index,
            request_metadata: self.request_metadata.as_ref().map(|metadata| Metadata {
                session_id: metadata.session_id.clone(),
                agent_id: metadata.agent_id.clone(),
                turn_id: metadata.turn_id.clone(),
                ..Default::default()
            }),
            response_metadata: self.response_metadata.as_ref().map(|metadata| Metadata {
                session_id: metadata.session_id.clone(),
                agent_id: metadata.agent_id.clone(),
                turn_id: metadata.turn_id.clone(),
                served_model: metadata.served_model.clone(),
                ..Default::default()
            }),
            observed: ObservedCall {
                outcome: self.observed.outcome.clone(),
                request: Self::empty_request(),
                response: None,
            },
            fallback_usage: self.fallback_usage.clone(),
            annotations: CallAnnotations::default(),
        };
        if let Some(response) = &self.observed.response {
            stripped.preserve_usage(&response.usage);
        }
        if let Some(bytes) = self.sent_prompt_bytes() {
            stripped.record_sent_request(bytes);
        }
        stripped
    }

    fn preserve_usage(&mut self, response: &Usage) {
        if *response == Usage::default() {
            return;
        }
        let Some(outcome) = &mut self.observed.outcome.usage else {
            self.observed.outcome.usage = Some(response.clone());
            return;
        };
        outcome.cost_details = outcome.cost_details.or(response.cost_details);
        if RecordedCost::from_provider(outcome).is_none() {
            if RecordedCost::from_provider(response).is_some() {
                outcome.provider_cost = response.provider_cost;
            } else if outcome != response {
                // Only the caller's rate table can tell which usage it can price.
                self.fallback_usage = Some(Box::new(response.clone()));
            }
        }
    }
}

/// Spend attributed to one activity category in a session.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct PhaseSpend {
    /// The call's highest-priority IR category. `None` covers calls without activity labels.
    pub phase: Option<Category>,
    /// Sum of charges supplied by providers, in USD.
    pub observed_usd: f64,
    /// Sum priced from recorded token usage when no provider charge was available, in USD.
    pub estimated_usd: f64,
    /// Number of calls with a provider charge, including explicit zeroes.
    pub observed_calls: u64,
    /// Number of calls priced from the catalog.
    pub estimated_calls: u64,
    /// Number of recorded calls with insufficient usage or pricing.
    pub unknown_calls: u64,
}

/// The model pool is the ordered list declared by the host at session creation.
/// Each observed call retains the model actually selected.
#[derive(Clone)]
pub struct SessionState {
    session_id: String,
    /// Models offered to the router.
    pub model_pool: Vec<ModelId>,
    calls: Vec<SessionCall>,
    trajectory: Option<TrajectoryHistory>,
}

impl SessionState {
    /// Start a history owned by the host.
    pub fn new(session_id: impl Into<String>, model_pool: Vec<ModelId>) -> Self {
        Self {
            session_id: session_id.into(),
            model_pool,
            calls: Vec::new(),
            trajectory: Some(TrajectoryHistory::default()),
        }
    }

    /// Start a history that records call metadata and usage without building
    /// trajectory annotations.
    pub fn new_without_trajectory(session_id: impl Into<String>, model_pool: Vec<ModelId>) -> Self {
        Self {
            session_id: session_id.into(),
            model_pool,
            calls: Vec::new(),
            trajectory: None,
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
        call.annotations = self
            .trajectory
            .as_mut()
            .map_or_else(CallAnnotations::default, |trajectory| {
                trajectory.annotate(&call, call_index)
            });
        self.calls.push(call);
        Ok(&self.calls[call_index])
    }

    /// Completed calls in append order.
    pub fn calls(&self) -> &[SessionCall] {
        &self.calls
    }

    /// Group completed calls by their IR activity category, with one charge per call.
    /// The existing category priority resolves calls with several activity labels.
    /// Pass a rate table to estimate charges from recorded usage and provider model IDs.
    pub fn spend_by_phase(&self, pricing: Option<&Pricing>) -> Vec<PhaseSpend> {
        let mut phases = BTreeMap::new();
        for call in self.calls() {
            let phase = call.annotations().states.iter().copied().min();
            let spend = phases.entry(phase).or_insert_with(|| PhaseSpend {
                phase,
                ..PhaseSpend::default()
            });
            match call.priced_spend(pricing) {
                Some(RecordedCost {
                    usd,
                    source: CostSource::ProviderReported,
                }) => {
                    spend.observed_usd += usd;
                    spend.observed_calls += 1;
                }
                Some(RecordedCost {
                    usd,
                    source: CostSource::Estimated,
                }) => {
                    spend.estimated_usd += usd;
                    spend.estimated_calls += 1;
                }
                None => spend.unknown_calls += 1,
            }
        }
        phases.into_values().collect()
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
