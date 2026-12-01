// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cost queries and trajectory capture for a host-owned session history.

mod prediction;
pub use prediction::{ComplexityLabel, CostPrediction, HealthLabel, PredictionHorizon};

use std::{collections::BTreeMap, ops::RangeInclusive};

// Re-export the types used at the session boundary so hosts can import them together.
pub use crate::{CallCost, CostSource, Pricing, RecordedCost};
pub use switchyard_protocol::{
    CallDeploymentMetrics, Harness, HarnessCapabilities, InputCacheUsage, LlmRequest, Message,
    Metadata, Model, ModelCallObservation, ModelCapabilities, ModelId, ModelInfraSignals, PoolLoad,
    Request, Response, SessionCall, SessionMismatch, SessionState, ToolCall,
    TrajectoryArtifactState, TrajectoryExecutionState, TrajectoryIr, Usage,
};

/// Generate trajectory IR from the conversation in a normalized request.
/// The host can capture before dispatch and attach the result after the call completes.
/// A future version will require a snapshot for every recorded call.
pub fn capture_ir_snapshot(
    request: &LlmRequest,
    generate: impl FnOnce(&[Message]) -> TrajectoryIr,
) -> TrajectoryIr {
    generate(&request.messages)
}

/// Spend observed on one completed call.
pub trait SessionCallCostExt {
    /// Read the charge already reported by the provider.
    fn spend(&self) -> CallCost;
}

impl SessionCallCostExt for SessionCall {
    fn spend(&self) -> CallCost {
        CallCost {
            cost: self
                .outcome
                .usage
                .as_ref()
                .and_then(RecordedCost::from_provider),
            ..CallCost::default()
        }
    }
}

/// Cost queries over the completed calls owned by the host.
pub trait SessionCostExt {
    /// Borrow completed calls in an inclusive range, including the latest call.
    fn snapshot(&self, range: RangeInclusive<usize>) -> Option<&[SessionCall]>;

    /// Group that range by phase, falling back to stage. Unlabeled calls share the None group.
    fn snapshot_by_phase(
        &self,
        range: RangeInclusive<usize>,
    ) -> Option<BTreeMap<Option<&str>, Vec<&SessionCall>>>;

    /// Request prediction labels at the current session boundary.
    fn predict_cost(&self, horizon: PredictionHorizon) -> CostPrediction;
}

impl SessionCostExt for SessionState {
    fn snapshot(&self, range: RangeInclusive<usize>) -> Option<&[SessionCall]> {
        if range.is_empty() {
            return None;
        }
        self.calls().get(range)
    }

    fn snapshot_by_phase(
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

    fn predict_cost(&self, horizon: PredictionHorizon) -> CostPrediction {
        CostPrediction {
            horizon,
            health: None,
            derived_complexity: None,
        }
    }
}
