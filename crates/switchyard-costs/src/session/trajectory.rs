// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trajectory evidence captured from a normalized request.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use switchyard_protocol::{LlmRequest, Message};

/// Generate trajectory IR from the conversation in a normalized request.
/// The host can capture before dispatch and attach the result after the call completes.
/// A future version will require a snapshot for every recorded call.
pub fn capture_ir_snapshot(
    request: &LlmRequest,
    generate: impl FnOnce(&[Message]) -> TrajectoryIr,
) -> TrajectoryIr {
    generate(&request.messages)
}

/// State observed by the per-model-call trajectory producer at the call boundary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryIr {
    /// Number of model calls in the captured history. Zero is the initial state.
    pub after_model_call_index: usize,
    /// Accumulated artifact evidence.
    pub artifact_state: TrajectoryArtifactState,
    /// Tool activity through the observed message cutoff.
    pub execution_state: TrajectoryExecutionState,
}

/// Artifact evidence accumulated through the snapshot cutoff. Individual records and
/// additional artifact fields retain the producer's schema.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryArtifactState {
    /// Coverage reported by the trajectory producer.
    pub coverage: String,
    /// Whether the producer reconstructed the filesystem.
    pub filesystem_reconstructed: bool,
    /// Files or other targets observed in the trace.
    pub observed_targets: Vec<Map<String, Value>>,
    /// Observed verification attempts.
    pub verification_history: Vec<Map<String, Value>>,
    /// Observed artifact changes.
    pub changes: Vec<Map<String, Value>>,
    /// Evidence extracted from diffs.
    pub diff_observations: Vec<Map<String, Value>>,
    /// Edits requested by the agent.
    pub edit_requests: Vec<Map<String, Value>>,
    /// Additional fields supplied by the trajectory producer.
    #[serde(flatten)]
    pub additional: Map<String, Value>,
}

/// Tool activity visible at the snapshot boundary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryExecutionState {
    /// Calls issued in the observed interval.
    pub issued_tool_calls: Vec<Map<String, Value>>,
    /// Tool results received in the interval.
    pub result_updates: Vec<Map<String, Value>>,
    /// Most recent observed tool result.
    pub latest_result_state: Option<Map<String, Value>>,
    /// Issued calls still awaiting results.
    pub pending_tool_calls: Vec<Map<String, Value>>,
    /// Whether this interval includes a new tool result.
    pub has_new_result: bool,
    /// Additional fields supplied by the trajectory producer.
    #[serde(flatten)]
    pub additional: Map<String, Value>,
}
