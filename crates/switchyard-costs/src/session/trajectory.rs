// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trajectory IR placeholders and the request-based capture API.

use serde::{Deserialize, Serialize};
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

/// Placeholder for the per-call trajectory snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryIr {}

/// Placeholder for the trajectory's artifact evidence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryArtifactState {}

/// Placeholder for the trajectory's execution evidence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryExecutionState {}
