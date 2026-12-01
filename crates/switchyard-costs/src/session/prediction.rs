// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prediction horizons and labels exposed by the session API.

use serde::{Deserialize, Serialize};

use super::SessionState;

/// Work covered by a prediction from the current session boundary.
/// Additional horizons can be added as prediction methods evolve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionHorizon {
    /// The next harness model call.
    NextCall,
    /// All remaining work through task completion, including the next call.
    EndOfTask,
}

/// Session health. The binary label set can expand as predictors evolve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthLabel {
    Healthy,
    Unhealthy,
}

/// Derived task complexity. The binary label set can expand as predictors evolve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComplexityLabel {
    Low,
    High,
}

/// Labels stay unset until a predictor supplies them for the requested horizon.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CostPrediction {
    pub horizon: PredictionHorizon,
    pub health: Option<HealthLabel>,
    pub derived_complexity: Option<ComplexityLabel>,
}

impl SessionState {
    /// Request prediction labels at the current session boundary.
    pub fn predict_cost(&self, horizon: PredictionHorizon) -> CostPrediction {
        CostPrediction {
            horizon,
            health: None,
            derived_complexity: None,
        }
    }
}
