// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Predictions based on the completed calls in a session.
//!
//! The request selects the horizon and method. Each method turns session evidence
//! into the same prediction fields, so pricing and routing can use the result
//! without knowing how it was estimated.

mod calibration;

use serde::{Deserialize, Serialize};

use super::{ModelId, SessionState, Usage};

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

/// Technique selected by the caller, independent of the prediction horizon.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PredictionMethod {
    /// Estimate usage from measured prompt sizes and token counts in this session.
    CalibrationSamples,
}

/// Inputs available at the session's current call boundary.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub enum PredictionRequest<'a> {
    /// Request session-level labels for the given horizon.
    Horizon(PredictionHorizon),
    /// Request a usage prediction for the next call on a candidate target.
    NextCall {
        /// Agent whose cache history to use. `None` selects the root agent.
        agent_id: Option<&'a str>,
        /// Route target used to match completed calls in the session.
        target: &'a ModelId,
        /// Prompt size measured by [`crate::session::prompt_bytes`].
        prompt_bytes: u64,
        /// Technique to use for this prediction.
        method: PredictionMethod,
    },
}

impl From<PredictionHorizon> for PredictionRequest<'_> {
    fn from(horizon: PredictionHorizon) -> Self {
        Self::Horizon(horizon)
    }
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

/// Predictions available for the requested horizon.
/// Obtain this from [`SessionState::predict_cost`] and match fields with `..`
/// so the result can gain new prediction fields over time.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CostPrediction {
    pub horizon: PredictionHorizon,
    pub health: Option<HealthLabel>,
    pub derived_complexity: Option<ComplexityLabel>,
    /// Predicted token usage when the request and session samples support it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsagePrediction>,
}

/// Estimated token counts for the next call to one model.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct UsagePrediction {
    /// Total prompt tokens, including predicted cache reads.
    input: u64,
    /// Prompt tokens the target would need to process again.
    uncached: u64,
    /// Estimated generated tokens, when the target has enough reported output.
    pub output: Option<u64>,
    /// Estimated cache writes, included in uncached input.
    cache_write: u64,
    /// Estimated cache writes billed at the one-hour rate.
    cache_write_1h: u64,
    /// Number of measured prompts used when the method calibrates input size.
    #[serde(skip_serializing_if = "Option::is_none")]
    size_samples: Option<usize>,
    /// Number of matching stays or returns used when calibrating cache reuse.
    #[serde(skip_serializing_if = "Option::is_none")]
    reuse_samples: Option<usize>,
}

#[derive(Deserialize)]
#[serde(remote = "UsagePrediction")]
struct UsagePredictionFields {
    input: u64,
    uncached: u64,
    output: Option<u64>,
    cache_write: u64,
    cache_write_1h: u64,
    size_samples: Option<usize>,
    reuse_samples: Option<usize>,
}

impl<'de> Deserialize<'de> for UsagePrediction {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let usage = UsagePredictionFields::deserialize(deserializer)?;
        // Each nested count is a subset of the previous one. Pricing uses their differences.
        if usage.uncached > usage.input
            || usage.cache_write > usage.uncached
            || usage.cache_write_1h > usage.cache_write
        {
            return Err(serde::de::Error::custom(
                "invalid predicted cache token counts",
            ));
        }
        Ok(usage)
    }
}

impl UsagePrediction {
    /// Returns usage for pricing. Set `include_output` to false to price only input.
    pub fn usage(&self, include_output: bool) -> Usage {
        let mut cache =
            Usage::cache_details(Some(self.input - self.uncached), Some(self.cache_write));
        if let Some(cache) = &mut cache {
            cache.cache_creation_1h_input_tokens = Some(self.cache_write_1h);
        }
        Usage {
            input_tokens: Some(self.uncached - self.cache_write),
            output_tokens: if include_output { self.output } else { Some(0) },
            cache,
            ..Usage::default()
        }
    }
}

impl SessionState {
    /// Request predictions at the current session boundary. A bare horizon requests labels.
    /// Usage stays unset when the method lacks evidence for that target.
    pub fn predict_cost<'a>(&self, request: impl Into<PredictionRequest<'a>>) -> CostPrediction {
        let (horizon, usage) = match request.into() {
            PredictionRequest::Horizon(horizon) => (horizon, None),
            PredictionRequest::NextCall {
                agent_id,
                target,
                prompt_bytes,
                method,
            } => {
                let usage = match method {
                    PredictionMethod::CalibrationSamples => {
                        self.predict_usage(agent_id, target, prompt_bytes)
                    }
                };
                (PredictionHorizon::NextCall, usage)
            }
        };
        CostPrediction {
            horizon,
            health: None,
            derived_complexity: None,
            usage,
        }
    }
}
