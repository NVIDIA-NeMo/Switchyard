// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harness and model capabilities, model identities, and observations from model calls.

use std::borrow::Borrow;
use std::fmt;
use std::ops::Deref;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{ModelInfraSignals, Usage};

/// The harness driving a session.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Harness {
    /// Host-supplied harness identifier.
    pub id: String,
    /// Configuration in effect at session creation.
    pub capabilities: HarnessCapabilities,
}

/// Host-declared harness configuration. An absent field is unknown.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HarnessCapabilities {
    /// Harness version when known.
    pub version: Option<String>,
    /// Names of tools enabled for the session.
    pub tools: Option<Vec<String>>,
}

impl<T: Into<String>> From<T> for Harness {
    fn from(id: T) -> Self {
        Self {
            id: id.into(),
            capabilities: HarnessCapabilities::default(),
        }
    }
}

/// A candidate in the session's model pool.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Model {
    /// Identifier used to match a completed call to this candidate.
    pub id: ModelId,
    /// Features declared by the host.
    pub capabilities: ModelCapabilities,
}

/// Model features recorded in session history. An absent value is unknown.
/// Add future model features here as the session metadata schema expands.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelCapabilities {
    /// Host-declared model family, such as "Llama" or "Qwen".
    pub model_family: Option<String>,
    /// Maximum context length in tokens.
    pub context_window: Option<u32>,
    /// Total number of parameters, including all experts for a mixture-of-experts model.
    pub parameter_count: Option<u64>,
}

impl<T: Into<ModelId>> From<T> for Model {
    fn from(id: T) -> Self {
        Self {
            id: id.into(),
            capabilities: ModelCapabilities::default(),
        }
    }
}

/// A model name used in a request or routing decision.
///
/// It can name a provider model, such as `"openai/gpt-oss-20b"`. It can also name a
/// Switchyard route, such as `"switchyard/random"`.
///
/// The runner routes on target names from server config, such as `"capable"`, and sends
/// each target's provider model upstream.
///
/// This type acts like a string. It can be printed, compared, and saved as a JSON string.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ModelId(String);

/// Forwards to the wrapped string rather than deriving, so `{:?}` renders `"gpt-4"`
/// instead of `ModelId("gpt-4")`.
impl fmt::Debug for ModelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0, formatter)
    }
}

impl ModelId {
    /// Wraps a model identifier.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// The identifier as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Unwraps to the owned identifier.
    pub fn into_string(self) -> String {
        self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Deref for ModelId {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for ModelId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Lets a `HashMap<ModelId, _>` or `HashSet<ModelId>` be looked up by `&str`, so
/// callers holding a borrowed id do not have to allocate one to query.
impl Borrow<str> for ModelId {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl From<String> for ModelId {
    fn from(id: String) -> Self {
        Self(id)
    }
}

impl From<&str> for ModelId {
    fn from(id: &str) -> Self {
        Self(id.to_string())
    }
}

/// Mirrors `From<&str> for String`, so a borrowed id reaches an owning
/// `impl Into<ModelId>` parameter without an explicit clone.
impl From<&ModelId> for ModelId {
    fn from(id: &ModelId) -> Self {
        id.clone()
    }
}

impl From<ModelId> for String {
    fn from(id: ModelId) -> Self {
        id.0
    }
}

impl From<&ModelId> for String {
    fn from(id: &ModelId) -> Self {
        id.0.clone()
    }
}

// Comparison against bare strings, in both directions, so an id can be checked
// against a literal or a configured name without wrapping either side.
// This is likely excessive. We can reduce when things settle.

impl PartialEq<str> for ModelId {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for ModelId {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl PartialEq<String> for ModelId {
    fn eq(&self, other: &String) -> bool {
        &self.0 == other
    }
}

impl PartialEq<ModelId> for str {
    fn eq(&self, other: &ModelId) -> bool {
        self == other.0
    }
}

impl PartialEq<ModelId> for &str {
    fn eq(&self, other: &ModelId) -> bool {
        *self == other.0
    }
}

impl PartialEq<ModelId> for String {
    fn eq(&self, other: &ModelId) -> bool {
        self == &other.0
    }
}

/// A model call outcome observed by the client or finalized by the host.
/// For a live stream, the client can report a successful dispatch before the stream ends.
#[derive(Clone, Debug)]
pub struct ModelCallObservation {
    /// Model selected for the completed call.
    pub selected_model: ModelId,
    /// Whether the call succeeded at the observation point.
    pub is_success: bool,
    /// Elapsed time through the observation point.
    pub duration: Duration,
    /// Normalized usage available at the observation point.
    pub usage: Option<Usage>,
}

/// Serving-pool measurements for the selected model at the call boundary.
#[derive(Clone, Debug, Default)]
pub struct CallDeploymentMetrics {
    /// Scheduler queue depths, running requests, and host-local in-flight count.
    pub scheduler: Option<ModelInfraSignals>,
    /// Fraction of GPU time busy, from 0 to 1.
    pub gpu_utilization: Option<f64>,
    /// Fraction of KV-cache capacity occupied, from 0 to 1.
    pub kv_cache_utilization: Option<f64>,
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn it_behaves_like_the_string_it_wraps() {
        let id = ModelId::new("openai/gpt-oss-20b");

        assert_eq!(id.to_string(), "openai/gpt-oss-20b");
        assert_eq!(id, "openai/gpt-oss-20b");
        assert_eq!("openai/gpt-oss-20b", id);
        assert!(id.starts_with("openai/"));
        assert_eq!(takes_str(&id), "openai/gpt-oss-20b");
    }

    /// Deref coercion means an `&ModelId` reaches a `&str` parameter unchanged.
    fn takes_str(model: &str) -> &str {
        model
    }

    #[test]
    fn a_map_of_ids_is_queryable_by_str() {
        let by_model = HashMap::from([(ModelId::new("aws/anthropic/claude-opus-4-5"), 1)]);

        assert_eq!(by_model.get("aws/anthropic/claude-opus-4-5"), Some(&1));
    }

    #[test]
    fn it_serializes_as_a_bare_string() -> serde_json::Result<()> {
        let id = ModelId::new("openai/gpt-oss-20b");

        let json = serde_json::to_string(&id)?;
        assert_eq!(json, "\"openai/gpt-oss-20b\"");
        assert_eq!(serde_json::from_str::<ModelId>(&json)?, id);
        Ok(())
    }
}
