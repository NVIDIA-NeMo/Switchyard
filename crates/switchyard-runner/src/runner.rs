// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Named route table and server-facing route metadata.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use libsy::RoutingOutcome;
use serde_json::Value;
use switchyard_costs::Pricing;
use switchyard_llm_client::TranslatingLlmClient;
use switchyard_protocol::{ModelId, WireFormat};

use crate::config;
use crate::{ModelCapabilities, Route, RunnerError};

/// Immutable named route table.
#[derive(Clone)]
pub struct Runner {
    routes: Vec<(ModelId, Route)>,
    fallback_base_url: Option<String>,
    provider_api_keys: Vec<String>,
    model_properties_probes: BTreeMap<ModelId, ModelPropertiesProbe>,
}

/// Borrowed model metadata returned while listing routes.
pub struct ModelInfo<'a> {
    pub id: &'a ModelId,
    pub algorithm: &'a str,
    pub capabilities: ModelCapabilities,
    pub config_toml: Option<&'a str>,
}

/// Fully resolved routing decision.
pub struct DecisionDescription {
    pub selected: DecisionTarget,
    pub fallbacks: Vec<DecisionTarget>,
    /// Metadata the algorithm attached to the routing outcome, if any.
    pub metadata: Option<libsy::OutcomeMetadata>,
}

/// Non-secret configured target details returned by the decision endpoint.
#[derive(Clone)]
pub struct DecisionTarget {
    pub target: String,
    pub model: ModelId,
    pub format: WireFormat,
    pub base_url: String,
    pub extra_body: BTreeMap<String, Value>,
    /// Effort the target forces, so a caller that dispatches the call itself can apply it.
    pub reasoning_effort: Option<String>,
    /// Rewrites caller effort when a decision consumer dispatches the request.
    pub reasoning_effort_map: BTreeMap<String, String>,
}

#[derive(Clone)]
pub(crate) struct ModelPropertiesProbe {
    pub(crate) model: ModelId,
    pub(crate) format: WireFormat,
    pub(crate) client: Arc<TranslatingLlmClient>,
}

/// Metadata for one completion target within a configured route.
pub struct CompletionTargetBinding<'a> {
    /// Route owning this target.
    pub route_id: &'a ModelId,
    /// Routing target alias.
    pub target_id: &'a ModelId,
    /// Upstream provider model ID rewritten onto outgoing requests.
    pub provider_model: &'a ModelId,
    /// Physical serving-pool identity (`client` + `provider_model`).
    pub serving_pool: ModelId,
}

impl Runner {
    /// Loads and validates a version-1 deployment TOML file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, RunnerError> {
        config::load_runner(path)
    }

    /// Loads and validates a version-1 deployment TOML document.
    ///
    /// Use [`Self::load`] when the deployment is stored in a file.
    pub fn from_toml(source: &str) -> Result<Self, RunnerError> {
        config::runner_from_toml(source)
    }

    /// Builds a runner from named routes in caller-provided order.
    /// Pre-condition: There must be at least one route.
    pub fn new(routes: Vec<(ModelId, Route)>) -> Self {
        Self {
            routes,
            fallback_base_url: None,
            provider_api_keys: Vec::new(),
            model_properties_probes: BTreeMap::new(),
        }
    }

    /// Registers deployment-owned API keys for serving-surface output redaction.
    /// TOML loading registers these automatically; programmatic hosts must supply them.
    pub fn with_provider_api_keys(mut self, keys: Vec<String>) -> Self {
        self.provider_api_keys = keys;
        self
    }

    /// Returns deployment-owned secrets for serving-surface output redactors.
    pub fn provider_api_keys(&self) -> &[String] {
        &self.provider_api_keys
    }

    pub(crate) fn with_fallback_url(mut self, fallback_base_url: Option<String>) -> Self {
        self.fallback_base_url = fallback_base_url;
        self
    }

    pub(crate) fn with_model_properties_probes(
        mut self,
        probes: BTreeMap<ModelId, ModelPropertiesProbe>,
    ) -> Self {
        self.model_properties_probes = probes;
        self
    }

    /// Returns the route registered for a model.
    pub fn route(&self, model: &str) -> Option<&Route> {
        self.routes
            .iter()
            .find(|(id, _)| id.as_str() == model)
            .map(|(_, route)| route)
    }

    /// Returns the `(target_key, serving_pool_id)` pairs for targets serving `provider_model`.
    pub fn targets_for_provider_model(&self, provider_model: &ModelId) -> Vec<(ModelId, ModelId)> {
        let mut matched = std::collections::BTreeSet::new();
        for (_, route) in &self.routes {
            for (target_id, target) in route.decision_targets() {
                if &target.model == provider_model {
                    let pool = route
                        .models()
                        .serving_pool(target_id)
                        .cloned()
                        .unwrap_or_else(|| {
                            libsy::RuntimeModels::serving_pool_id(&target.base_url, &target.model)
                        });
                    matched.insert((target_id.clone(), pool));
                }
            }
        }
        matched.into_iter().collect()
    }

    /// Whether any configured route enables infrastructure spillover policy.
    pub fn has_infra(&self) -> bool {
        self.routes.iter().any(|(_, route)| route.has_infra())
    }

    /// Whether any route registers `target` as a routing target key.
    pub fn has_target(&self, target: &ModelId) -> bool {
        self.routes
            .iter()
            .any(|(_, route)| route.decision_targets().any(|(id, _)| id == target))
    }

    /// Lists completion targets across all configured routes alongside their serving-pool identities.
    pub fn completion_target_bindings(&self) -> Vec<CompletionTargetBinding<'_>> {
        let mut out = Vec::new();
        for (route_id, route) in &self.routes {
            for (target_id, target) in route.decision_targets() {
                if !route.is_completion_target(target_id) {
                    continue;
                }
                let serving_pool = route
                    .models()
                    .serving_pool(target_id)
                    .cloned()
                    .unwrap_or_else(|| {
                        libsy::RuntimeModels::serving_pool_id(&target.base_url, &target.model)
                    });
                out.push(CompletionTargetBinding {
                    route_id,
                    target_id,
                    provider_model: &target.model,
                    serving_pool,
                });
            }
        }
        out
    }

    /// Shares the deployment's rate table with its routing algorithms.
    pub fn set_pricing(&mut self, pricing: Arc<Pricing>) {
        for (_, route) in &mut self.routes {
            route.set_pricing(Arc::clone(&pricing));
        }
    }

    /// Iterates over configured routes in caller-provided order.
    pub fn models(&self) -> impl Iterator<Item = ModelInfo<'_>> {
        self.routes.iter().map(|(id, route)| ModelInfo {
            id,
            algorithm: route.algorithm_name(),
            capabilities: route.capabilities().clone(),
            config_toml: route.config_toml(),
        })
    }

    /// Reads one route's configured local backend properties without exposing its credentials.
    pub async fn model_properties(&self, model: &str, timeout: Duration) -> Option<Value> {
        let probe = self.model_properties_probes.get(model)?;
        probe
            .client
            .get_model_properties(&probe.model, probe.format, timeout)
            .await
            .ok()
    }

    /// Returns the validated API root used for unmatched HTTP requests.
    pub fn fallback_base_url(&self) -> Option<&str> {
        self.fallback_base_url.as_deref()
    }

    /// Resolves an outcome to configured target names and non-secret client settings.
    pub fn describe_decision(
        &self,
        model: &ModelId,
        outcome: &RoutingOutcome,
    ) -> Option<DecisionDescription> {
        let route = self.route(model.as_str())?;
        let resolve = |selected: &ModelId| {
            let mut target = route.decision_target(selected)?;
            let mut url = reqwest::Url::parse(&target.base_url).ok()?;
            let query: Vec<_> = url
                .query_pairs()
                .filter(|(name, _)| !matches!(name.as_ref(), "key" | "api_key"))
                .map(|(name, value)| (name.into_owned(), value.into_owned()))
                .collect();
            if query.len() != url.query_pairs().count() {
                url.set_query(None);
                if !query.is_empty() {
                    url.query_pairs_mut().extend_pairs(query);
                }
                // Only the returned metadata changes; inference still needs its credentials.
                target.base_url = url.into();
            }
            Some(target)
        };
        let mut model_ids = outcome.selected_model_ids.iter();
        Some(DecisionDescription {
            selected: resolve(model_ids.next()?)?,
            fallbacks: model_ids.map(resolve).collect::<Option<Vec<_>>>()?,
            metadata: outcome.metadata.clone(),
        })
    }
}
