// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One configured algorithm and the clients that serve its targets.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use libsy::{Algorithm, RoutingOutcome, RuntimeModels};
use serde_json::Value;
use switchyard_costs::Pricing;
use switchyard_llm_client::{
    AuxiliaryOperation, ClientRouter, RunObserver, SessionCallObserver, TranslatingLlmClient,
};
use switchyard_protocol::{
    Category, LlmClientError, ModelId, Request, Response, RoutedLlmClient, WireFormat,
};

use crate::config::EligibleLanes;
use crate::eligibility::{EligibilityPolicy, has_target_requirements};
use crate::{CallerAuthKind, DecisionTarget, RunnerError};

/// Capabilities declared for one route.
///
/// `GET /v1/models` includes `context_window`, `tool_calling`, `vision`, and
/// `supported_reasoning_efforts` in each standard `data` entry. Unset
/// `context_window` appears as `null`; unset `tool_calling` and `vision`
/// appear as `true` and `false`; unset `reasoning_levels` appears as `null`.
/// The server rejects tool inputs, reasoning controls, or images when the
/// corresponding declaration disables them for the selected route.
#[derive(Clone)]
pub struct ModelCapabilities {
    pub context_window: Option<u32>,
    pub tool_calling: bool,
    /// Reasoning efforts the route accepts. `None` accepts any effort; an empty list
    /// rejects all reasoning controls.
    pub reasoning_levels: Option<Vec<String>>,
    /// Whether the routed model accepts image input, as declared in config.
    pub vision: Option<bool>,
}

impl Default for ModelCapabilities {
    fn default() -> Self {
        Self {
            context_window: None,
            tool_calling: true,
            reasoning_levels: None,
            vision: None,
        }
    }
}

/// Exact upstream model and client used for an auxiliary provider operation.
#[derive(Clone)]
pub struct AuxiliaryTarget {
    pub model: ModelId,
    pub client: Arc<TranslatingLlmClient>,
}

/// A configured algorithm and the per-target clients its calls resolve through.
pub(crate) struct ExecutionLane {
    algorithm: Arc<dyn Algorithm>,
    // Resolves each offloaded call to the client configured for the target the algorithm
    // selected. A route is a synthetic model with no upstream of its own, so this is a
    // per-target lookup, never one client serving the whole route.
    clients: ClientRouter,
    anthropic_auxiliary_target: Option<AuxiliaryTarget>,
    responses_auxiliary_target: Option<AuxiliaryTarget>,
    models: Arc<RuntimeModels>,
}

impl ExecutionLane {
    pub(crate) fn new(
        algorithm: Arc<dyn Algorithm>,
        clients: ClientRouter,
        anthropic_auxiliary_target: Option<AuxiliaryTarget>,
        responses_auxiliary_target: Option<AuxiliaryTarget>,
        models: RuntimeModels,
    ) -> Self {
        Self {
            algorithm,
            clients,
            anthropic_auxiliary_target,
            responses_auxiliary_target,
            models: Arc::new(models),
        }
    }
}

struct EligibilityExecution {
    policy: EligibilityPolicy,
    lanes: EligibleLanes,
}

/// One System One post in passthrough order.
///
/// `bearer` is the target client's configured key. When `bearer` is absent, the server
/// forwards the caller's `Authorization` header only if `forward_auth` is true.
pub struct SystemOneHop {
    /// Provider model id written into the outbound `model` field.
    pub model: ModelId,
    /// Configured API root, usually ending in `/v1`.
    pub base_url: String,
    /// Configured bearer token, when the llm client sets `api_key_env`.
    pub bearer: Option<String>,
    /// Whether this hop forwards the caller's `Authorization` header.
    pub forward_auth: bool,
    /// Extra headers from the target's llm client.
    pub extra_headers: BTreeMap<String, String>,
    /// Same-target retries after a retryable failure, from the llm client's `max_retries`.
    pub max_retries: u32,
    /// Bound for this post, from the llm client's `timeout_ms`.
    pub timeout: Duration,
    /// Whether a 429 after same-hop retries failovers to the next target.
    pub fallback_on_rate_limit: bool,
}

/// A configured route with optional target eligibility checks.
#[derive(Clone)]
pub struct Route {
    standard: Arc<ExecutionLane>,
    eligibility: Option<Arc<EligibilityExecution>>,
    targets: Arc<HashMap<ModelId, DecisionTarget>>,
    /// Bearer tokens for target names, loaded from each llm client's `api_key_env`.
    bearers: Arc<HashMap<ModelId, String>>,
    /// Target names whose llm client sets `forward_auth`.
    forward_auth: Arc<HashSet<ModelId>>,
    /// Extra headers keyed by target name, loaded from each llm client's `extra_headers`.
    extra_headers: Arc<HashMap<ModelId, BTreeMap<String, String>>>,
    /// Same-target retry counts keyed by target name, loaded from each llm client's `max_retries`.
    max_retries: Arc<HashMap<ModelId, u32>>,
    /// Per-target post bounds, loaded from each llm client's `timeout_ms`.
    timeouts: Arc<HashMap<ModelId, Duration>>,
    /// Whether each target failovers on HTTP 429 after same-hop retries.
    fallback_on_rate_limit: Arc<HashMap<ModelId, bool>>,
    /// Raw System One HTTP client. Redirects stay off.
    system_one_client: switchyard_llm_client::SystemOnePassthroughClient,
    caller_auth: Option<CallerAuthKind>,
    capabilities: ModelCapabilities,
    infra: Option<libsy::InfraPolicy>,
    classifier_mode: Option<crate::ClassifierMode>,
    /// Shared override for this route and any of its eligible lanes.
    pricing: Option<Arc<Pricing>>,
    /// TOML excerpt for this route and the targets it uses, when loaded from TOML.
    config_toml: Option<Arc<str>>,
}

/// The selected model and untouched response produced by a route execution.
pub struct RunOutput {
    pub selected_model: ModelId,
    pub response: Response,
}

impl Route {
    /// Creates a fully configured execution route.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        algorithm: Arc<dyn Algorithm>,
        clients: ClientRouter,
        caller_auth: Option<CallerAuthKind>,
        capabilities: ModelCapabilities,
        anthropic_auxiliary_target: Option<AuxiliaryTarget>,
        responses_auxiliary_target: Option<AuxiliaryTarget>,
        targets: Vec<DecisionTarget>,
        models: RuntimeModels,
    ) -> Self {
        let models = models.with_provider_models(
            targets
                .iter()
                .map(|target| (ModelId::from(target.target.as_str()), target.model.clone()))
                .collect(),
        );
        Self::from_lane(
            ExecutionLane::new(
                algorithm,
                clients,
                anthropic_auxiliary_target,
                responses_auxiliary_target,
                models,
            ),
            caller_auth,
            capabilities,
            targets,
        )
    }

    pub(crate) fn from_lane(
        lane: ExecutionLane,
        caller_auth: Option<CallerAuthKind>,
        capabilities: ModelCapabilities,
        targets: Vec<DecisionTarget>,
    ) -> Self {
        let targets = targets
            .into_iter()
            .map(|target| (ModelId::from(target.target.as_str()), target))
            .collect();
        Self {
            standard: Arc::new(lane),
            eligibility: None,
            targets: Arc::new(targets),
            bearers: Arc::new(HashMap::new()),
            forward_auth: Arc::new(HashSet::new()),
            extra_headers: Arc::new(HashMap::new()),
            max_retries: Arc::new(HashMap::new()),
            timeouts: Arc::new(HashMap::new()),
            fallback_on_rate_limit: Arc::new(HashMap::new()),
            system_one_client: switchyard_llm_client::SystemOnePassthroughClient::new(),
            caller_auth,
            capabilities,
            infra: None,
            classifier_mode: None,
            pricing: None,
            config_toml: None,
        }
    }

    /// Stores bearer tokens keyed by target name. A target with no entry sends no configured key.
    #[must_use]
    pub fn with_upstream_bearers(mut self, bearers: HashMap<ModelId, String>) -> Self {
        self.bearers = Arc::new(bearers);
        self
    }

    /// Stores target names whose llm client forwards the caller's credential.
    #[must_use]
    pub fn with_upstream_forward_auth(mut self, names: HashSet<ModelId>) -> Self {
        self.forward_auth = Arc::new(names);
        self
    }

    /// Stores extra headers keyed by target name.
    #[must_use]
    pub fn with_upstream_extra_headers(
        mut self,
        extra_headers: HashMap<ModelId, BTreeMap<String, String>>,
    ) -> Self {
        self.extra_headers = Arc::new(extra_headers);
        self
    }

    /// Stores same-target retry counts keyed by target name.
    #[must_use]
    pub fn with_upstream_max_retries(mut self, max_retries: HashMap<ModelId, u32>) -> Self {
        self.max_retries = Arc::new(max_retries);
        self
    }

    /// Stores each target's `timeout_ms`. A target with no entry has no post bound.
    #[must_use]
    pub fn with_upstream_timeouts(mut self, timeouts: HashMap<ModelId, Duration>) -> Self {
        self.timeouts = Arc::new(timeouts);
        self
    }

    /// Stores whether each target failovers on HTTP 429. A missing entry means true.
    #[must_use]
    pub fn with_upstream_fallback_on_rate_limit(
        mut self,
        fallback_on_rate_limit: HashMap<ModelId, bool>,
    ) -> Self {
        self.fallback_on_rate_limit = Arc::new(fallback_on_rate_limit);
        self
    }

    pub(crate) fn with_eligibility(
        mut self,
        policy: EligibilityPolicy,
        lanes: EligibleLanes,
    ) -> Self {
        self.eligibility = Some(Arc::new(EligibilityExecution { policy, lanes }));
        self
    }

    fn select_lane(&self, request: &Request) -> Result<Arc<ExecutionLane>, RunnerError> {
        if let Some(eligibility) = &self.eligibility {
            let required = eligibility.policy.admit(request)?;
            let lane = if required.required_labels().is_empty() {
                Arc::clone(&self.standard)
            } else {
                eligibility
                    .lanes
                    .select(required.required_labels(), &self.standard)?
            };
            tracing::debug!(
                switchyard.route = request.llm_request.model.as_deref().unwrap_or_default(),
                switchyard.algorithm = self.algorithm_name(),
                eligibility.required_label_count = required.required_labels().len(),
                "eligible targets selected"
            );
            return Ok(lane);
        }
        if has_target_requirements(request) {
            return Err(LlmClientError::InvalidRequest {
                message: "route does not accept target requirements".to_string(),
            }
            .into());
        }
        Ok(Arc::clone(&self.standard))
    }

    /// Returns the configured libsy algorithm name.
    pub fn algorithm_name(&self) -> &str {
        self.standard.algorithm.name()
    }

    /// Ordered System One calls for a passthrough route: the primary target, then `fallbacks`.
    ///
    /// Each target's llm client must set `timeout_ms`. Other algorithms have no fixed target order.
    /// The request is the same one an ordinary call would admit: host labels and task id select
    /// the lane, and the hops are that lane's targets in order.
    pub fn system_one_hops(&self, request: &Request) -> Result<Vec<SystemOneHop>, RunnerError> {
        if self.algorithm_name() != "passthrough" {
            return Err(RunnerError::Configuration {
                message: "system one proxy requires a passthrough route".to_string(),
                source: None,
            });
        }
        let lane = self.select_lane(request)?;
        let names = lane.models.models_for(&Category::Any);
        let mut hops = Vec::with_capacity(names.len());
        for name in names {
            let Some(target) = self.targets.get(name) else {
                return Err(RunnerError::Configuration {
                    message: "passthrough route is missing a target".to_string(),
                    source: None,
                });
            };
            let Some(timeout) = self.timeouts.get(name).copied() else {
                return Err(RunnerError::Configuration {
                    message: format!("system one target {name} requires timeout_ms"),
                    source: None,
                });
            };
            hops.push(SystemOneHop {
                model: target.model.clone(),
                base_url: target.base_url.clone(),
                bearer: self.bearers.get(name).cloned(),
                forward_auth: self.forward_auth.contains(name),
                extra_headers: self.extra_headers.get(name).cloned().unwrap_or_default(),
                max_retries: self
                    .max_retries
                    .get(name)
                    .copied()
                    .unwrap_or(switchyard_llm_client::DEFAULT_MAX_RETRIES),
                timeout,
                fallback_on_rate_limit: self
                    .fallback_on_rate_limit
                    .get(name)
                    .copied()
                    .unwrap_or(true),
            });
        }
        if hops.is_empty() {
            return Err(RunnerError::Configuration {
                message: "passthrough route has no targets".to_string(),
                source: None,
            });
        }
        Ok(hops)
    }

    /// Returns model-list capability metadata.
    pub fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    /// Returns the TOML configuration for this route and its targets, if loaded from TOML.
    pub fn config_toml(&self) -> Option<&str> {
        self.config_toml.as_deref()
    }

    pub(crate) fn with_config_toml(mut self, config_toml: Option<String>) -> Self {
        self.config_toml = config_toml.map(Arc::from);
        self
    }

    /// Returns the selected classifier mode, if configured by deployment TOML.
    pub fn classifier_mode(&self) -> Option<crate::ClassifierMode> {
        self.classifier_mode
    }

    pub(crate) fn with_classifier_mode(mut self, mode: Option<crate::ClassifierMode>) -> Self {
        self.classifier_mode = mode;
        self
    }

    /// Returns the forwarded caller credential family.
    pub fn caller_auth(&self) -> Option<CallerAuthKind> {
        self.caller_auth
    }

    /// Returns non-secret metadata for a configured LLM target, including judges.
    pub fn target(&self, selected: &ModelId) -> Option<&DecisionTarget> {
        self.targets.get(selected)
    }

    /// Resolves a selected model to this route's non-secret target metadata.
    pub(crate) fn decision_target(&self, model: &ModelId) -> Option<DecisionTarget> {
        self.target(model).cloned()
    }

    /// The provider model that serves `selected`, or `selected` itself when it names no
    /// target of this route.
    pub fn provider_model<'a>(&'a self, selected: &'a ModelId) -> &'a ModelId {
        self.targets
            .get(selected)
            .map(|target| &target.model)
            .unwrap_or(selected)
    }

    /// Returns the models grouped for the standard execution lane.
    pub fn models(&self) -> &RuntimeModels {
        &self.standard.models
    }

    pub(crate) fn set_pricing(&mut self, pricing: Arc<Pricing>) {
        self.pricing = Some(pricing);
    }

    fn routing_models(&self, lane: &ExecutionLane, request: &Request) -> Arc<RuntimeModels> {
        if let Some(pricing) = &self.pricing
            && lane.algorithm.tracks_calls(request)
        {
            return Arc::new((*lane.models).clone().with_pricing(Arc::clone(pricing)));
        }
        Arc::clone(&lane.models)
    }

    /// Rejects a caller format incompatible with forwarded credentials.
    pub fn check_caller_format(&self, input_format: WireFormat) -> Result<(), RunnerError> {
        if let Some(kind) = self.caller_auth
            && !kind.accepts(input_format)
        {
            return Err(RunnerError::IncompatibleCallerFormat(kind));
        }
        Ok(())
    }

    /// Executes the configured route without consuming or proxying streamed responses.
    pub async fn execute(
        &self,
        request: Request,
        observer: Option<RunObserver>,
    ) -> Result<RunOutput, RunnerError> {
        self.execute_with_session_observer(request, observer, None)
            .await
    }

    /// Executes a route and gives the host the finalized answer call to append to
    /// its session. For a streamed answer, drain the response to receive the call.
    pub async fn execute_with_session_observer(
        &self,
        request: Request,
        observer: Option<RunObserver>,
        session_observer: Option<SessionCallObserver>,
    ) -> Result<RunOutput, RunnerError> {
        let lane = self.select_lane(&request)?;
        let models = self.routing_models(&lane, &request);
        let (selected_model, response) = switchyard_llm_client::run_with_session_observer(
            Arc::clone(&lane.algorithm),
            lane.clients.clone(),
            request,
            models,
            observer,
            session_observer,
        )
        .await?;
        Ok(RunOutput {
            selected_model,
            response,
        })
    }

    /// Completes routing-time calls without serving a post-routing completion.
    pub async fn decide(&self, request: Request) -> Result<RoutingOutcome, RunnerError> {
        self.decide_with_observer(request, None).await
    }

    /// Completes routing and reports its completed model calls to the observer.
    pub async fn decide_with_observer(
        &self,
        request: Request,
        observer: Option<RunObserver>,
    ) -> Result<RoutingOutcome, RunnerError> {
        let lane = self.select_lane(&request)?;
        let models = self.routing_models(&lane, &request);
        switchyard_llm_client::decide_with_observer(
            Arc::clone(&lane.algorithm),
            lane.clients.clone(),
            request,
            models,
            observer,
        )
        .await
        .map_err(RunnerError::from)
    }

    pub(crate) fn with_infra(mut self, infra: Option<libsy::InfraPolicy>) -> Self {
        self.infra = infra;
        self
    }

    /// Apply the optional queue policy to a completed task decision.
    ///
    /// The host must hold its in-flight accounting lock through this call and the
    /// increment for the selected model. Ordinary `decide` leaves task routing unchanged.
    pub fn apply_infra(
        &self,
        outcome: &mut RoutingOutcome,
        signals: &switchyard_protocol::InfraSignals,
    ) -> Result<bool, RunnerError> {
        match &self.infra {
            Some(policy) => {
                let lane = self.select_lane(&outcome.request)?;
                if outcome.selected_model_ids.iter().any(|model| {
                    !lane
                        .models
                        .models_for(&switchyard_protocol::Category::Any)
                        .contains(model)
                }) {
                    return Err(LlmClientError::InvalidRequest {
                        message: "target requirements changed after the routing decision".into(),
                    }
                    .into());
                }
                policy
                    .apply(outcome, &lane.models, signals)
                    .map_err(Into::into)
            }
            None => Ok(false),
        }
    }

    /// Routes with a host-owned client for routing-time LLM calls, such as judges.
    ///
    /// The host owns transport, credentials, and target request settings. Configured
    /// HTTP clients, target prompts, and decision clients are not used on this path.
    /// Algorithm state is retained for each target setup. No post-routing completion
    /// is dispatched. Target eligibility still applies to the host-owned path.
    pub async fn decide_with_client(
        &self,
        request: Request,
        client: Arc<dyn RoutedLlmClient>,
    ) -> Result<RoutingOutcome, RunnerError> {
        let lane = self.select_lane(&request)?;
        switchyard_llm_client::decide(
            Arc::clone(&lane.algorithm),
            ClientRouter::single(client),
            request,
            Arc::clone(&lane.models),
        )
        .await
        .map_err(RunnerError::from)
    }

    /// Executes a model-bearing provider operation through a compatible target.
    pub async fn call_auxiliary(
        &self,
        request: Request,
        operation: AuxiliaryOperation,
    ) -> Result<Value, RunnerError> {
        let lane = self.select_lane(&request)?;
        let target = match operation {
            AuxiliaryOperation::AnthropicCountTokens => &lane.anthropic_auxiliary_target,
            AuxiliaryOperation::ResponsesInputTokens | AuxiliaryOperation::ResponsesCompact => {
                &lane.responses_auxiliary_target
            }
        }
        .as_ref()
        .ok_or(RunnerError::AuxiliaryUnsupported)?;
        target
            .client
            .call_auxiliary(&target.model, request, operation)
            .await
            .map_err(Into::into)
    }

    /// Posts a raw System One body through this route's passthrough hops.
    pub async fn proxy_system_one(
        &self,
        request: &Request,
        body: Value,
        caller_authorization: Option<&str>,
        clock: &dyn crate::SystemOneClock,
    ) -> Result<crate::SystemOneProxyResponse, RunnerError> {
        crate::system_one::proxy_system_one(
            self,
            &self.system_one_client,
            request,
            body,
            caller_authorization,
            clock,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use switchyard_protocol::{InfraSignals, Message, ModelInfraSignals, PoolLoad, Role};

    use super::*;
    use crate::{Runner, require_target_labels};

    const PASSTHROUGH: &str = "type = 'passthrough'\ntarget = 'fast'";

    fn config(algorithm: &str) -> String {
        let mut source = String::from(
            "schema_version = 1\n[llm_clients.primary]\nformat = 'openai_chat'\nbase_url = 'https://example.test/v1'\ntimeout_ms = 5000\n",
        );
        for name in ["fast", "capable", "judge"] {
            source.push_str(&format!(
                "\n[targets.{name}]\nid = '{name}'\nllm_client = 'primary'\nlabels = []\n\
                 [targets.approved_{name}]\nid = 'approved/{name}'\nllm_client = 'primary'\nlabels = ['private', 'customer_data']\n"
            ));
        }
        source.push_str(&format!(
            "\n[routes.test]\nid = 'route'\n{algorithm}\n\
             [routes.test.eligibility]\nscope = 'request'\n\
             [routes.test.eligibility.target_alternatives]\n"
        ));
        let spec: crate::AlgorithmSpec = toml::from_str(algorithm).expect("test algorithm");
        for target in spec.callable_target_names() {
            source.push_str(&format!("{target} = ['approved_{target}']\n"));
        }
        source
    }

    fn request(task: &str, labels: &[&str]) -> Request {
        let mut request = Request::default();
        request.metadata.get_or_insert_default().task_id = Some(task.into());
        require_target_labels(&mut request, labels).expect("trusted requirements");
        request
    }

    #[test]
    fn resolved_bindings_reuse_the_algorithm_and_standard_setup() {
        let source = config(PASSTHROUGH);
        let runner = Runner::from_toml(&source).expect("eligible route");
        let route = runner.route("route").expect("route");
        let cloned = route.clone();
        let private = route
            .select_lane(&request("one", &["private"]))
            .expect("private");
        let both = route
            .select_lane(&request("two", &["private", "customer_data"]))
            .expect("both labels");
        assert!(Arc::ptr_eq(&private, &both));
        assert!(Arc::ptr_eq(&private.algorithm, &both.algorithm));
        assert!(!Arc::ptr_eq(&private, &route.standard));
        assert_eq!(
            private.models.provider_model(&"approved_fast".into()),
            "approved/fast"
        );
        let shared = cloned
            .select_lane(&request("three", &["private"]))
            .expect("cloned route");
        assert!(Arc::ptr_eq(&private, &shared));

        let runner = Runner::from_toml(&source.replace("labels = []", "labels = ['private']"))
            .expect("standard models already approved");
        let route = runner.route("route").expect("route");
        let approved = route
            .select_lane(&request("one", &["private"]))
            .expect("approved");
        assert!(Arc::ptr_eq(&approved, &route.standard));
    }

    #[test]
    fn infra_rechecks_task_requirements_and_spills_only_to_approved_models() {
        let algorithm = "type = 'llm_classifier'\nclassifier_target = 'judge'\n\
            strong_target = 'capable'\nweak_target = 'fast'\nbase_threshold = 0.5";
        let source = format!(
            "{}\n[routes.test.infra]\nmax_signal_age_ms = 1000\n\
             min_waiting_requests = 4\nmax_capable_inflight = 2\n",
            config(algorithm).replace("scope = 'request'", "scope = 'task'")
        );
        let runner = Runner::from_toml(&source).expect("eligible queue policy");
        let route = runner.route("route").expect("route");
        let signals: InfraSignals = [
            ("fast", 8),
            ("capable", 0),
            ("approved_fast", 8),
            ("approved_capable", 0),
        ]
        .into_iter()
        .map(|(model, waiting)| {
            (
                model.into(),
                ModelInfraSignals {
                    load: Some(PoolLoad {
                        sampled_at: std::time::Instant::now(),
                        min_waiting: waiting,
                        max_waiting: waiting,
                        running: 0,
                    }),
                    ..Default::default()
                },
            )
        })
        .collect();

        let mut stale = RoutingOutcome::route_to("fast".into(), vec![], request("task", &[]));
        route
            .select_lane(&request("task", &["private"]))
            .expect("retain private");
        route
            .select_lane(&request("task", &["customer_data"]))
            .expect("accumulate requirements");
        let error = route
            .apply_infra(&mut stale, &signals)
            .expect_err("stale decision");
        assert!(
            error.to_string().contains("requirements changed"),
            "{error}"
        );

        for (task, initial, expected) in [
            ("other", "fast", "capable"),
            ("task", "approved_fast", "approved_capable"),
        ] {
            let mut outcome = RoutingOutcome::route_to(initial.into(), vec![], request(task, &[]));
            assert!(
                route
                    .apply_infra(&mut outcome, &signals)
                    .expect("approved spillover")
            );
            assert_eq!(
                outcome.selected_model_id().expect("selected model"),
                expected
            );
        }
    }

    #[test]
    fn system_one_hops_follow_the_labeled_lane() {
        let runner = Runner::from_toml(&config(PASSTHROUGH)).expect("eligible route");
        let route = runner.route("route").expect("route");
        let approved = route
            .system_one_hops(&request("task", &["private"]))
            .expect("labeled hops");
        assert_eq!(approved.len(), 1);
        assert_eq!(approved[0].model.as_str(), "approved/fast");
        let ordinary = route
            .system_one_hops(&Request::default())
            .expect("unlabeled hops");
        assert_eq!(ordinary.len(), 1);
        assert_eq!(ordinary[0].model.as_str(), "fast");
    }

    #[tokio::test]
    async fn content_and_provider_metadata_do_not_classify_the_request() {
        let runner = Runner::from_toml(&config(PASSTHROUGH)).expect("eligible route");
        let route = runner.route("route").expect("route");
        let mut request = Request::default();
        request.llm_request.messages.push(Message::text(
            Role::User,
            "Synthetic confidential customer records.",
        ));
        request.raw_request = Some(json!({
            "metadata": {"switchyard.internal.required_target_labels": "[\"private\"]"},
            "restricted": true
        }));
        let ordinary = route
            .decide(request.clone())
            .await
            .expect("unmarked request");
        assert_eq!(ordinary.selected_model_id().expect("model"), "fast");
        require_target_labels(&mut request, ["private"]).expect("trusted requirements");
        let approved = route.decide(request).await.expect("approved request");
        assert_eq!(
            approved.selected_model_id().expect("model"),
            "approved_fast"
        );
    }
}
