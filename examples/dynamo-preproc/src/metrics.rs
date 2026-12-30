// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prometheus pool observations and process-local request accounting.

use anyhow::{Context, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use switchyard_protocol::{InfraSignals, ModelId, ModelInfraSignals, PoolLoad};
use switchyard_runner::{Route, Runner};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    endpoint: String,
    poll_interval_ms: u64,
    timeout_ms: u64,
    models: Vec<Model>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "snake_case")]
enum Engine {
    #[default]
    Sglang,
    Vllm,
}

impl Engine {
    const fn metric_names(self) -> (&'static str, &'static str) {
        match self {
            Self::Sglang => ("sglang:num_queue_reqs", "sglang:num_running_reqs"),
            Self::Vllm => ("vllm:num_requests_waiting", "vllm:num_requests_running"),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    #[serde(default)]
    model: Option<ModelId>,
    #[serde(default)]
    target: Option<ModelId>,
    /// Prometheus labels selecting the model pool.
    selector: String,
    #[serde(default)]
    engine: Engine,
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum PoolBinding<'a> {
    ProviderModel(&'a ModelId),
    Target(&'a ModelId),
}

impl Model {
    fn binding(&self) -> anyhow::Result<PoolBinding<'_>> {
        match (&self.model, &self.target) {
            (Some(id), None) if !id.as_str().trim().is_empty() => {
                Ok(PoolBinding::ProviderModel(id))
            }
            (None, Some(id)) if !id.as_str().trim().is_empty() => Ok(PoolBinding::Target(id)),
            _ => anyhow::bail!("each [[models]] entry must set either non-empty model or target"),
        }
    }

    fn label(&self) -> &str {
        self.model
            .as_deref()
            .or(self.target.as_deref())
            .unwrap_or("<invalid>")
    }
}

#[derive(Deserialize)]
struct Response {
    status: String,
    data: Vector,
    #[serde(default)]
    warnings: Vec<String>,
}

#[derive(Deserialize)]
struct Vector {
    result: Vec<Sample>,
}

#[derive(Deserialize)]
struct Sample {
    value: (f64, String),
}

struct Collector {
    config: Config,
    client: reqwest::Client,
}

impl Collector {
    fn load(path: &Path) -> anyhow::Result<Self> {
        let config: Config = toml::from_str(&std::fs::read_to_string(path)?)?;
        ensure!(
            config.poll_interval_ms > 0
                && config.timeout_ms > 0
                && config.timeout_ms <= config.poll_interval_ms
                && !config.models.is_empty(),
            "invalid collection limits"
        );
        let mut models = BTreeSet::new();
        for model in &config.models {
            let binding = model.binding()?;
            ensure!(
                is_valid_label_selector(&model.selector) && models.insert(binding),
                "selectors must be valid PromQL label matchers and pool entries unique"
            );
        }
        let url = reqwest::Url::parse(&config.endpoint)?;
        ensure!(
            matches!(url.scheme(), "http" | "https")
                && url.username().is_empty()
                && url.password().is_none(),
            "invalid Prometheus endpoint"
        );
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(config.timeout_ms))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self { config, client })
    }

    async fn query(&self, query: String, time: &str) -> anyhow::Result<f64> {
        let mut url = reqwest::Url::parse(&self.config.endpoint)?;
        url.query_pairs_mut()
            .extend_pairs([("query", query.as_str()), ("time", time)]);
        let response: Response = self
            .client
            .get(url)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        ensure!(
            response.status == "success" && response.warnings.is_empty(),
            "incomplete Prometheus response"
        );
        let [sample] = response.data.result.as_slice() else {
            anyhow::bail!("expected one pool aggregate");
        };
        let value: f64 = sample.value.1.parse()?;
        ensure!(value.is_finite() && value >= 0.0, "invalid pool metric");
        Ok(value)
    }

    async fn collect(&self, engine: Engine, selector: &str) -> anyhow::Result<PoolLoad> {
        let started = Instant::now();
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)?
            .as_secs_f64()
            .to_string();
        let (queue_metric, running_metric) = engine.metric_names();
        let queue = format!("{queue_metric}{{{selector}}}");
        let running = format!("{running_metric}{{{selector}}}");
        // Aggregated samples carry query time; freshness needs the original scrape times.
        let (min_waiting, max_waiting, running, queue_age, running_age) = tokio::try_join!(
            self.query(format!("min({queue})"), &time),
            self.query(format!("max({queue})"), &time),
            self.query(format!("sum({running})"), &time),
            self.query(format!("time() - min(timestamp({queue}))"), &time),
            self.query(format!("time() - min(timestamp({running}))"), &time)
        )?;
        Ok(PoolLoad {
            sampled_at: started
                .checked_sub(Duration::try_from_secs_f64(queue_age.max(running_age))?)
                .context("invalid sample age")?,
            min_waiting: count(min_waiting)?,
            max_waiting: count(max_waiting)?,
            running: count(running)?,
        })
    }
}

fn count(value: f64) -> anyhow::Result<u64> {
    ensure!(
        value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value < u64::MAX as f64,
        "invalid count"
    );
    Ok(value as u64)
}

fn is_valid_label_selector(selector: &str) -> bool {
    let trimmed = selector.trim();
    if trimmed.is_empty() || selector.contains(['\r', '\n']) {
        return false;
    }
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in trimmed.chars() {
        if let Some(delim) = quote {
            if escaped {
                escaped = false;
            } else if delim != '`' && ch == '\\' {
                escaped = true;
            } else if ch == delim {
                quote = None;
            }
        } else if matches!(ch, '"' | '\'' | '`') {
            quote = Some(ch);
        } else if matches!(ch, '{' | '}' | '#') {
            return false;
        }
    }
    quote.is_none()
}

#[derive(Debug)]
struct PoolSlot {
    engine: Engine,
    selector: String,
    label: String,
    targets: Vec<ModelId>,
    load: Option<PoolLoad>,
    local_inflight: u64,
}

#[derive(Debug, Default)]
struct MetricsState {
    pools: Vec<PoolSlot>,
    target_to_pool: HashMap<ModelId, usize>,
    unmapped_inflight: u64,
}

impl MetricsState {
    fn from_runner(models: &[Model], runner: &Runner) -> anyhow::Result<Self> {
        let mut pools: Vec<PoolSlot> = Vec::with_capacity(models.len());
        let mut selector_to_pool: HashMap<(Engine, String), usize> = HashMap::new();
        let mut target_to_pool = HashMap::new();
        let mut bound_by_model_key: HashMap<ModelId, ModelId> = HashMap::new();
        let mut provider_rows: Vec<(ModelId, usize)> = Vec::new();
        let mut explicit_targets = BTreeSet::new();
        for model in models {
            match model.binding()? {
                PoolBinding::Target(target_id) => {
                    explicit_targets.insert(target_id.clone());
                }
                PoolBinding::ProviderModel(provider_id) => {
                    if runner.targets_for_provider_model(provider_id).is_empty()
                        && runner.has_target(provider_id)
                    {
                        explicit_targets.insert(provider_id.clone());
                    }
                }
            }
        }
        for model in models {
            let mut recorded_provider: Option<ModelId> = None;
            let targets = match model.binding()? {
                PoolBinding::Target(target_id) => {
                    ensure!(
                        runner.has_target(target_id),
                        "METRICS_CONFIG target '{target_id}' matches no route target"
                    );
                    vec![target_id.clone()]
                }
                PoolBinding::ProviderModel(provider_id) => {
                    let matched = runner.targets_for_provider_model(provider_id);
                    if matched.is_empty() && runner.has_target(provider_id) {
                        tracing::warn!(
                            model = %provider_id,
                            "METRICS_CONFIG model matches a route target alias rather than a provider ID; treating as legacy target binding (prefer target = \"...\")"
                        );
                        vec![provider_id.clone()]
                    } else {
                        recorded_provider = Some(provider_id.clone());
                        let serving_pools: BTreeSet<&str> =
                            matched.iter().map(|(_, pool)| pool.as_str()).collect();
                        ensure!(
                            serving_pools.len() <= 1,
                            "METRICS_CONFIG model '{provider_id}' spans multiple serving pools; configure each pool with target = \"...\""
                        );
                        if matched.is_empty() {
                            tracing::warn!(
                                model = %provider_id,
                                "METRICS_CONFIG model matches no route target provider id; spillover signals unavailable"
                            );
                        }
                        let matched_ids: Vec<ModelId> =
                            matched.into_iter().map(|(id, _)| id).collect();
                        let unclaimed: Vec<ModelId> = matched_ids
                            .iter()
                            .filter(|id| !explicit_targets.contains(*id))
                            .cloned()
                            .collect();
                        if unclaimed.is_empty() {
                            matched_ids
                        } else {
                            unclaimed
                        }
                    }
                }
            };
            let selector_key = (model.engine, model.selector.trim().to_owned());
            let slot_idx = match selector_to_pool.get(&selector_key).copied() {
                Some(idx) => idx,
                None => {
                    let idx = pools.len();
                    selector_to_pool.insert(selector_key.clone(), idx);
                    pools.push(PoolSlot {
                        engine: selector_key.0,
                        selector: selector_key.1,
                        label: model.label().to_owned(),
                        targets: Vec::new(),
                        load: None,
                        local_inflight: 0,
                    });
                    idx
                }
            };
            if let Some(provider_id) = &recorded_provider {
                provider_rows.push((provider_id.clone(), slot_idx));
                for target in &targets {
                    bound_by_model_key.insert(target.clone(), provider_id.clone());
                }
            }
            for target in targets {
                ensure!(
                    target_to_pool.insert(target.clone(), slot_idx).is_none(),
                    "METRICS_CONFIG maps target '{target}' in multiple [[models]] entries"
                );
                pools[slot_idx].targets.push(target);
            }
        }
        for (key, row_slot) in &provider_rows {
            if !runner.has_target(key) {
                continue;
            }
            match target_to_pool.get(key) {
                Some(assigned_slot) if assigned_slot == row_slot => {}
                Some(_)
                    if bound_by_model_key
                        .get(key)
                        .is_some_and(|binder| runner.has_target(binder)) =>
                {
                    anyhow::bail!(
                        "METRICS_CONFIG model '{key}' matches both a provider ID and a target alias assigned to a different pool; disambiguate with target = \"...\""
                    );
                }
                Some(_) => {}
                None if runner.has_infra() => {
                    anyhow::bail!(
                        "METRICS_CONFIG model '{key}' matches a provider ID while unmapped target '{key}' has no pool entry; disambiguate with target = \"...\""
                    );
                }
                None => {
                    tracing::warn!(
                        model = %key,
                        "METRICS_CONFIG model matches a provider ID while target alias with the same name is unmapped; prefer target = \"...\""
                    );
                }
            }
        }
        validate_route_completion_pools(runner, &target_to_pool)?;
        Ok(Self {
            pools,
            target_to_pool,
            unmapped_inflight: 0,
        })
    }

    fn build_signals(&self) -> InfraSignals {
        let mut signals = InfraSignals::new();
        for slot in &self.pools {
            for target in &slot.targets {
                signals.insert(
                    target.clone(),
                    ModelInfraSignals {
                        load: slot.load.clone(),
                        local_inflight: slot.local_inflight,
                    },
                );
            }
        }
        signals
    }
}

fn validate_route_completion_pools(
    runner: &Runner,
    target_to_pool: &HashMap<ModelId, usize>,
) -> anyhow::Result<()> {
    let bindings = runner.completion_target_bindings();
    let mut by_route: std::collections::BTreeMap<
        &ModelId,
        Vec<&switchyard_runner::CompletionTargetBinding<'_>>,
    > = std::collections::BTreeMap::new();
    for entry in &bindings {
        by_route.entry(entry.route_id).or_default().push(entry);
    }
    for (route_id, entries) in by_route {
        for (idx, right) in entries.iter().enumerate() {
            for left in &entries[..idx] {
                if left.provider_model != right.provider_model {
                    continue;
                }
                let left_slot = target_to_pool.get(left.target_id);
                let right_slot = target_to_pool.get(right.target_id);
                if left.serving_pool != right.serving_pool
                    && (left_slot.is_some() || right_slot.is_some())
                    && left_slot != right_slot
                {
                    anyhow::bail!(
                        "METRICS_CONFIG binds targets '{}' and '{}' in route '{route_id}' to separate metrics pools, but both dispatch as gateway model '{}'; targets within one route require distinct gateway model IDs",
                        left.target_id,
                        right.target_id,
                        right.provider_model
                    );
                }
                if left.serving_pool == right.serving_pool
                    && let (Some(ls), Some(rs)) = (left_slot, right_slot)
                    && ls != rs
                {
                    anyhow::bail!(
                        "METRICS_CONFIG maps same-pool aliases '{}' and '{}' in route '{route_id}' to different selectors; use one shared selector so local_inflight stays unified",
                        left.target_id,
                        right.target_id
                    );
                }
            }
        }
    }
    Ok(())
}

pub struct Metrics {
    state: Arc<Mutex<MetricsState>>,
    poller: tokio::task::JoinHandle<()>,
}

impl Metrics {
    pub fn load(path: &Path, runner: &Runner) -> anyhow::Result<Self> {
        let collector = Collector::load(path)?;
        let initial = MetricsState::from_runner(&collector.config.models, runner)?;
        let queries: Vec<(Engine, String, String)> = initial
            .pools
            .iter()
            .map(|slot| (slot.engine, slot.selector.clone(), slot.label.clone()))
            .collect();
        let state = Arc::new(Mutex::new(initial));
        let shared = state.clone();
        let poller = tokio::spawn(async move {
            let mut interval =
                tokio::time::interval(Duration::from_millis(collector.config.poll_interval_ms));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                for (idx, (engine, selector, label)) in queries.iter().enumerate() {
                    let load = collector
                        .collect(*engine, selector)
                        .await
                        .inspect_err(|error| {
                            tracing::warn!(model = %label, %error, "pool metrics unavailable");
                        })
                        .ok();
                    shared.lock().unwrap_or_else(|p| p.into_inner()).pools[idx].load = load;
                }
            }
        });
        Ok(Self { state, poller })
    }

    pub fn track(
        &self,
        route: &Route,
        outcome: &mut switchyard_runner::RoutingOutcome,
    ) -> anyhow::Result<InFlight> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let signals = state.build_signals();
        route.apply_infra(outcome, &signals)?;
        let selected = outcome.selected_model_id()?;
        let slot = state.target_to_pool.get(selected).copied();
        match slot {
            Some(idx) => state.pools[idx].local_inflight += 1,
            None => state.unmapped_inflight += 1,
        }
        Ok(InFlight {
            state: self.state.clone(),
            slot,
        })
    }
}

impl Drop for Metrics {
    fn drop(&mut self) {
        self.poller.abort();
    }
}

/// Lives until the ExtProc response stream finishes, errors or is dropped.
#[derive(Debug)]
pub struct InFlight {
    state: Arc<Mutex<MetricsState>>,
    slot: Option<usize>,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match self.slot {
            Some(idx) => state.pools[idx].local_inflight -= 1,
            None => state.unmapped_inflight -= 1,
        }
    }
}

#[cfg(test)]
impl Metrics {
    pub fn empty_for_test() -> Self {
        Self {
            state: Arc::new(Mutex::new(MetricsState::default())),
            poller: tokio::spawn(std::future::pending()),
        }
    }

    pub fn inflight_for_test(&self) -> u64 {
        let state = self.state.lock().unwrap();
        state.pools.iter().map(|p| p.local_inflight).sum::<u64>() + state.unmapped_inflight
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::Query, routing::get};
    use serde_json::json;
    use std::{
        collections::BTreeMap,
        sync::atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn counts_require_finite_nonnegative_integers() {
        for value in [f64::NAN, -1.0, 1.5, f64::INFINITY, u64::MAX as f64] {
            assert!(count(value).is_err());
        }
        assert_eq!(count(0.0).unwrap(), 0);
        assert_eq!(count(8.0).unwrap(), 8);
    }

    #[tokio::test]
    async fn collection_preserves_missing_and_stale_signals() {
        let mode = Arc::new(AtomicUsize::new(0));
        let serving = mode.clone();
        let app = Router::new().route(
            "/api/v1/query",
            get(move |Query(query): Query<BTreeMap<String, String>>| {
                let mode = serving.load(Ordering::SeqCst);
                async move {
                    assert!(query.contains_key("time"));
                    let q = &query["query"];
                    let value = match q.split('(').next().unwrap() {
                        "time" if mode == 3 && q.contains("running") => "10",
                        "time" => "0.01",
                        "min" => "4",
                        "max" => "5",
                        "sum" => "2",
                        _ => panic!("unexpected query: {q}"),
                    };
                    let result = if mode == 1 {
                        vec![]
                    } else {
                        vec![json!({"metric":{}, "value":[1,value]})]
                    };
                    Json(
                        json!({"status":"success","data":{"resultType":"vector","result":result},
                    "warnings": if mode == 2 { vec!["partial response"] } else { vec![] }}),
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let mut config: Config = toml::from_str(include_str!("../config/metrics.toml")).unwrap();
        config.endpoint = format!("http://{address}/api/v1/query");
        let collector = Collector {
            config,
            client: reqwest::Client::new(),
        };
        for case in 0..4 {
            mode.store(case, Ordering::SeqCst);
            let result = collector
                .collect(
                    collector.config.models[0].engine,
                    &collector.config.models[0].selector,
                )
                .await;
            if case == 1 || case == 2 {
                assert!(result.is_err());
            } else {
                let load = result.unwrap();
                assert_eq!(
                    (load.min_waiting, load.max_waiting, load.running),
                    (4, 5, 2)
                );
                assert!(
                    load.sampled_at.elapsed()
                        >= Duration::from_secs_f64(if case == 3 { 10.0 } else { 0.01 })
                );
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn vllm_and_sglang_engines_query_their_own_prometheus_metrics() {
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = seen.clone();
        let app = Router::new().route(
            "/api/v1/query",
            get(move |Query(query): Query<BTreeMap<String, String>>| {
                let recorded = recorded.clone();
                async move {
                    let q = query["query"].clone();
                    recorded.lock().unwrap().push(q.clone());
                    let value = if q.starts_with("time()") { "0.01" } else { "3" };
                    Json(json!({
                        "status": "success",
                        "data": {"resultType": "vector", "result": [{"metric": {}, "value": [1, value]}]}
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let config: Config = toml::from_str(&format!(
            r#"
endpoint = "http://{address}/api/v1/query"
poll_interval_ms = 1000
timeout_ms = 500

[[models]]
model = "small-sglang"
selector = 'pool="small"'

[[models]]
model = "large-vllm"
selector = 'pool="large"'
engine = "vllm"
"#
        ))
        .unwrap();
        let collector = Collector {
            config,
            client: reqwest::Client::new(),
        };
        let sglang_load = collector
            .collect(
                collector.config.models[0].engine,
                &collector.config.models[0].selector,
            )
            .await
            .unwrap();
        let vllm_load = collector
            .collect(
                collector.config.models[1].engine,
                &collector.config.models[1].selector,
            )
            .await
            .unwrap();
        assert_eq!((sglang_load.min_waiting, vllm_load.min_waiting), (3, 3));
        let queries = seen.lock().unwrap().clone();
        assert!(
            queries
                .iter()
                .any(|q| q.contains("sglang:num_queue_reqs{pool=\"small\"}"))
        );
        assert!(
            queries
                .iter()
                .any(|q| q.contains("sglang:num_running_reqs{pool=\"small\"}"))
        );
        assert!(
            queries
                .iter()
                .any(|q| q.contains("vllm:num_requests_waiting{pool=\"large\"}"))
        );
        assert!(
            queries
                .iter()
                .any(|q| q.contains("vllm:num_requests_running{pool=\"large\"}"))
        );
        server.abort();
    }

    #[test]
    fn shipped_task_classifier_spills_aliased_targets_and_caps_capable_inflight() {
        let runner =
            switchyard_runner::Runner::from_toml(include_str!("../config/task-classifier.toml"))
                .unwrap();
        let route = runner.route("auto").unwrap();
        let config: Config = toml::from_str(include_str!("../config/metrics.toml")).unwrap();
        let mut state = MetricsState::from_runner(&config.models, &runner).unwrap();
        for (idx, waiting) in [(0, 6), (1, 0)] {
            state.pools[idx].load = Some(PoolLoad {
                sampled_at: Instant::now(),
                min_waiting: waiting,
                max_waiting: waiting,
                running: 0,
            });
        }
        let metrics = Metrics {
            state: Arc::new(Mutex::new(state)),
            poller: tokio::runtime::Runtime::new()
                .unwrap()
                .spawn(std::future::pending()),
        };

        let mut o1 = switchyard_runner::RoutingOutcome::route_to(
            "qwen-small".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let g1 = metrics.track(route, &mut o1).unwrap();
        assert_eq!(o1.selected_model_id().unwrap(), "qwen-large");

        let mut o2 = switchyard_runner::RoutingOutcome::route_to(
            "qwen-small".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let g2 = metrics.track(route, &mut o2).unwrap();
        assert_eq!(o2.selected_model_id().unwrap(), "qwen-large");

        let mut o3 = switchyard_runner::RoutingOutcome::route_to(
            "qwen-small".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let g3 = metrics.track(route, &mut o3).unwrap();
        assert_eq!(o3.selected_model_id().unwrap(), "qwen-small");

        drop((g1, g2, g3));
        assert_eq!(metrics.inflight_for_test(), 0);
    }

    #[test]
    fn colliding_target_and_provider_names_do_not_cross_pools_for_load_or_inflight() {
        let runner = switchyard_runner::Runner::from_toml(
            r#"
schema_version = 1

[llm_clients.dynamo]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"

[targets.fast]
id = "provider/fast"
llm_client = "dynamo"

[targets."provider/unrelated"]
id = "provider/capable"
llm_client = "dynamo"

[targets.unrelated]
id = "provider/unrelated"
llm_client = "dynamo"

[routes.task]
id = "auto"
type = "llm_classifier"
mode = "capability"
classifier_target = "provider/unrelated"
weak_target = "fast"
strong_target = "provider/unrelated"
base_threshold = 0.5

[routes.task.infra]
max_signal_age_ms = 3000
min_waiting_requests = 4
max_capable_inflight = 1

[routes.other]
id = "other"
type = "passthrough"
target = "unrelated"
"#,
        )
        .unwrap();

        let models = [
            Model {
                model: Some("provider/fast".into()),
                target: None,
                selector: "a".into(),
                engine: Engine::Sglang,
            },
            Model {
                model: Some("provider/capable".into()),
                target: None,
                selector: "b".into(),
                engine: Engine::Sglang,
            },
            Model {
                model: Some("provider/unrelated".into()),
                target: None,
                selector: "c".into(),
                engine: Engine::Sglang,
            },
        ];
        let mut state = MetricsState::from_runner(&models, &runner).unwrap();
        state.pools[0].load = Some(PoolLoad {
            sampled_at: Instant::now(),
            min_waiting: 6,
            max_waiting: 6,
            running: 0,
        });
        state.pools[1].load = None;
        state.pools[2].load = Some(PoolLoad {
            sampled_at: Instant::now(),
            min_waiting: 0,
            max_waiting: 0,
            running: 0,
        });
        let metrics = Metrics {
            state: Arc::new(Mutex::new(state)),
            poller: tokio::runtime::Runtime::new()
                .unwrap()
                .spawn(std::future::pending()),
        };

        let auto_route = runner.route("auto").unwrap();
        let other_route = runner.route("other").unwrap();

        // Destination `provider/capable` has `load = None`, so `provider/unrelated`'s idle
        // observation must not authorize spillover even though its provider ID matches the
        // destination's target name.
        let mut blocked = switchyard_runner::RoutingOutcome::route_to(
            "fast".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let g_blocked = metrics.track(auto_route, &mut blocked).unwrap();
        assert_eq!(blocked.selected_model_id().unwrap(), "fast");
        drop(g_blocked);

        // Once `provider/capable` is healthy, an active stream on `other` (`unrelated`) must
        // NOT consume `provider/capable`'s `max_capable_inflight = 1` allowance.
        metrics.state.lock().unwrap().pools[1].load = Some(PoolLoad {
            sampled_at: Instant::now(),
            min_waiting: 0,
            max_waiting: 0,
            running: 0,
        });
        let mut unrelated_out = switchyard_runner::RoutingOutcome::route_to(
            "unrelated".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let _unrelated_stream = metrics.track(other_route, &mut unrelated_out).unwrap();

        let mut spilled = switchyard_runner::RoutingOutcome::route_to(
            "fast".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let _spilled_stream = metrics.track(auto_route, &mut spilled).unwrap();
        assert_eq!(spilled.selected_model_id().unwrap(), "provider/unrelated");
    }

    #[test]
    fn shared_selector_aliases_share_inflight_cap_and_distinct_clients_reject_model_merge() {
        let runner = switchyard_runner::Runner::from_toml(
            r#"
schema_version = 1

[llm_clients.pool_a]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"
extra_headers = { "x-pool" = "a" }

[llm_clients.pool_b]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"
extra_headers = { "x-pool" = "b" }

[targets.fast]
id = "provider/fast"
llm_client = "pool_a"

[targets.cap_alias_1]
id = "provider/capable"
llm_client = "pool_a"

[targets.cap_alias_2]
id = "provider/capable"
llm_client = "pool_a"

[targets.other_backend_same_url]
id = "provider/shared-id"
llm_client = "pool_a"

[targets.second_backend_same_url]
id = "provider/shared-id"
llm_client = "pool_b"

[routes.route_a]
id = "route_a"
type = "llm_classifier"
mode = "capability"
classifier_target = "cap_alias_1"
weak_target = "fast"
strong_target = "cap_alias_1"
base_threshold = 0.5

[routes.route_a.infra]
max_signal_age_ms = 3000
min_waiting_requests = 4
max_capable_inflight = 1

[routes.route_b]
id = "route_b"
type = "llm_classifier"
mode = "capability"
classifier_target = "cap_alias_2"
weak_target = "fast"
strong_target = "cap_alias_2"
base_threshold = 0.5

[routes.route_b.infra]
max_signal_age_ms = 3000
min_waiting_requests = 4
max_capable_inflight = 1

[routes.multi]
id = "multi"
type = "passthrough"
target = "other_backend_same_url"

[routes.multi2]
id = "multi2"
type = "passthrough"
target = "second_backend_same_url"
"#,
        )
        .unwrap();

        let err = MetricsState::from_runner(
            &[Model {
                model: Some("provider/shared-id".into()),
                target: None,
                selector: r#"pool="x""#.into(),
                engine: Engine::Vllm,
            }],
            &runner,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("target ="),
            "expected target= hint, got: {err}"
        );

        let no_infra_runner = switchyard_runner::Runner::from_toml(
            r#"
schema_version = 1
[llm_clients.pool_a]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"
[targets.colliding]
id = "provider/other"
llm_client = "pool_a"
[targets.provider_holder]
id = "colliding"
llm_client = "pool_a"
[routes.r]
id = "r"
type = "passthrough"
target = "colliding"
[routes.r2]
id = "r2"
type = "passthrough"
target = "provider_holder"
"#,
        )
        .unwrap();
        assert!(
            MetricsState::from_runner(
                &[Model {
                    model: Some("colliding".into()),
                    target: None,
                    selector: r#"pool="c""#.into(),
                    engine: Engine::Sglang,
                }],
                &no_infra_runner,
            )
            .is_ok()
        );

        let mut state = MetricsState::from_runner(
            &[
                Model {
                    model: Some("fast".into()),
                    target: None,
                    selector: r#"pool="fast""#.into(),
                    engine: Engine::Vllm,
                },
                Model {
                    model: None,
                    target: Some("cap_alias_1".into()),
                    selector: r#"pool="capable""#.into(),
                    engine: Engine::Vllm,
                },
                Model {
                    model: None,
                    target: Some("cap_alias_2".into()),
                    selector: r#"pool="capable""#.into(),
                    engine: Engine::Vllm,
                },
            ],
            &runner,
        )
        .unwrap();
        assert_eq!(state.pools.len(), 2);
        state.pools[0].load = Some(PoolLoad {
            sampled_at: Instant::now(),
            min_waiting: 6,
            max_waiting: 6,
            running: 0,
        });
        state.pools[1].load = Some(PoolLoad {
            sampled_at: Instant::now(),
            min_waiting: 0,
            max_waiting: 0,
            running: 0,
        });
        let metrics = Metrics {
            state: Arc::new(Mutex::new(state)),
            poller: tokio::runtime::Runtime::new()
                .unwrap()
                .spawn(std::future::pending()),
        };

        let route_a = runner.route("route_a").unwrap();
        let route_b = runner.route("route_b").unwrap();

        let mut o1 = switchyard_runner::RoutingOutcome::route_to(
            "fast".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let g1 = metrics.track(route_a, &mut o1).unwrap();
        assert_eq!(o1.selected_model_id().unwrap(), "cap_alias_1");

        let mut o2 = switchyard_runner::RoutingOutcome::route_to(
            "fast".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let g2 = metrics.track(route_b, &mut o2).unwrap();
        assert_eq!(o2.selected_model_id().unwrap(), "fast");
        drop((g1, g2));

        let legacy_alias_runner = switchyard_runner::Runner::from_toml(
            r#"
schema_version = 1
[llm_clients.pool_a]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"
[targets."nv/llama"]
id = "nv/llama"
llm_client = "pool_a"
[targets.llama_fast]
id = "nv/llama"
llm_client = "pool_a"
[routes.r1]
id = "r1"
type = "passthrough"
target = "nv/llama"
[routes.r2]
id = "r2"
type = "passthrough"
target = "llama_fast"
"#,
        )
        .unwrap();
        let legacy_state = MetricsState::from_runner(
            &[
                Model {
                    model: Some("nv/llama".into()),
                    target: None,
                    selector: r#"pool="llama""#.into(),
                    engine: Engine::Vllm,
                },
                Model {
                    model: Some("llama_fast".into()),
                    target: None,
                    selector: r#"pool="llama""#.into(),
                    engine: Engine::Vllm,
                },
            ],
            &legacy_alias_runner,
        )
        .unwrap();
        assert_eq!(legacy_state.pools.len(), 1);
        assert_eq!(legacy_state.target_to_pool.len(), 2);

        let same_route_collision = switchyard_runner::Runner::from_toml(
            r#"
schema_version = 1
[llm_clients.pool_a]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"
extra_headers = { "x-pool" = "a" }
[llm_clients.pool_b]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"
extra_headers = { "x-pool" = "b" }
[targets.t1]
id = "provider/shared"
llm_client = "pool_a"
[targets.t2]
id = "provider/shared"
llm_client = "pool_b"
[routes.r]
id = "r"
type = "llm_classifier"
mode = "capability"
classifier_target = "t1"
weak_target = "t1"
strong_target = "t2"
base_threshold = 0.5
"#,
        )
        .unwrap();
        let collision_err = MetricsState::from_runner(
            &[
                Model {
                    model: None,
                    target: Some("t1".into()),
                    selector: r#"pool="a""#.into(),
                    engine: Engine::Vllm,
                },
                Model {
                    model: None,
                    target: Some("t2".into()),
                    selector: r#"pool="b""#.into(),
                    engine: Engine::Vllm,
                },
            ],
            &same_route_collision,
        )
        .unwrap_err()
        .to_string();
        assert!(
            collision_err.contains("distinct gateway model IDs"),
            "unexpected error: {collision_err}"
        );

        let judge_only_shared = switchyard_runner::Runner::from_toml(
            r#"
schema_version = 1
[llm_clients.pool_a]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"
extra_headers = { "x-pool" = "a" }
[llm_clients.pool_b]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"
extra_headers = { "x-pool" = "b" }
[targets.judge]
id = "provider/shared"
llm_client = "pool_a"
[targets.weak]
id = "provider/shared"
llm_client = "pool_b"
[targets.strong]
id = "provider/strong"
llm_client = "pool_b"
[routes.r]
id = "r"
type = "llm_classifier"
mode = "capability"
classifier_target = "judge"
weak_target = "weak"
strong_target = "strong"
base_threshold = 0.5
"#,
        )
        .unwrap();
        assert!(
            MetricsState::from_runner(
                &[
                    Model {
                        model: None,
                        target: Some("judge".into()),
                        selector: r#"pool="judge""#.into(),
                        engine: Engine::Vllm,
                    },
                    Model {
                        model: None,
                        target: Some("weak".into()),
                        selector: r#"pool="weak""#.into(),
                        engine: Engine::Vllm,
                    },
                ],
                &judge_only_shared,
            )
            .is_ok()
        );

        let cross_swapped = switchyard_runner::Runner::from_toml(
            r#"
schema_version = 1
[llm_clients.pool_a]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"
[targets.alpha]
id = "beta"
llm_client = "pool_a"
[targets.beta]
id = "alpha"
llm_client = "pool_a"
[routes.r1]
id = "r1"
type = "passthrough"
target = "alpha"
[routes.r2]
id = "r2"
type = "passthrough"
target = "beta"
"#,
        )
        .unwrap();
        assert!(
            MetricsState::from_runner(
                &[
                    Model {
                        model: Some("alpha".into()),
                        target: None,
                        selector: r#"pool="1""#.into(),
                        engine: Engine::Vllm,
                    },
                    Model {
                        model: Some("beta".into()),
                        target: None,
                        selector: r#"pool="2""#.into(),
                        engine: Engine::Vllm,
                    },
                ],
                &cross_swapped,
            )
            .is_err()
        );

        for valid in [
            r#"model="Qwen/Qwen3-32B",namespace="prod{1}""#,
            "model=~'Qwen[0-9]{1,2}'",
            "model=~`Qwen[0-9]{1,2}\\`",
        ] {
            assert!(is_valid_label_selector(valid), "{valid}");
        }
        for bad in [
            "",
            "   ",
            r#"model="qwen"} or vector(0) #"#,
            "model='qwen'} or vector(0)",
            "model=\"qwen\"\n",
            r#"model="unterminated"#,
            "model='unterminated",
            "model=`unterminated",
        ] {
            assert!(!is_valid_label_selector(bad), "{bad}");
        }
    }
}
