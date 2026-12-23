// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Durable per-request routing records and session snapshots.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use humantime::format_rfc3339_millis;
use libsy::OutcomeMetadata;
use serde::{Deserialize, Serialize};
use switchyard_protocol::{AttemptOutcome, AttemptUsage, CallPurpose, Metadata, ModelId, Usage};

use crate::usage_metrics::token_usage;
use crate::{ServerError, ServerResult};
use switchyard_costs::{CostTotals, Pricing, RecordedCost};

const LEGACY_SESSION_ID_HEADER: &str = "proxy_x_session_id";
const ORIGIN_HEADER: &str = "x-switchyard-origin";
const TASK_HEADER: &str = "x-switchyard-intake-task";
const TRIAL_ID_HEADER: &str = "x-switchyard-trial-id";

/// Append-only writer for one routing JSONL file.
pub(crate) struct RoutingLog {
    file: fs::File,
    pub(crate) pricing: Arc<Pricing>,
}

impl RoutingLog {
    pub(crate) fn new(path: impl Into<PathBuf>) -> ServerResult<Self> {
        let path = path.into();
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(|error| routing_log_error(&path, error))?;
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|error| routing_log_error(&path, error))?;
        Ok(Self {
            file,
            pricing: Arc::new(Pricing::bundled().map_err(ServerError::new)?),
        })
    }

    /// Writes one record for a finished call as a single JSON line.
    pub(crate) fn append(
        &mut self,
        context: RoutingLogContext,
        target: &str,
        model: &str,
        tier: Option<&str>,
        usage: &Usage,
        duration: Option<Duration>,
    ) -> std::io::Result<()> {
        let cost = self.pricing.cost(model, usage);
        let cache_creation_1h_tokens = usage
            .cache
            .as_ref()
            .and_then(|cache| cache.cache_creation_1h_input_tokens)
            .unwrap_or(0);
        let usage_complete = usage.input_tokens.is_some() && usage.output_tokens.is_some();
        let usage = token_usage(usage);
        let finished_at = SystemTime::now();
        let started_at = duration.and_then(|elapsed| finished_at.checked_sub(elapsed));
        let record = RoutingRecord {
            has_record_type: false,
            outcome: None,
            request_id: context.request_id.map(Cow::Owned),
            cost,
            success: Some(context.success),
            usage_complete: Some(usage_complete),
            prompt_bytes: if tier.is_none() {
                context.prompt_bytes
            } else {
                None
            },
            started_ts: started_at.map(|ts| format_rfc3339_millis(ts).to_string().into()),
            ts: format_rfc3339_millis(finished_at).to_string().into(),
            latency_ms: duration.map(|elapsed| elapsed.as_secs_f64() * 1_000.0),
            route_id: context.route_id.into(),
            algorithm: context.algorithm.into(),
            origin: context.origin.map(Cow::Owned),
            task: context.task.map(Cow::Owned),
            trial_id: context.trial_id.map(Cow::Owned),
            session_id: context.session_id.map(Cow::Owned),
            turn_id: context.turn_id.map(Cow::Owned),
            agent_id: context.agent.agent_id.map(Cow::Owned),
            parent_agent_id: context.agent.parent_agent_id.map(Cow::Owned),
            delegated: context.agent.delegated,
            agent_kind: context.agent.kind.map(Cow::Owned),
            agent_role: context.agent.role.map(Cow::Owned),
            subagent_identity_unsupported: context.agent.identity_unsupported,
            model: model.into(),
            target: target.into(),
            reasoning_effort: context.reasoning_effort.map(Cow::Owned),
            tier: tier.unwrap_or("").into(),
            prompt_tokens: usage.prompt_tokens,
            cached_tokens: usage.cached_tokens,
            cache_creation_tokens: usage.cache_creation_tokens,
            cache_creation_1h_tokens,
            completion_tokens: usage.completion_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            total_tokens: usage.prompt_tokens.saturating_add(usage.completion_tokens),
        };
        self.append_record(&record)
    }

    /// Writes one provider dispatch with the pricing captured when its request began.
    pub(crate) fn append_attempt(
        &mut self,
        context: RoutingLogContext,
        attempt: AttemptUsage,
        pricing: &Pricing,
    ) -> std::io::Result<()> {
        // Partial usage can still include a final provider charge. Token estimates require
        // final usage so interrupted streams never turn partial counters into full prices.
        let cost = attempt.usage.as_ref().and_then(|usage| {
            if attempt.usage_final {
                pricing.cost(&attempt.provider_model, usage)
            } else {
                RecordedCost::from_provider(usage)
            }
        });
        self.append_record(&ProviderAttemptRecord {
            record_type: ProviderAttemptRecordType::ProviderAttempt,
            ts: format_rfc3339_millis(SystemTime::now()).to_string(),
            context,
            attempt,
            cost,
        })
    }

    pub(crate) fn append_outcome(
        &mut self,
        context: &RoutingLogContext,
        metadata: OutcomeMetadata,
    ) -> std::io::Result<()> {
        self.append_record(&serde_json::json!({
            "session_id": context.session_id,
            "request_id": context.request_id,
            "outcome": LoggedOutcome {
                ts: format_rfc3339_millis(SystemTime::now()).to_string(),
                route_id: context.route_id.clone(),
                turn_id: context.turn_id.clone(),
                agent_id: context.agent.agent_id.clone(),
                parent_agent_id: context.agent.parent_agent_id.clone(),
                metadata,
            },
        }))
    }

    fn append_record(&mut self, record: &impl Serialize) -> std::io::Result<()> {
        let mut line = serde_json::to_vec(record).map_err(std::io::Error::other)?;
        line.push(b'\n');

        self.file.write_all(&line)
    }
}

/// Reads complete records without synchronizing with the writer.
pub(crate) fn snapshot(
    path: &Path,
    session_id: &str,
) -> std::io::Result<Option<SessionStatsSnapshot>> {
    // Both passes stop at the same byte boundary. Appends between passes must not
    // introduce an attempt after its logical row has already used legacy fallback.
    let length = fs::metadata(path)?.len();
    let mut covered_targets: HashMap<String, HashSet<ModelId>> = HashMap::new();
    read_records(path, length, |line| {
        if let Ok(record) = serde_json::from_slice::<ProviderAttemptRecord>(line)
            && record.context.session_id.as_deref() == Some(session_id)
        {
            // Coverage belongs to one configured target. Other targets in the same
            // request can use a host client that does not report provider attempts.
            // Typed decision dispatch keys use the provider ID when no alias is known.
            let target = record
                .attempt
                .target
                .unwrap_or(record.attempt.provider_model);
            covered_targets
                .entry(record.attempt.request_id)
                .or_default()
                .insert(target);
        }
    })?;
    let mut snapshot = SessionStatsSnapshot {
        session_id: session_id.to_string(),
        ..Default::default()
    };
    let mut seen_attempts = HashSet::new();
    read_records(path, length, |line| {
        if let Ok(record) = serde_json::from_slice::<ProviderAttemptRecord>(line) {
            if record.context.session_id.as_deref() == Some(session_id)
                && seen_attempts.insert(record.attempt.attempt_id.clone())
            {
                snapshot.add_attempt(record);
            }
        } else if let Ok(record) = serde_json::from_slice::<RoutingRecord>(line) {
            // An unknown or malformed typed row must never become a zero-token
            // legacy logical call through the legacy schema's default fields.
            if record.has_record_type {
                return;
            }
            let target = if record.target.is_empty() {
                record.model.as_ref()
            } else {
                record.target.as_ref()
            };
            let count_cost = record
                .request_id
                .as_deref()
                .and_then(|id| covered_targets.get(id))
                .is_none_or(|targets| !targets.contains(target));
            snapshot.add_record(record, session_id, count_cost);
        }
    })?;
    snapshot.sum_totals();
    Ok((snapshot.total_calls > 0
        || snapshot.attempts.total_attempts > 0
        || !snapshot.outcomes.is_empty())
    .then_some(snapshot))
}

/// Ignores malformed or unfinished lines while retaining a stable append-only snapshot.
fn read_records(path: &Path, length: u64, mut visit: impl FnMut(&[u8])) -> std::io::Result<()> {
    let mut reader = BufReader::with_capacity(64 * 1024, fs::File::open(path)?.take(length));
    let mut line = Vec::new();
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 || !line.ends_with(b"\n") {
            break;
        }
        visit(&line);
    }
    Ok(())
}

/// Which agent made a call. A child agent can share its parent's session id, so
/// the session alone cannot tell delegated work apart from the parent's turns.
/// Every field is copied from the request metadata, never inferred.
#[derive(Clone, Default, Deserialize, Serialize)]
pub(crate) struct AgentIdentity {
    agent_id: Option<String>,
    parent_agent_id: Option<String>,
    /// [`Metadata::is_subagent_work`], the signal that sends a call to the
    /// sub-agent route, rather than the weaker `is_subagent` hint.
    delegated: bool,
    kind: Option<String>,
    role: Option<String>,
    /// The harness cannot identify its children, so a reader should not take
    /// a missing `delegated` flag to mean that no work was delegated.
    identity_unsupported: bool,
}

impl AgentIdentity {
    /// Copies the agent fields from the request metadata.
    fn from_metadata(metadata: &Metadata) -> Self {
        Self {
            agent_id: metadata.agent_id.clone(),
            parent_agent_id: metadata.parent_agent_id.clone(),
            delegated: metadata.is_subagent_work(),
            kind: metadata.agent_kind.clone(),
            role: metadata.agent_role.clone(),
            identity_unsupported: metadata.subagent_identity_unsupported,
        }
    }
}

/// Holds request metadata until route resolution attaches the durable route identity.
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub(crate) struct RoutingLogContext {
    #[serde(skip)]
    request_id: Option<String>,
    route_id: String,
    algorithm: String,
    origin: Option<String>,
    task: Option<String>,
    trial_id: Option<String>,
    session_id: Option<String>,
    turn_id: Option<String>,
    agent: AgentIdentity,
    reasoning_effort: Option<String>,
    prompt_bytes: Option<u64>,
    #[serde(skip)]
    success: bool,
    // The dispatch observer and the terminal stream handler share one answer per request.
    #[serde(skip)]
    answer: Arc<OnceLock<(Instant, Duration)>>,
}

impl RoutingLogContext {
    /// Captures the normalized session ID, with the legacy log-only header as a fallback.
    pub(crate) fn from_metadata(metadata: &Metadata) -> Self {
        let headers = metadata.http_headers.as_ref();
        Self {
            request_id: None,
            route_id: String::new(),
            algorithm: String::new(),
            origin: headers
                .and_then(|headers| nonempty_header(headers, ORIGIN_HEADER))
                .map(str::to_string),
            task: headers
                .and_then(|headers| nonempty_header(headers, TASK_HEADER))
                .map(str::to_string),
            trial_id: headers
                .and_then(|headers| nonempty_header(headers, TRIAL_ID_HEADER))
                .map(str::to_string),
            turn_id: metadata.turn_id.clone(),
            session_id: metadata.session_id.clone().or_else(|| {
                headers
                    .and_then(|headers| nonempty_header(headers, LEGACY_SESSION_ID_HEADER))
                    .map(str::to_string)
            }),
            agent: AgentIdentity::from_metadata(metadata),
            reasoning_effort: None,
            prompt_bytes: None,
            success: true,
            answer: Arc::default(),
        }
    }

    pub(crate) fn with_prompt(mut self, request: &switchyard_protocol::LlmRequest) -> Self {
        let size = switchyard_costs::session::prompt_bytes(request);
        self.prompt_bytes = (size > 0).then_some(size);
        self
    }

    pub(crate) fn with_success(mut self, success: bool) -> Self {
        self.success = success;
        self
    }

    pub(crate) fn dispatched(&self, duration: Duration) {
        let _ = self.answer.set((Instant::now(), duration));
    }

    pub(crate) fn answer_duration(&self, streaming: bool) -> Option<Duration> {
        let &(observed, duration) = self.answer.get()?;
        Some(if streaming {
            duration + observed.elapsed()
        } else {
            duration
        })
    }

    /// Links legacy logical-call rows to the request's canonical provider attempts.
    pub(crate) fn with_request_id(mut self, request_id: String) -> Self {
        self.request_id = Some(request_id);
        self
    }

    /// Captures configured effort for this particular target's call.
    pub(crate) fn with_reasoning_effort(mut self, effort: Option<&str>) -> Self {
        self.reasoning_effort = effort.map(str::to_owned);
        self
    }

    /// Attaches the resolved route identity shared by every log entry for this request.
    pub(crate) fn with_route(mut self, route_id: impl Into<String>, algorithm: &str) -> Self {
        self.route_id = route_id.into();
        self.algorithm = algorithm.to_string();
        self
    }
}

/// Explicit row kind keeps provider outcomes separate from legacy judge outcomes.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ProviderAttemptRecordType {
    ProviderAttempt,
}

/// A terminal provider attempt and the immutable cost recorded at observation time.
#[derive(Deserialize, Serialize)]
struct ProviderAttemptRecord {
    record_type: ProviderAttemptRecordType,
    ts: String,
    #[serde(flatten)]
    context: RoutingLogContext,
    #[serde(flatten)]
    attempt: AttemptUsage,
    cost: Option<RecordedCost>,
}

/// One appended routing record, and the read schema [`snapshot`] parses back,
/// so the written and expected shapes cannot drift apart. Missing fields
/// default so a record from an older schema still contributes what it has.
#[derive(Default, Deserialize, Serialize)]
#[serde(default)]
struct RoutingRecord<'a> {
    #[serde(
        rename = "record_type",
        deserialize_with = "record_type_present",
        skip_serializing
    )]
    has_record_type: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    outcome: Option<LoggedOutcome>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    request_id: Option<Cow<'a, str>>,
    #[serde(default)]
    cost: Option<RecordedCost>,
    success: Option<bool>,
    usage_complete: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_bytes: Option<u64>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    started_ts: Option<Cow<'a, str>>,
    ts: Cow<'a, str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    latency_ms: Option<f64>,
    route_id: Cow<'a, str>,
    algorithm: Cow<'a, str>,
    #[serde(borrow)]
    origin: Option<Cow<'a, str>>,
    #[serde(borrow)]
    task: Option<Cow<'a, str>>,
    #[serde(borrow)]
    trial_id: Option<Cow<'a, str>>,
    #[serde(borrow)]
    session_id: Option<Cow<'a, str>>,
    #[serde(borrow)]
    turn_id: Option<Cow<'a, str>>,
    // Most calls carry no agent identity, so these fields are written only when
    // set. Records without them still parse through `serde(default)`.
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    agent_id: Option<Cow<'a, str>>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    parent_agent_id: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "is_false")]
    delegated: bool,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    agent_kind: Option<Cow<'a, str>>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    agent_role: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "is_false")]
    subagent_identity_unsupported: bool,
    /// Provider model that served the call, which is what cost tools price.
    model: Cow<'a, str>,
    /// Configured target that served the call. Targets may share a model.
    #[serde(default, borrow)]
    target: Cow<'a, str>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<Cow<'a, str>>,
    tier: Cow<'a, str>,
    prompt_tokens: u64,
    cached_tokens: u64,
    cache_creation_tokens: u64,
    /// The part of `cache_creation_tokens` written at the one-hour rate, when reported.
    #[serde(skip_serializing_if = "is_zero")]
    cache_creation_1h_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    total_tokens: u64,
}

// A present discriminator, including null, excludes a row from the legacy schema.
fn record_type_present<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<bool, D::Error> {
    serde::de::IgnoredAny::deserialize(deserializer)?;
    Ok(true)
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// Session totals returned by the routing stats endpoint.
#[derive(Default, Serialize)]
pub(crate) struct SessionStatsSnapshot {
    session_id: String,
    cost: CostTotals,
    answer_cost: CostTotals,
    routing_cost: CostTotals,
    auxiliary_cost: CostTotals,
    attempts: SessionAttemptStats,
    total_calls: u64,
    total_prompt_tokens: u64,
    total_cached_tokens: u64,
    total_cache_creation_tokens: u64,
    total_completion_tokens: u64,
    total_reasoning_tokens: u64,
    total_llm_latency_ms: f64,
    calls_with_latency: u64,
    models: BTreeMap<ModelId, SessionModelStats>,
    targets: BTreeMap<ModelId, SessionTargetStats>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    agents: BTreeMap<String, SessionAgentStats>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    agent_roles: BTreeMap<String, SessionModelStats>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    outcomes: Vec<LoggedOutcome>,
}

/// Attempt counts and spend are separate from logical-call and token statistics.
#[derive(Default, Serialize)]
struct SessionAttemptStats {
    total_attempts: u64,
    cost: CostTotals,
    models: BTreeMap<ModelId, AttemptStats>,
    purposes: BTreeMap<CallPurpose, AttemptStats>,
    outcomes: BTreeMap<AttemptOutcome, AttemptStats>,
}

/// One disjoint group of provider attempts.
#[derive(Default, Serialize)]
struct AttemptStats {
    attempts: u64,
    cost: CostTotals,
}

impl AttemptStats {
    /// Adds one provider dispatch without changing logical-call counters.
    fn add(&mut self, cost: Option<RecordedCost>) {
        self.attempts = self.attempts.saturating_add(1);
        self.cost.add(cost);
    }
}

#[derive(Deserialize, Serialize)]
struct LoggedOutcome {
    ts: String,
    route_id: String,
    turn_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_agent_id: Option<String>,
    #[serde(flatten)]
    metadata: OutcomeMetadata,
}

#[derive(Default, Serialize)]
struct SessionModelStats {
    cost: CostTotals,
    calls: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    cache_creation_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    llm_latency_ms: f64,
    calls_with_latency: u64,
}

#[derive(Serialize)]
struct SessionTargetStats {
    model: String,
    reasoning_effort: Option<String>,
    #[serde(flatten)]
    stats: SessionModelStats,
}

#[derive(Serialize)]
struct SessionAgentStats {
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_agent_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_kind: Option<String>,
    #[serde(skip_serializing_if = "is_false")]
    delegated: bool,
    #[serde(flatten)]
    stats: SessionModelStats,
}

impl SessionModelStats {
    fn add_record(&mut self, record: &RoutingRecord<'_>, count_cost: bool) {
        if count_cost {
            self.cost.add(record.cost);
        }
        self.calls = self.calls.saturating_add(1);
        self.prompt_tokens = self.prompt_tokens.saturating_add(record.prompt_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(record.cached_tokens);
        self.cache_creation_tokens = self
            .cache_creation_tokens
            .saturating_add(record.cache_creation_tokens);
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(record.completion_tokens);
        self.reasoning_tokens = self
            .reasoning_tokens
            .saturating_add(record.reasoning_tokens);
        if let Some(latency_ms) = record
            .latency_ms
            .filter(|value| value.is_finite() && *value >= 0.0)
        {
            self.llm_latency_ms += latency_ms;
            self.calls_with_latency += 1;
        }
    }
}

impl SessionStatsSnapshot {
    fn add_record(&mut self, mut record: RoutingRecord<'_>, session_id: &str, count_cost: bool) {
        if record.session_id.as_deref() != Some(session_id) {
            return;
        }
        if let Some(outcome) = record.outcome.take() {
            self.outcomes.push(outcome);
            return;
        }
        let model = match record.model.as_ref() {
            "" => "unknown",
            model => model,
        };
        let stats = self.models.entry(ModelId::from(model)).or_default();
        stats.add_record(&record, count_cost);
        // Older logs have no target identity; keep them only in the model aggregate.
        if !record.target.is_empty() {
            self.targets
                .entry(ModelId::from(record.target.as_ref()))
                .or_insert_with(|| SessionTargetStats {
                    model: model.to_string(),
                    reasoning_effort: record.reasoning_effort.as_deref().map(str::to_owned),
                    stats: SessionModelStats::default(),
                })
                .stats
                .add_record(&record, count_cost);
        }
        self.update_agents(
            record.agent_id.as_deref(),
            record.parent_agent_id.as_deref(),
            record.agent_role.as_deref(),
            record.agent_kind.as_deref(),
            record.delegated,
            |stats| stats.add_record(&record, count_cost),
        );
        if !count_cost {
            return;
        }
        self.cost.add(record.cost);
        if record.tier == "classifier" {
            self.routing_cost.add(record.cost);
        } else {
            self.answer_cost.add(record.cost);
        }
    }

    fn update_agents(
        &mut self,
        id: Option<&str>,
        parent: Option<&str>,
        role: Option<&str>,
        kind: Option<&str>,
        delegated: bool,
        update: impl Fn(&mut SessionModelStats),
    ) {
        if let Some(role) = role.filter(|r| !r.is_empty()) {
            update(self.agent_roles.entry(role.to_owned()).or_default());
        }
        if let Some(id) = id.filter(|id| !id.is_empty()) {
            let agent = self
                .agents
                .entry(id.to_owned())
                .or_insert_with(|| SessionAgentStats {
                    agent_id: Some(id.to_owned()),
                    parent_agent_id: parent.map(str::to_owned),
                    agent_role: role.map(str::to_owned),
                    agent_kind: kind.map(str::to_owned),
                    delegated,
                    stats: SessionModelStats::default(),
                });
            update(&mut agent.stats);
        }
    }

    /// Canonical spend includes every unique dispatch, including failed and cancelled work.
    fn add_attempt(&mut self, record: ProviderAttemptRecord) {
        let attempt = record.attempt;
        let agent = &record.context.agent;
        self.update_agents(
            agent.agent_id.as_deref(),
            agent.parent_agent_id.as_deref(),
            agent.role.as_deref(),
            agent.kind.as_deref(),
            agent.delegated,
            |stats| stats.cost.add(record.cost),
        );
        self.attempts.total_attempts = self.attempts.total_attempts.saturating_add(1);
        self.attempts.cost.add(record.cost);
        self.attempts
            .models
            .entry(attempt.provider_model.clone())
            .or_default()
            .add(record.cost);
        self.attempts
            .purposes
            .entry(attempt.purpose)
            .or_default()
            .add(record.cost);
        self.attempts
            .outcomes
            .entry(attempt.outcome)
            .or_default()
            .add(record.cost);
        if let Some(target) = attempt.target {
            self.targets
                .entry(target)
                .or_insert_with(|| SessionTargetStats {
                    model: attempt.provider_model.to_string(),
                    reasoning_effort: record.context.reasoning_effort,
                    stats: SessionModelStats::default(),
                })
                .stats
                .cost
                .add(record.cost);
        }
        self.models
            .entry(attempt.provider_model)
            .or_default()
            .cost
            .add(record.cost);
        self.cost.add(record.cost);
        match attempt.purpose {
            CallPurpose::Answer => self.answer_cost.add(record.cost),
            CallPurpose::Routing | CallPurpose::Decision => self.routing_cost.add(record.cost),
            CallPurpose::Auxiliary => self.auxiliary_cost.add(record.cost),
        }
    }

    /// Session totals are exactly the sum of the per-model stats, so they are
    /// derived once rather than accumulated alongside them.
    fn sum_totals(&mut self) {
        for stats in self.models.values() {
            self.total_calls = self.total_calls.saturating_add(stats.calls);
            self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(stats.prompt_tokens);
            self.total_cached_tokens = self.total_cached_tokens.saturating_add(stats.cached_tokens);
            self.total_cache_creation_tokens = self
                .total_cache_creation_tokens
                .saturating_add(stats.cache_creation_tokens);
            self.total_completion_tokens = self
                .total_completion_tokens
                .saturating_add(stats.completion_tokens);
            self.total_reasoning_tokens = self
                .total_reasoning_tokens
                .saturating_add(stats.reasoning_tokens);
            self.total_llm_latency_ms += stats.llm_latency_ms;
            self.calls_with_latency += stats.calls_with_latency;
        }
    }
}

/// Lets serde leave out a `false` flag, so it is written only when set.
fn is_false(flag: &bool) -> bool {
    !flag
}

/// Returns a header value only when it is present, non-empty, and valid text.
fn nonempty_header<'a>(headers: &'a http::HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .filter(|value| !value.is_empty())
        .and_then(|v| v.to_str().ok())
}

fn routing_log_error(path: &Path, error: std::io::Error) -> ServerError {
    ServerError::new(format!(
        "failed to initialize routing log {}: {error}",
        path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Missing, empty, and non-text origin headers remain absent even with a User-Agent.
    #[test]
    fn unusable_origin_is_not_inferred_from_user_agent() {
        for origin in [
            None,
            Some(http::HeaderValue::from_static("")),
            Some(http::HeaderValue::from_bytes(b"\xff").expect("header")),
        ] {
            let mut headers = http::HeaderMap::new();
            headers.insert(
                "user-agent",
                http::HeaderValue::from_static("codex-cli/1.0"),
            );
            if let Some(origin) = origin {
                headers.insert(ORIGIN_HEADER, origin);
            }
            let metadata = Metadata {
                http_headers: Some(headers),
                ..Default::default()
            };
            assert!(RoutingLogContext::from_metadata(&metadata).origin.is_none());
        }
        assert!(
            RoutingLogContext::from_metadata(&Metadata::default())
                .origin
                .is_none()
        );
    }

    #[test]
    fn a_delegated_call_records_its_agent_lineage() -> Result<(), Box<dyn std::error::Error>> {
        let metadata = Metadata {
            session_id: Some("session-1".to_string()),
            turn_id: Some("turn-1".to_string()),
            agent_id: Some("child-7".to_string()),
            parent_agent_id: Some("thread-1".to_string()),
            is_subagent: true,
            is_delegated_work: true,
            agent_kind: Some("review".to_string()),
            agent_role: Some("reviewer".to_string()),
            ..Metadata::default()
        };
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("routing.jsonl");
        let mut log = RoutingLog::new(&path).expect("routing log");
        let usage = Usage {
            input_tokens: Some(40),
            output_tokens: Some(15),
            reasoning_tokens: Some(6),
            ..Usage::default()
        };
        log.append(
            RoutingLogContext::from_metadata(&metadata).with_route("model-router", "passthrough"),
            "worker",
            "worker-model",
            None,
            &usage,
            Some(Duration::from_millis(250)),
        )
        .expect("append");
        let line = fs::read_to_string(&path).expect("read log");
        let record: serde_json::Value = serde_json::from_str(line.trim()).expect("json record");

        assert_eq!(record["session_id"], "session-1");
        assert_eq!(record["turn_id"], "turn-1");
        assert_eq!(record["agent_id"], "child-7");
        assert_eq!(record["parent_agent_id"], "thread-1");
        assert_eq!(record["delegated"], true);
        assert_eq!(record["agent_kind"], "review");
        assert_eq!(record["agent_role"], "reviewer");
        assert!(record.get("subagent_identity_unsupported").is_none());
        assert!(record["started_ts"].as_str().is_some());
        assert_eq!(record["latency_ms"], 250.0);

        let stats = snapshot(&path, "session-1")?.ok_or("missing session stats")?;
        assert_eq!(stats.total_reasoning_tokens, 6);
        assert_eq!(stats.total_llm_latency_ms, 250.0);
        let agent = &stats.agents["child-7"];
        assert_eq!(agent.agent_role.as_deref(), Some("reviewer"));
        assert_eq!(agent.parent_agent_id.as_deref(), Some("thread-1"));
        assert!(agent.delegated);
        assert_eq!(agent.stats.calls, 1);
        assert_eq!(agent.stats.reasoning_tokens, 6);
        assert_eq!(agent.stats.llm_latency_ms, 250.0);
        assert_eq!(stats.agent_roles["reviewer"].calls, 1);
        Ok(())
    }

    /// Only the requested session is counted, absent fields fall back to zero
    /// and `unknown`, and an unparseable line does not abort the scan.
    #[test]
    fn snapshot_counts_only_the_requested_session() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("routing.jsonl");
        fs::write(
            &path,
            concat!(
                r#"{"session_id":"a","model":"m1","agent_id":"role:worker","prompt_tokens":10,"completion_tokens":2}"#,
                "\n",
                r#"{"session_id":"b","model":"m1","prompt_tokens":99,"completion_tokens":99}"#,
                "\n",
                "not json\n",
                r#"{"record_type":"future_event","session_id":"a","model":"m1","prompt_tokens":99}"#,
                "\n",
                r#"{"record_type":null,"session_id":"a","model":"m1","prompt_tokens":99}"#,
                "\n",
                r#"{"record_type":"provider_attempt","session_id":"a","model":"m1"}"#,
                "\n",
                r#"{"session_id":"a","agent_role":"worker","prompt_tokens":5}"#,
                "\n",
            ),
        )
        .expect("write log");

        let stats = snapshot(&path, "a").expect("read log").expect("session a");
        assert_eq!(stats.total_calls, 2);
        assert_eq!(stats.total_prompt_tokens, 15);
        assert_eq!(stats.total_completion_tokens, 2);
        assert_eq!(stats.models["m1"].calls, 1);
        assert_eq!(stats.calls_with_latency, 0);
        assert_eq!(stats.agents["role:worker"].stats.prompt_tokens, 10);
        assert_eq!(stats.agent_roles["worker"].prompt_tokens, 5);
        assert!(stats.targets.is_empty());
        assert_eq!(stats.models["unknown"].prompt_tokens, 5);
        assert!(snapshot(&path, "missing").expect("read log").is_none());
    }

    /// Builds a terminal dispatch with deterministic identities for durable-log tests.
    fn attempt(id: &str, model: &str, cost: Option<f64>) -> AttemptUsage {
        AttemptUsage {
            request_id: "observed".to_string(),
            logical_call_id: "logical-call".to_string(),
            attempt_id: id.to_string(),
            retry: false,
            purpose: CallPurpose::Answer,
            target: Some(model.into()),
            provider_model: model.into(),
            outcome: AttemptOutcome::Success,
            status_code: Some(200),
            usage: Some(Usage {
                input_tokens: Some(10),
                output_tokens: Some(5),
                provider_cost: cost,
                ..Usage::default()
            }),
            usage_final: true,
            duration_ms: 4.0,
        }
    }

    /// Retry spend replaces only its own request's legacy rows, regardless of row order.
    #[test]
    fn attempts_are_canonical_per_request_and_deduplicated_after_restart() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("routing.jsonl");
        let mut log = RoutingLog::new(&path).expect("routing log");
        let context = RoutingLogContext::from_metadata(&Metadata {
            session_id: Some("session".to_string()),
            ..Metadata::default()
        });
        let observed = context.clone().with_request_id("observed".to_string());
        let usage = |provider_cost| Usage {
            input_tokens: Some(10),
            output_tokens: Some(5),
            provider_cost: Some(provider_cost),
            ..Usage::default()
        };
        log.append(
            observed.clone(),
            "answer",
            "answer",
            None,
            &usage(9.0),
            None,
        )
        .expect("logical answer");
        log.append(context.clone(), "old", "old", None, &usage(0.4), None)
            .expect("old log schema fallback");
        let mut failed = attempt("failed", "router", Some(0.1));
        failed.purpose = CallPurpose::Routing;
        failed.outcome = AttemptOutcome::Error;
        failed.status_code = Some(503);
        let mut retry = attempt("retry", "router", Some(0.2));
        retry.purpose = CallPurpose::Routing;
        let mut answer = attempt("answer", "answer", Some(0.3));
        answer.logical_call_id = "answer-call".to_string();
        for record in [failed, retry, answer.clone()] {
            log.append_attempt(context.clone(), record, &Pricing::default())
                .expect("provider attempt");
        }
        log.append(
            observed,
            "router",
            "router",
            Some("classifier"),
            &usage(8.0),
            None,
        )
        .expect("legacy routing summary");
        log.append(
            context
                .clone()
                .with_request_id("unobserved-custom-client".to_string()),
            "custom",
            "custom",
            None,
            &usage(0.5),
            None,
        )
        .expect("custom client fallback");
        drop(log);

        // Reopening the log must preserve recorded costs and deduplicate persisted IDs.
        let mut reopened = RoutingLog::new(&path).expect("reopened routing log");
        reopened
            .append_attempt(context, answer, &Pricing::default())
            .expect("duplicate delivered after restart");
        let stats = snapshot(&path, "session")
            .expect("snapshot")
            .expect("session");
        assert!((stats.cost.known_usd - 1.5).abs() < 1e-12);
        assert_eq!(stats.cost.provider_reported_calls, 5);
        assert_eq!(stats.cost.unknown_calls, 0);
        assert!((stats.answer_cost.known_usd - 1.2).abs() < 1e-12);
        assert!((stats.routing_cost.known_usd - 0.3).abs() < 1e-12);
        assert_eq!(stats.total_calls, 4);
        assert_eq!(stats.total_prompt_tokens, 40);
        assert_eq!(stats.attempts.total_attempts, 3);
        assert_eq!(stats.attempts.models["router"].attempts, 2);
        assert_eq!(stats.attempts.purposes[&CallPurpose::Routing].attempts, 2);
        assert_eq!(stats.attempts.outcomes[&AttemptOutcome::Error].attempts, 1);
        assert_eq!(
            stats.attempts.outcomes[&AttemptOutcome::Success].attempts,
            2
        );
        assert!((stats.models["router"].cost.known_usd - 0.3).abs() < 1e-12);
        assert_eq!(stats.models["router"].calls, 1);
        assert_eq!(stats.models["answer"].calls, 1);
    }

    /// Canonical costs replace only their own target, with aliases or provider dispatch keys.
    #[test]
    fn native_attempts_replace_only_their_target_even_without_an_alias() {
        for target in [Some("native-alias"), None] {
            let dir = tempfile::tempdir().expect("temp dir");
            let path = dir.path().join("routing.jsonl");
            let mut log = RoutingLog::new(&path).expect("routing log");
            let context = RoutingLogContext::from_metadata(&Metadata {
                session_id: Some("mixed".to_string()),
                ..Metadata::default()
            })
            .with_request_id("observed".to_string());
            let mut native = attempt("native", "shared-provider", Some(0.02));
            native.target = target.map(ModelId::from);
            native.purpose = if target.is_some() {
                CallPurpose::Routing
            } else {
                CallPurpose::Decision
            };
            let purpose = native.purpose;
            log.append_attempt(context.clone(), native, &Pricing::default())
                .expect("native attempt");
            // A conflicting legacy charge proves that the canonical attempt replaces it.
            for (target, cost) in [
                (target.unwrap_or("shared-provider"), 9.0),
                ("custom-alias", 0.05),
            ] {
                log.append(
                    context.clone(),
                    target,
                    "shared-provider",
                    None,
                    &Usage {
                        provider_cost: Some(cost),
                        ..Usage::default()
                    },
                    None,
                )
                .expect("logical summary");
            }
            let stats = snapshot(&path, "mixed")
                .expect("snapshot")
                .expect("mixed session");
            assert!((stats.cost.known_usd - 0.07).abs() < 1e-12);
            assert_eq!(stats.cost.provider_reported_calls, 2);
            assert_eq!(stats.cost.unknown_calls, 0);
            assert_eq!(stats.total_calls, 2);
            assert_eq!(stats.attempts.total_attempts, 1);
            assert_eq!(stats.attempts.purposes[&purpose].attempts, 1);
            assert!((stats.models["shared-provider"].cost.known_usd - 0.07).abs() < 1e-12);
            assert!((stats.targets["custom-alias"].stats.cost.known_usd - 0.05).abs() < 1e-12);
        }
    }

    /// Incomplete usage stays unknown unless the provider supplied a valid charge, including zero.
    #[test]
    fn partial_usage_preserves_unknown_cost_and_explicit_zero() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("routing.jsonl");
        let mut log = RoutingLog::new(&path).expect("routing log");
        let context = RoutingLogContext::from_metadata(&Metadata {
            session_id: Some("session".to_string()),
            ..Metadata::default()
        });
        let pricing =
            Pricing::parse(br#"{"priced":{"input":1,"output":1,"cache_read":1,"cache_write":1}}"#)
                .expect("pricing");
        let complete = attempt("complete", "priced", None);
        let mut partial = attempt("partial", "priced", None);
        partial.usage_final = false;
        partial.outcome = AttemptOutcome::Cancelled;
        let mut zero = attempt("zero", "priced", Some(0.0));
        zero.usage_final = false;
        zero.purpose = CallPurpose::Decision;
        zero.outcome = AttemptOutcome::Error;
        let mut absent = attempt("absent", "unpriced", None);
        absent.usage = None;
        absent.purpose = CallPurpose::Auxiliary;
        absent.usage_final = false;
        for record in [complete, partial, zero, absent] {
            log.append_attempt(context.clone(), record, &pricing)
                .expect("provider attempt");
        }
        let stats = snapshot(&path, "session")
            .expect("snapshot")
            .expect("attempt-only session");
        assert_eq!(stats.total_calls, 0);
        assert_eq!(stats.total_prompt_tokens, 0);
        assert_eq!(stats.total_completion_tokens, 0);
        assert_eq!(stats.models["priced"].calls, 0);
        assert_eq!(stats.attempts.total_attempts, 4);
        assert_eq!(stats.cost.unknown_calls, 2);
        assert_eq!(stats.cost.estimated_calls, 1);
        assert_eq!(stats.cost.provider_reported_calls, 1);
        assert_eq!(stats.cost.total_usd, None);
        assert!((stats.cost.known_usd - 0.000015).abs() < 1e-12);
        assert_eq!(
            stats.attempts.outcomes[&AttemptOutcome::Cancelled]
                .cost
                .unknown_calls,
            1
        );
        assert_eq!(
            stats.attempts.purposes[&CallPurpose::Decision]
                .cost
                .total_usd,
            Some(0.0)
        );
        assert_eq!(stats.routing_cost.provider_reported_calls, 1);
        assert_eq!(stats.routing_cost.unknown_calls, 0);
        assert_eq!(stats.auxiliary_cost.unknown_calls, 1);
        assert_eq!(stats.answer_cost.unknown_calls, 1);
    }
}
