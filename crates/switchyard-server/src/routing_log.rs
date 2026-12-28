// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Writes append-only routing logs and reads session stat snapshots.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use humantime::format_rfc3339_millis;
use libsy::OutcomeMetadata;
use serde::{Deserialize, Serialize};
use switchyard_costs::{CostTotals, Pricing, RecordedCost};
use switchyard_protocol::{AttemptOutcome, AttemptUsage, CallPurpose, Metadata, ModelId, Usage};

use crate::usage_metrics::token_usage;
use crate::{CLASSIFIER_TIER, ServerError, ServerResult};

const LEGACY_SESSION_ID_HEADER: &str = "proxy_x_session_id";
const ORIGIN_HEADER: &str = "x-switchyard-origin";
const TASK_HEADER: &str = "x-switchyard-intake-task";
const TRIAL_ID_HEADER: &str = "x-switchyard-trial-id";

/// Appends JSONL records to one routing log file.
pub(crate) struct RoutingLog {
    file: fs::File,
    pub(crate) pricing: Arc<Pricing>,
}

impl RoutingLog {
    pub(crate) fn new(path: impl Into<PathBuf>) -> ServerResult<Self> {
        let path = path.into();
        let err = |e| {
            ServerError::new(format!(
                "failed to initialize routing log {}: {e}",
                path.display()
            ))
        };
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(err)?;
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(err)?;
        Ok(Self {
            file,
            pricing: Arc::new(Pricing::bundled().map_err(ServerError::new)?),
        })
    }

    /// Writes one finished call record as a single JSON line.
    pub(crate) fn append(
        &mut self,
        context: RoutingLogContext,
        target: &str,
        model: &str,
        tier: Option<&str>,
        usage: &Usage,
        duration: Option<Duration>,
    ) -> std::io::Result<()> {
        let is_answer = tier.is_none();
        let tokens = token_usage(usage);
        let finished_at = SystemTime::now();
        let pricing = context.pricing.as_deref().unwrap_or(&self.pricing);
        let mut logical_call_id = context.logical_call_id.as_deref();
        if is_answer && logical_call_id.is_none() {
            logical_call_id = context
                .answer
                .get()
                .and_then(|answer| answer.logical_call_id.as_deref());
        }
        let cache_creation_1h_tokens = usage
            .cache
            .as_ref()
            .and_then(|c| c.cache_creation_1h_input_tokens)
            .unwrap_or(0);
        let started_ts = duration
            .and_then(|d| finished_at.checked_sub(d))
            .map(|ts| rfc3339(ts).into());
        self.append_record(&RoutingRecord {
            request_id: context.request_id.map(Cow::Owned),
            logical_call_id: logical_call_id.map(Cow::Borrowed),
            cost: pricing.cost(model, usage),
            success: Some(context.success),
            usage_complete: Some(usage.input_tokens.is_some() && usage.output_tokens.is_some()),
            prompt_bytes: if is_answer {
                context.prompt_bytes
            } else {
                None
            },
            started_ts,
            ts: rfc3339(finished_at).into(),
            latency_ms: duration.map(|d| d.as_secs_f64() * 1_000.0),
            identity: context.identity,
            model: model.into(),
            target: target.into(),
            tier: tier.unwrap_or("").into(),
            prompt_tokens: tokens.prompt_tokens,
            cached_tokens: tokens.cached_tokens,
            cache_creation_tokens: tokens.cache_creation_tokens,
            cache_creation_1h_tokens,
            completion_tokens: tokens.completion_tokens,
            reasoning_tokens: tokens.reasoning_tokens,
            total_tokens: tokens
                .prompt_tokens
                .saturating_add(tokens.completion_tokens),
            ..Default::default()
        })
    }

    /// Writes one provider attempt with the cost captured when the request started.
    pub(crate) fn append_attempt(
        &mut self,
        identity: RoutingIdentity,
        attempt: AttemptUsage,
        cost: Option<RecordedCost>,
    ) -> std::io::Result<()> {
        self.append_record(&ProviderAttemptRecord {
            record_type: RecordType::ProviderAttempt,
            ts: rfc3339(SystemTime::now()),
            identity,
            attempt,
            cost,
        })
    }

    pub(crate) fn append_outcome(
        &mut self,
        context: &RoutingLogContext,
        metadata: OutcomeMetadata,
    ) -> std::io::Result<()> {
        self.append_record(&OutcomeRecord {
            session_id: context.identity.session_id.as_deref(),
            request_id: context.request_id.as_deref(),
            outcome: LoggedOutcome {
                ts: rfc3339(SystemTime::now()),
                route_id: context.identity.route_id.clone(),
                turn_id: context.identity.turn_id.clone(),
                agent_id: context.identity.agent.agent_id.clone(),
                parent_agent_id: context.identity.agent.parent_agent_id.clone(),
                metadata,
            },
        })
    }

    fn append_record(&mut self, record: &impl Serialize) -> std::io::Result<()> {
        let mut line = serde_json::to_vec(record).map_err(std::io::Error::other)?;
        line.push(b'\n');
        self.file.write_all(&line)
    }
}

/// Reads complete records for one session without locking the writer.
pub(crate) fn snapshot(
    path: &Path,
    session_id: &str,
) -> std::io::Result<Option<SessionStatsSnapshot>> {
    let mut snap = SessionStatsSnapshot {
        session_id: session_id.to_string(),
        ..Default::default()
    };
    // An attempt can arrive after its call. Scan the same file and byte range twice
    // so a rotation or append cannot change which attempts cover the calls.
    let mut file = fs::File::open(path)?;
    let length = file.metadata()?.len();
    let mut covered_calls = HashMap::new();
    let mut seen_attempts = HashSet::new();
    read_records(&file, length, |line| {
        let Ok(mut record) = serde_json::from_slice::<ProviderAttemptRecord>(line) else {
            return;
        };
        if record.identity.session_id.as_deref() == Some(session_id)
            && seen_attempts.insert(std::mem::take(&mut record.attempt.attempt_id))
        {
            let attempt = &mut record.attempt;
            let id = std::mem::take(&mut attempt.logical_call_id);
            covered_calls.entry(id).or_insert_with(|| {
                // Decision targets come from the dispatch. An empty name means aliases shared it.
                (attempt.purpose == CallPurpose::Decision)
                    .then(|| attempt.target.clone().unwrap_or_default())
            });
            snap.add_attempt(record);
        }
    })?;
    drop(seen_attempts);
    file.rewind()?;
    read_records(&file, length, |line| {
        let Ok(mut record) = serde_json::from_slice::<RoutingRecord>(line) else {
            return;
        };
        if record.record_type != RecordType::Untyped
            || record.identity.session_id.as_deref() != Some(session_id)
        {
            return;
        }
        // A call keeps its own charge if the log has no matching attempt.
        let covered = record
            .logical_call_id
            .as_deref()
            .and_then(|id| covered_calls.get(id));
        if let Some(Some(target)) = covered {
            record.target = Cow::Borrowed(target.as_str());
        }
        snap.add_record(record, covered.is_none());
    })?;
    snap.sum_totals();
    let has_data =
        snap.total_calls > 0 || snap.attempts.total_attempts > 0 || !snap.outcomes.is_empty();
    Ok(has_data.then_some(snap))
}

/// Scans complete newline-terminated lines up to `length` bytes and ignores partial tails.
fn read_records(file: &fs::File, length: u64, mut visit: impl FnMut(&[u8])) -> std::io::Result<()> {
    let mut reader = BufReader::with_capacity(64 * 1024, file.take(length));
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

/// Holds agent identity from request metadata so child calls stay separate from parent turns.
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub(crate) struct AgentIdentity {
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_agent_id: Option<String>,
    /// Marks this call as delegated work when `Metadata::is_subagent_work` is true.
    #[serde(skip_serializing_if = "is_false")]
    delegated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_role: Option<String>,
    /// Marks callers that cannot report child agent IDs.
    #[serde(skip_serializing_if = "is_false")]
    subagent_identity_unsupported: bool,
}

/// Holds routing metadata shared by logical call rows and provider attempt rows.
#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub(crate) struct RoutingIdentity {
    route_id: String,
    algorithm: String,
    origin: Option<String>,
    task: Option<String>,
    trial_id: Option<String>,
    session_id: Option<String>,
    turn_id: Option<String>,
    #[serde(flatten)]
    agent: AgentIdentity,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
}

impl RoutingIdentity {
    pub(crate) fn with_reasoning_effort(mut self, effort: Option<&str>) -> Self {
        self.reasoning_effort = effort.map(str::to_owned);
        self
    }
}

/// Holds request metadata until route resolution attaches the route ID and algorithm.
#[derive(Clone, Default)]
pub(crate) struct RoutingLogContext {
    request_id: Option<String>,
    logical_call_id: Option<String>,
    identity: RoutingIdentity,
    pricing: Option<Arc<Pricing>>,
    prompt_bytes: Option<u64>,
    success: bool,
    answer: Arc<OnceLock<AnswerDispatch>>,
}

struct AnswerDispatch {
    observed: Instant,
    duration: Duration,
    logical_call_id: Option<String>,
}

impl RoutingLogContext {
    /// Captures the session ID from request metadata, falling back to `proxy_x_session_id`.
    pub(crate) fn from_metadata(metadata: &Metadata) -> Self {
        let headers = metadata.http_headers.as_ref();
        let header = |name| {
            headers?
                .get(name)?
                .to_str()
                .ok()
                .filter(|v| !v.is_empty())
                .map(str::to_string)
        };
        Self {
            identity: RoutingIdentity {
                origin: header(ORIGIN_HEADER),
                task: header(TASK_HEADER),
                trial_id: header(TRIAL_ID_HEADER),
                turn_id: metadata.turn_id.clone(),
                session_id: metadata
                    .session_id
                    .clone()
                    .or_else(|| header(LEGACY_SESSION_ID_HEADER)),
                agent: AgentIdentity {
                    agent_id: metadata.agent_id.clone(),
                    parent_agent_id: metadata.parent_agent_id.clone(),
                    delegated: metadata.is_subagent_work(),
                    agent_kind: metadata.agent_kind.clone(),
                    agent_role: metadata.agent_role.clone(),
                    subagent_identity_unsupported: metadata.subagent_identity_unsupported,
                },
                ..Default::default()
            },
            success: true,
            ..Default::default()
        }
    }

    pub(crate) fn identity(&self) -> &RoutingIdentity {
        &self.identity
    }

    pub(crate) fn with_pricing(mut self, pricing: Arc<Pricing>) -> Self {
        self.pricing = Some(pricing);
        self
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

    pub(crate) fn with_logical_call_id(mut self, id: Option<String>) -> Self {
        self.logical_call_id = id;
        self
    }

    pub(crate) fn dispatched(&self, duration: Duration, logical_call_id: Option<String>) {
        let _ = self.answer.set(AnswerDispatch {
            observed: Instant::now(),
            duration,
            logical_call_id,
        });
    }

    pub(crate) fn answer_duration(&self, streaming: bool) -> Option<Duration> {
        let answer = self.answer.get()?;
        if streaming {
            Some(answer.duration + answer.observed.elapsed())
        } else {
            Some(answer.duration)
        }
    }

    pub(crate) fn with_request_id(mut self, request_id: String) -> Self {
        self.request_id = Some(request_id);
        self
    }

    pub(crate) fn with_reasoning_effort(mut self, effort: Option<&str>) -> Self {
        self.identity = self.identity.with_reasoning_effort(effort);
        self
    }

    pub(crate) fn with_route(mut self, route_id: impl Into<String>, algorithm: &str) -> Self {
        self.identity.route_id = route_id.into();
        self.identity.algorithm = algorithm.to_string();
        self
    }
}

#[derive(Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum RecordType {
    // Only a missing field identifies a call or outcome. Explicit null and unknown tags are invalid.
    #[default]
    #[serde(skip)]
    Untyped,
    ProviderAttempt,
}

#[derive(Deserialize, Serialize)]
struct ProviderAttemptRecord {
    record_type: RecordType,
    ts: String,
    #[serde(flatten)]
    identity: RoutingIdentity,
    #[serde(flatten)]
    attempt: AttemptUsage,
    cost: Option<RecordedCost>,
}

#[derive(Serialize)]
struct OutcomeRecord<'a> {
    session_id: Option<&'a str>,
    request_id: Option<&'a str>,
    outcome: LoggedOutcome,
}

/// Defines the JSONL row fields shared by `RoutingLog::append` and `snapshot`.
#[derive(Default, Deserialize, Serialize)]
#[serde(default)]
struct RoutingRecord<'a> {
    #[serde(skip_serializing)]
    record_type: RecordType,
    #[serde(skip_serializing_if = "Option::is_none")]
    outcome: Option<LoggedOutcome>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    request_id: Option<Cow<'a, str>>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    logical_call_id: Option<Cow<'a, str>>,
    cost: Option<RecordedCost>,
    success: Option<bool>,
    usage_complete: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_bytes: Option<u64>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    started_ts: Option<Cow<'a, str>>,
    #[serde(borrow)]
    ts: Cow<'a, str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    latency_ms: Option<f64>,
    #[serde(flatten)]
    identity: RoutingIdentity,
    /// Pricing uses the provider model. Several configured targets can share it.
    #[serde(borrow)]
    model: Cow<'a, str>,
    #[serde(borrow, skip_serializing_if = "str::is_empty")]
    target: Cow<'a, str>,
    #[serde(borrow)]
    tier: Cow<'a, str>,
    prompt_tokens: u64,
    cached_tokens: u64,
    cache_creation_tokens: u64,
    #[serde(skip_serializing_if = "is_zero")]
    cache_creation_1h_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    total_tokens: u64,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

fn is_false(flag: &bool) -> bool {
    !flag
}

fn rfc3339(ts: SystemTime) -> String {
    format_rfc3339_millis(ts).to_string()
}

/// Holds the session totals returned by `/v1/routing/session-stats`.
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

#[derive(Default, Serialize)]
struct SessionAttemptStats {
    total_attempts: u64,
    cost: CostTotals,
    models: BTreeMap<ModelId, AttemptStats>,
    purposes: BTreeMap<CallPurpose, AttemptStats>,
    outcomes: BTreeMap<AttemptOutcome, AttemptStats>,
}

#[derive(Default, Serialize)]
struct AttemptStats {
    attempts: u64,
    cost: CostTotals,
}

impl AttemptStats {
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
    #[serde(flatten)]
    identity: AgentIdentity,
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
        if let Some(ms) = record.latency_ms.filter(|v| v.is_finite() && *v >= 0.0) {
            self.llm_latency_ms += ms;
            self.calls_with_latency += 1;
        }
    }
}

impl SessionStatsSnapshot {
    fn target_stats_mut(
        &mut self,
        target: ModelId,
        model: &str,
        reasoning_effort: Option<&str>,
    ) -> &mut SessionModelStats {
        let target = self
            .targets
            .entry(target)
            .or_insert_with(|| SessionTargetStats {
                model: model.to_owned(),
                reasoning_effort: reasoning_effort.map(str::to_owned),
                stats: SessionModelStats::default(),
            });
        &mut target.stats
    }

    fn add_record(&mut self, mut record: RoutingRecord<'_>, count_cost: bool) {
        if let Some(outcome) = record.outcome.take() {
            self.outcomes.push(outcome);
            return;
        }
        let model = if record.model.is_empty() {
            "unknown"
        } else {
            record.model.as_ref()
        };
        self.models
            .entry(ModelId::from(model))
            .or_default()
            .add_record(&record, count_cost);
        if !record.target.is_empty() {
            let effort = record.identity.reasoning_effort.as_deref();
            self.target_stats_mut(record.target.as_ref().into(), model, effort)
                .add_record(&record, count_cost);
        }
        self.update_agents(&record.identity.agent, |s| {
            s.add_record(&record, count_cost)
        });
        if count_cost {
            self.cost.add(record.cost);
            let bucket = if record.tier == CLASSIFIER_TIER {
                &mut self.routing_cost
            } else {
                &mut self.answer_cost
            };
            bucket.add(record.cost);
        }
    }

    fn update_agents(&mut self, agent: &AgentIdentity, update: impl Fn(&mut SessionModelStats)) {
        if let Some(role) = agent.agent_role.as_deref().filter(|r| !r.is_empty()) {
            update(self.agent_roles.entry(role.to_owned()).or_default());
        }
        if let Some(id) = agent.agent_id.as_deref().filter(|id| !id.is_empty()) {
            let entry = self.agents.entry(id.to_owned()).or_insert_with(|| {
                let mut identity = agent.clone();
                identity.subagent_identity_unsupported = false;
                SessionAgentStats {
                    identity,
                    stats: SessionModelStats::default(),
                }
            });
            update(&mut entry.stats);
        }
    }

    /// Counts spend for every unique provider attempt, including failed and cancelled calls.
    fn add_attempt(&mut self, record: ProviderAttemptRecord) {
        let (attempt, cost) = (record.attempt, record.cost);
        self.update_agents(&record.identity.agent, |s| s.cost.add(cost));
        self.attempts.total_attempts = self.attempts.total_attempts.saturating_add(1);
        self.attempts.cost.add(cost);
        self.attempts
            .models
            .entry(attempt.provider_model.clone())
            .or_default()
            .add(cost);
        self.attempts
            .purposes
            .entry(attempt.purpose)
            .or_default()
            .add(cost);
        self.attempts
            .outcomes
            .entry(attempt.outcome)
            .or_default()
            .add(cost);
        if let Some(target) = attempt.target {
            self.target_stats_mut(
                target,
                &attempt.provider_model,
                record.identity.reasoning_effort.as_deref(),
            )
            .cost
            .add(cost);
        }
        self.models
            .entry(attempt.provider_model)
            .or_default()
            .cost
            .add(cost);
        self.cost.add(cost);
        match attempt.purpose {
            CallPurpose::Answer => self.answer_cost.add(cost),
            CallPurpose::Routing | CallPurpose::Decision => self.routing_cost.add(cost),
            CallPurpose::Auxiliary => self.auxiliary_cost.add(cost),
        }
    }

    fn sum_totals(&mut self) {
        for s in self.models.values() {
            self.total_calls = self.total_calls.saturating_add(s.calls);
            self.total_prompt_tokens = self.total_prompt_tokens.saturating_add(s.prompt_tokens);
            self.total_cached_tokens = self.total_cached_tokens.saturating_add(s.cached_tokens);
            self.total_cache_creation_tokens = self
                .total_cache_creation_tokens
                .saturating_add(s.cache_creation_tokens);
            self.total_completion_tokens = self
                .total_completion_tokens
                .saturating_add(s.completion_tokens);
            self.total_reasoning_tokens = self
                .total_reasoning_tokens
                .saturating_add(s.reasoning_tokens);
            self.total_llm_latency_ms += s.llm_latency_ms;
            self.calls_with_latency += s.calls_with_latency;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Missing, empty, and non-text origin headers remain absent even with a User-Agent.
    #[test]
    fn unusable_origin_is_not_inferred_from_user_agent() -> TestResult {
        for origin in [
            None,
            Some(http::HeaderValue::from_static("")),
            Some(http::HeaderValue::from_bytes(b"\xff")?),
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
            assert!(
                RoutingLogContext::from_metadata(&metadata)
                    .identity
                    .origin
                    .is_none()
            );
        }
        assert!(
            RoutingLogContext::from_metadata(&Metadata::default())
                .identity
                .origin
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn a_delegated_call_records_its_agent_lineage() -> TestResult {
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
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("routing.jsonl");
        let mut log = RoutingLog::new(&path)?;
        log.append(
            RoutingLogContext::from_metadata(&metadata).with_route("model-router", "passthrough"),
            "worker",
            "worker-model",
            None,
            &Usage::default(),
            None,
        )?;
        let line = fs::read_to_string(&path)?;
        let record: serde_json::Value = serde_json::from_str(line.trim())?;

        assert_eq!(record["session_id"], "session-1");
        assert_eq!(record["turn_id"], "turn-1");
        assert_eq!(record["agent_id"], "child-7");
        assert_eq!(record["parent_agent_id"], "thread-1");
        assert_eq!(record["delegated"], true);
        assert_eq!(record["agent_kind"], "review");
        assert_eq!(record["agent_role"], "reviewer");
        assert!(record.get("subagent_identity_unsupported").is_none());
        Ok(())
    }

    /// Only the requested session is counted, absent fields fall back to zero
    /// and `unknown`, and an unparseable line does not abort the scan.
    #[test]
    fn snapshot_counts_only_the_requested_session() -> TestResult {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("routing.jsonl");
        fs::write(
            &path,
            concat!(
                r#"{"session_id":"a","model":"m1","fallback_reason":"unavailable","prompt_tokens":10,"completion_tokens":2}"#,
                "\n",
                r#"{"session_id":"b","model":"m1","prompt_tokens":99,"completion_tokens":99}"#,
                "\n",
                "not json\n",
                r#"{"session_id":"a","origin":"custom-agent","prompt_tokens":5}"#,
                "\n",
            ),
        )?;

        let stats = snapshot(&path, "a")?.ok_or("session a")?;
        assert_eq!(stats.total_calls, 2);
        assert_eq!(stats.total_prompt_tokens, 15);
        assert_eq!(stats.total_completion_tokens, 2);
        assert_eq!(stats.models["m1"].calls, 1);
        assert!(stats.targets.is_empty());
        assert_eq!(stats.models["unknown"].prompt_tokens, 5);
        assert!(snapshot(&path, "missing")?.is_none());
        Ok(())
    }
}
