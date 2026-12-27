// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Writes append-only routing logs and reads session stat snapshots.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use humantime::format_rfc3339_millis;
use libsy::OutcomeMetadata;
use serde::{Deserialize, Serialize};
use switchyard_costs::{CostTotals, Pricing, RecordedCost};
use switchyard_protocol::{AttemptOutcome, AttemptUsage, CallPurpose, Metadata, ModelId, Usage};

use crate::usage_metrics::token_usage;
use crate::{ServerError, ServerResult};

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
        let logical_call_id = context
            .logical_call_id
            .as_deref()
            .or_else(|| {
                is_answer
                    .then(|| context.answer.get()?.logical_call_id.as_deref())
                    .flatten()
            })
            .map(Cow::Borrowed);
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
            logical_call_id,
            cost: self.pricing.cost(model, usage),
            success: Some(context.success),
            usage_complete: Some(usage.input_tokens.is_some() && usage.output_tokens.is_some()),
            prompt_bytes: is_answer.then_some(context.prompt_bytes).flatten(),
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
            record_type: ProviderAttemptRecordType::ProviderAttempt,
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
    // Read the same byte prefix twice because attempts can arrive after their logical row.
    let length = fs::metadata(path)?.len();
    let (mut covered_calls, mut seen_attempts) = (HashSet::new(), HashSet::new());
    read_records(path, length, |line| {
        let Ok(mut record) = serde_json::from_slice::<ProviderAttemptRecord>(line) else {
            return;
        };
        if record.identity.session_id.as_deref() == Some(session_id)
            && seen_attempts.insert(std::mem::take(&mut record.attempt.attempt_id))
        {
            covered_calls.insert(std::mem::take(&mut record.attempt.logical_call_id));
            snap.add_attempt(record);
        }
    })?;
    drop(seen_attempts);
    read_records(path, length, |line| {
        let Ok(record) = serde_json::from_slice::<RoutingRecord>(line) else {
            return;
        };
        if !record.has_record_type && record.identity.session_id.as_deref() == Some(session_id) {
            // Skip logical-row cost when pass 1 already saw provider attempts for this call; only
            // legacy logs without attempt rows use logical-row spend.
            let count_cost = record
                .logical_call_id
                .as_deref()
                .is_none_or(|id| !covered_calls.contains(id));
            snap.add_record(record, count_cost);
        }
    })?;
    snap.sum_totals();
    let has_data =
        snap.total_calls > 0 || snap.attempts.total_attempts > 0 || !snap.outcomes.is_empty();
    Ok(has_data.then_some(snap))
}

/// Scans complete newline-terminated lines up to `length` bytes and ignores partial tails.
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
        let a = self.answer.get()?;
        Some(
            a.duration
                + if streaming {
                    a.observed.elapsed()
                } else {
                    Duration::ZERO
                },
        )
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

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ProviderAttemptRecordType {
    ProviderAttempt,
}

#[derive(Deserialize, Serialize)]
struct ProviderAttemptRecord {
    record_type: ProviderAttemptRecordType,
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
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    logical_call_id: Option<Cow<'a, str>>,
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
    #[serde(flatten)]
    identity: RoutingIdentity,
    model: Cow<'a, str>,
    #[serde(default, borrow)]
    target: Cow<'a, str>,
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

// Any `record_type` field, including null, marks a typed row so pass 2 skips it as a logical call.
fn record_type_present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    serde::de::IgnoredAny::deserialize(d).map(|_| true)
}

fn is_zero(v: &u64) -> bool {
    *v == 0
}
fn is_false(b: &bool) -> bool {
    !b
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
        model: String,
        reasoning_effort: Option<String>,
    ) -> &mut SessionModelStats {
        &mut self
            .targets
            .entry(target)
            .or_insert_with(|| SessionTargetStats {
                model,
                reasoning_effort,
                stats: SessionModelStats::default(),
            })
            .stats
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
            let effort = record.identity.reasoning_effort.clone();
            self.target_stats_mut(record.target.as_ref().into(), model.to_owned(), effort)
                .add_record(&record, count_cost);
        }
        self.update_agents(&record.identity.agent, |s| {
            s.add_record(&record, count_cost)
        });
        if count_cost {
            self.cost.add(record.cost);
            let bucket = if record.tier == "classifier" {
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
                attempt.provider_model.to_string(),
                record.identity.reasoning_effort,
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
    use switchyard_observability::UsageStats;

    fn temp_log() -> (tempfile::TempDir, PathBuf, RoutingLog) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing.jsonl");
        let log = RoutingLog::new(&path).unwrap();
        (dir, path, log)
    }

    fn session_ctx(session: &str) -> RoutingLogContext {
        RoutingLogContext::from_metadata(&Metadata {
            session_id: Some(session.into()),
            ..Metadata::default()
        })
    }

    fn attempt(id: &str, model: &str, cost: Option<f64>) -> AttemptUsage {
        AttemptUsage {
            request_id: "observed".into(),
            logical_call_id: "logical-call".into(),
            attempt_id: id.into(),
            retry: false,
            purpose: CallPurpose::Answer,
            target: Some(model.into()),
            provider_model: model.into(),
            outcome: AttemptOutcome::Success,
            status_code: Some(200),
            usage_final: true,
            duration_ms: 4.0,
            usage: Some(Usage {
                input_tokens: Some(10),
                output_tokens: Some(5),
                provider_cost: cost,
                ..Usage::default()
            }),
        }
    }

    #[test]
    fn unusable_origin_is_not_inferred_from_user_agent() {
        for origin in [
            None,
            Some(http::HeaderValue::from_static("")),
            Some(http::HeaderValue::from_bytes(b"\xff").unwrap()),
        ] {
            let mut headers = http::HeaderMap::new();
            headers.insert(
                "user-agent",
                http::HeaderValue::from_static("codex-cli/1.0"),
            );
            if let Some(origin) = origin {
                headers.insert(ORIGIN_HEADER, origin);
            }
            assert!(
                RoutingLogContext::from_metadata(&Metadata {
                    http_headers: Some(headers),
                    ..Default::default()
                })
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
    }

    #[test]
    fn delegated_call_records_agent_lineage() -> Result<(), Box<dyn std::error::Error>> {
        let (_dir, path, mut log) = temp_log();
        let metadata = Metadata {
            session_id: Some("s1".into()),
            turn_id: Some("t1".into()),
            agent_id: Some("child-7".into()),
            parent_agent_id: Some("thread-1".into()),
            is_subagent: true,
            is_delegated_work: true,
            agent_kind: Some("review".into()),
            agent_role: Some("reviewer".into()),
            ..Metadata::default()
        };
        let usage = Usage {
            input_tokens: Some(40),
            output_tokens: Some(15),
            reasoning_tokens: Some(6),
            ..Usage::default()
        };
        let ctx = RoutingLogContext::from_metadata(&metadata).with_route("r", "passthrough");
        log.append_attempt(ctx.identity().clone(), attempt("a1", "m", Some(0.01)), None)?;
        log.append(
            ctx,
            "worker",
            "m",
            None,
            &usage,
            Some(Duration::from_millis(250)),
        )?;

        let rows: Vec<serde_json::Value> = fs::read_to_string(&path)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        for row in &rows {
            assert_eq!(
                (
                    &row["agent_id"],
                    &row["parent_agent_id"],
                    &row["delegated"],
                    &row["agent_kind"],
                    &row["agent_role"]
                ),
                (
                    &"child-7".into(),
                    &"thread-1".into(),
                    &true.into(),
                    &"review".into(),
                    &"reviewer".into()
                )
            );
            assert!(row.get("subagent_identity_unsupported").is_none());
        }
        assert!(rows[0].get("prompt_bytes").is_none() && rows[1]["latency_ms"] == 250.0);

        let stats = snapshot(&path, "s1")?.ok_or("missing session")?;
        assert_eq!(
            (
                stats.total_reasoning_tokens,
                stats.total_llm_latency_ms,
                stats.agents["child-7"].stats.calls,
                stats.agent_roles["reviewer"].calls
            ),
            (6, 250.0, 1, 1)
        );
        Ok(())
    }

    #[test]
    fn snapshot_counts_only_requested_session_and_skips_bad_lines() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing.jsonl");
        fs::write(&path, concat!(
            r#"{"session_id":"a","model":"m1","agent_id":"role:w","prompt_tokens":10,"completion_tokens":2}"#, "\n",
            r#"{"session_id":"b","model":"m1","prompt_tokens":99,"completion_tokens":99}"#, "\n",
            "not json\n",
            r#"{"record_type":"future_event","session_id":"a","model":"m1","prompt_tokens":99}"#, "\n",
            r#"{"record_type":null,"session_id":"a","model":"m1","prompt_tokens":99}"#, "\n",
            r#"{"session_id":"a","agent_role":"w","prompt_tokens":5}"#, "\n",
        )).unwrap();
        let stats = snapshot(&path, "a").unwrap().unwrap();
        assert_eq!((stats.total_calls, stats.total_prompt_tokens), (2, 15));
        assert_eq!(
            (
                stats.models["unknown"].prompt_tokens,
                stats.agents["role:w"].stats.prompt_tokens,
                stats.agent_roles["w"].prompt_tokens
            ),
            (5, 10, 5)
        );
        assert!(stats.targets.is_empty() && snapshot(&path, "missing").unwrap().is_none());
    }

    #[test]
    fn attempts_deduplicate_across_restart_and_replace_matching_logical_calls() {
        let (_dir, path, mut log) = temp_log();
        let ctx = session_ctx("s");
        let obs = ctx.clone().with_request_id("observed".into());
        let usage = |usd| Usage {
            input_tokens: Some(10),
            output_tokens: Some(5),
            provider_cost: Some(usd),
            ..Usage::default()
        };
        log.append(
            obs.clone().with_logical_call_id(Some("ans".into())),
            "answer",
            "answer",
            None,
            &usage(9.0),
            None,
        )
        .unwrap();
        log.append(ctx.clone(), "old", "old", None, &usage(0.4), None)
            .unwrap();

        let mut failed = attempt("failed", "router", Some(0.1));
        (failed.purpose, failed.outcome) = (CallPurpose::Routing, AttemptOutcome::Error);
        let mut retry = attempt("retry", "router", Some(0.2));
        (retry.purpose, retry.target) = (CallPurpose::Routing, None);
        let mut answer = attempt("answer", "answer", Some(0.3));
        answer.logical_call_id = "ans".into();
        for rec in [failed, retry, answer.clone()] {
            let cost = UsageStats::default().record(&rec, None);
            log.append_attempt(ctx.identity().clone(), rec, cost)
                .unwrap();
        }
        log.append(
            obs.with_logical_call_id(Some("logical-call".into())),
            "router",
            "router",
            Some("classifier"),
            &usage(8.0),
            None,
        )
        .unwrap();
        log.append(
            ctx.clone().with_request_id("custom".into()),
            "custom",
            "custom",
            None,
            &usage(0.5),
            None,
        )
        .unwrap();
        drop(log);

        // Reopen and append a duplicate attempt to verify restart deduplication.
        let mut reopened = RoutingLog::new(&path).unwrap();
        let cost = UsageStats::default().record(&answer, None);
        reopened
            .append_attempt(ctx.identity().clone(), answer, cost)
            .unwrap();

        let stats = snapshot(&path, "s").unwrap().unwrap();
        assert!((stats.cost.known_usd - 1.5).abs() < 1e-12);
        assert_eq!(
            (stats.cost.provider_reported_calls, stats.cost.unknown_calls),
            (5, 0)
        );
        assert!(
            (stats.answer_cost.known_usd - 1.2).abs() < 1e-12
                && (stats.routing_cost.known_usd - 0.3).abs() < 1e-12
        );
        assert_eq!((stats.total_calls, stats.attempts.total_attempts), (4, 3));
        assert_eq!(
            (
                stats.attempts.outcomes[&AttemptOutcome::Error].attempts,
                stats.attempts.outcomes[&AttemptOutcome::Success].attempts
            ),
            (1, 2)
        );
        assert!(
            (stats.models["router"].cost.known_usd - 0.3).abs() < 1e-12
                && (stats.targets["custom"].stats.cost.known_usd - 0.5).abs() < 1e-12
        );
    }

    #[test]
    fn partial_usage_preserves_unknown_cost_and_explicit_zero() {
        let (_dir, path, mut log) = temp_log();
        let ctx = session_ctx("s");
        let pricing =
            Pricing::parse(br#"{"p":{"input":1,"output":1,"cache_read":1,"cache_write":1}}"#)
                .unwrap();

        let complete = attempt("c", "p", None);
        let mut partial = attempt("pt", "p", None);
        (partial.usage_final, partial.outcome) = (false, AttemptOutcome::Cancelled);
        let mut zero = attempt("z", "p", Some(0.0));
        (zero.usage_final, zero.purpose, zero.outcome) =
            (false, CallPurpose::Decision, AttemptOutcome::Error);
        let mut absent = attempt("ab", "u", None);
        (absent.usage, absent.purpose, absent.usage_final) = (None, CallPurpose::Auxiliary, false);

        let usage = UsageStats::default();
        for rec in [complete, partial, zero, absent] {
            let cost = usage.record(&rec, Some(&pricing));
            log.append_attempt(ctx.identity().clone(), rec, cost)
                .unwrap();
        }

        let stats = snapshot(&path, "s").unwrap().unwrap();
        assert_eq!((stats.total_calls, stats.attempts.total_attempts), (0, 4));
        assert_eq!(
            (
                stats.cost.unknown_calls,
                stats.cost.estimated_calls,
                stats.cost.provider_reported_calls
            ),
            (2, 1, 1)
        );
        assert_eq!(stats.cost.total_usd, None);
        assert!((stats.cost.known_usd - 0.000015).abs() < 1e-12);
        assert_eq!(
            stats.attempts.purposes[&CallPurpose::Decision]
                .cost
                .total_usd,
            Some(0.0)
        );
        assert_eq!(
            (
                stats.auxiliary_cost.unknown_calls,
                stats.answer_cost.unknown_calls
            ),
            (1, 1)
        );
    }
}
