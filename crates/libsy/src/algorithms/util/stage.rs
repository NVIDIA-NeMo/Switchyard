// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stage-router scoring and tier selection — the shared routing core.
//!
//! Given [`ToolSignals`] extracted from a normalized request, this module decides
//! whether a coding-agent turn should go to the **capable** or **efficient** tier.
//! [`StageClassifier`] applies that decision inside [`crate::StageRouter`].
//!
//! Two axes:
//!
//! * **error** — did the recent tool results error? (`severity`)
//! * **production** — is the agent producing code? (`spinning` / `exploring`
//!   push toward capable; `production_intensity` pushes toward efficient)
//!
//! Signals are scored with fixed weights, summed, and `tanh`-squashed into
//! `(-1, +1)`; `confidence` is the magnitude. The `confidence_threshold` dials
//! how much corroboration a decisive escalation needs (see [`score_signal`]).

use async_trait::async_trait;
use opentelemetry::KeyValue;
use serde::Deserialize;

use super::affinity::has_new_user_turn;
use super::cache_aware::CacheAware;
use super::prompts::append_note;
use super::target_pool::TargetPool;
use super::tool_signals::{ToolSignalProcessor, ToolSignals};
use crate::core::algorithm::Driver;
use crate::core::classifier::{Classification, Classifier, Score};
use crate::core::processor::{Event, Processor};
use crate::core::state::{State, StateValue};
use crate::observability::meter;
use crate::{LibsyError, Result};
use switchyard_protocol::{Category, ContentBlock, Request, Role};

/// Turn depth below which stall signals stay quiet — early no-write turns are
/// normal exploration, not a stall.
const STALL_MIN_TURN_DEPTH: u32 = 8;
/// Gain applied before the tanh squash — spreads the small raw weighted sum
/// across the usable confidence range. Without it confidence would cap near
/// ±0.20 and mid/high thresholds would be unreachable.
const SCORE_GAIN: f64 = 5.0;
/// Strongest error severity the scorer sees: critical (`1.0`) is caught by the
/// override, so hard (`0.7`) normalises `severity` to one signal unit.
const HARD_SEVERITY: f64 = 0.7;
/// Weight one maxed signal contributes. Small enough that no single axis pegs
/// the decision; corroboration across the two axes is what raises confidence.
const SIGNAL_UNIT: f64 = 0.10;
/// Signal units for full production. Above one so that production in a clean
/// window can reach the efficient side of the band.
const PRODUCTION_WEIGHT: f64 = 1.5;
/// Signal units for any production in a clean window. Above the `1.1` units a
/// `0.5` threshold needs, so a single write among many reads still resolves.
const CLEAN_PRODUCTION_WEIGHT: f64 = 1.2;
/// Critical severity forces the capable tier regardless of the scorer.
const SEVERITY_CRITICAL: f32 = 1.0;
/// Session-state key for the remaining hold turns on the active tier.
const HOLD_TURNS_KEY: &str = "hold_turns";
const PREVIOUS_TIER_KEY: &str = "stage_previous_tier";
const INTERMEDIATE_TIER_LABEL: &str = "intermediate";

/// Counts final stage-router choices by decision source and semantic target.
const ROUTING_DECISIONS_METRIC: &str = "switchyard.stage_router.routing_decisions";

/// Distribution of the picker's capable-tier probability.
const PROBABILITY_METRIC: &str = "switchyard.stage_router.probability";
/// Distribution of the confidence used to resolve or defer a turn.
const CONFIDENCE_METRIC: &str = "switchyard.stage_router.confidence";
/// Distribution of detected tool-failure severity.
const SEVERITY_METRIC: &str = "switchyard.stage_router.severity";
/// Distribution of repeated unproductive tool activity.
const SPINNING_METRIC: &str = "switchyard.stage_router.spinning";
/// Distribution of exploratory tool activity.
const EXPLORING_METRIC: &str = "switchyard.stage_router.exploring";
/// Distribution of production-oriented tool activity.
const PRODUCTION_INTENSITY_METRIC: &str = "switchyard.stage_router.production_intensity";

// Histogram boundaries live with the instruments so every host exports the
// same stage-router distributions without duplicating algorithm knowledge.
const PROBABILITY_BUCKETS: &[f64] = &[0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0];
const UNIT_BUCKETS: &[f64] = &[0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0];

/// The two tiers a turn can route to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tier {
    /// Efficient / cheap tier.
    Efficient,
    /// Capable / powerful tier.
    Capable,
}

impl Tier {
    /// Stable label for stats, independent of what the tiers' targets are called.
    /// These are the strings the capability route reports too, so a deployment running
    /// both sees one tier vocabulary. Also the encoding a default-tier override is
    /// stored under, so changing these strings invalidates one.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Capable => "strong",
            Self::Efficient => "weak",
        }
    }

    fn from_label(label: &str) -> Option<Self> {
        match label {
            "strong" => Some(Self::Capable),
            "weak" => Some(Self::Efficient),
            _ => None,
        }
    }
}

/// Why the host discarded a complete answer before executing any tools.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RejectedOutput {
    /// The provider explicitly reported an output token limit.
    OutputLimit,
    /// The answer had no text or tool calls, or contained a malformed call.
    Unusable,
}

/// Selects a retry for a host that runs two-tier Stage or Composite routing.
///
/// Count consecutive rejected samples for one logical request, starting at one.
/// Never count transport failures, interrupted streams, or tool execution errors.
/// When this switches tiers, keep the capable tier for the rest of the user turn.
/// `None` means stop. The host must still enforce its own budget and deadline.
pub fn retry_tier(tier: Tier, reason: RejectedOutput, rejected: usize) -> Option<Tier> {
    // A different model may fit the same limit. After a capable retry fails,
    // another sample with the same limit has no new recovery strategy.
    match (tier, reason, rejected) {
        (_, _, 3..) => None,
        (Tier::Efficient, RejectedOutput::OutputLimit, _) | (Tier::Efficient, _, 2) => {
            Some(Tier::Capable)
        }
        (Tier::Capable, RejectedOutput::OutputLimit, 2) => None,
        _ => Some(tier),
    }
}

/// Which tier to default to when the scorer is not confident.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PickerMode {
    /// Default to capable unless the scorer confidently picks efficient.
    CapableFirst,
    /// Default to efficient unless the scorer confidently picks capable.
    EfficientFirst,
}

impl PickerMode {
    /// Tier a turn routes to when the scorer is not confident enough to pick.
    pub fn default_tier(self) -> Tier {
        match self {
            Self::CapableFirst => Tier::Capable,
            Self::EfficientFirst => Tier::Efficient,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::CapableFirst => "capable_first",
            Self::EfficientFirst => "efficient_first",
        }
    }
}

/// `State.extra` key under which a default-tier override is recorded.
const FALL_OPEN_KEY: &str = "fall_open";

/// Overrides the default tier undecided turns fall open to, until
/// [`clear_fall_open`] restores the picker's. Held in session state, so it
/// survives later requests only when they carry a session id.
pub fn set_fall_open(state: &mut State, tier: Tier) {
    state.extra.insert(
        FALL_OPEN_KEY.to_string(),
        StateValue::String(tier.label().to_string()),
    );
}

/// Restores the picker's default tier.
pub fn clear_fall_open(state: &mut State) {
    state.extra.remove(FALL_OPEN_KEY);
}

/// The default-tier override for this session, if any.
pub(crate) fn fall_open_tier(state: &State) -> Option<Tier> {
    match state.extra.get(FALL_OPEN_KEY) {
        Some(StateValue::String(label)) => Tier::from_label(label),
        _ => None,
    }
}

/// What produced a decision — for stats and explainability.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecisionSource {
    /// Hard override (critical severity or context compaction).
    Override,
    /// A recent escalation is being held on the capable tier.
    CapableHold,
    /// A recent switch is being held on the efficient tier.
    EfficientHold,
    /// A recent switch is being held on an intermediate target in a pool.
    PoolHold,
    /// The route is waiting for the configured tool result.
    AwaitingHandoff,
    /// The configured tool returned the handoff signal.
    Handoff,
    /// Scorer crossed `confidence_threshold`.
    Dimensions,
    /// Scorer was not confident, so the signals did not decide this turn.
    Ambiguous,
    /// An LLM classifier behind the signals decided the turn.
    LlmClassifier,
    /// Nothing resolved the turn, so it landed on the picker's default tier.
    FallOpen,
}

impl DecisionSource {
    /// Stable lowercase label used in stats.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Override => "override",
            Self::CapableHold => "capable_hold",
            Self::EfficientHold => "efficient_hold",
            Self::PoolHold => "pool_hold",
            Self::AwaitingHandoff => "awaiting_handoff",
            Self::Handoff => "handoff",
            Self::Dimensions => "dimensions",
            Self::Ambiguous => "ambiguous",
            Self::LlmClassifier => "llm-classifier",
            Self::FallOpen => "fall_open",
        }
    }
}

/// A signed score in `(-1, +1)` and its magnitude. `confidence == score.abs()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreResult {
    /// Signed score: positive → capable, negative → efficient.
    pub score: f64,
    /// Decision certainty, `score.abs()`.
    pub confidence: f64,
}

impl ScoreResult {
    /// `score` remapped from `(-1, +1)` onto a `(0, 1)` capable-tier probability.
    pub(crate) fn probability(self) -> f64 {
        (self.score + 1.0) / 2.0
    }
}

/// The two-axis feature view of a single [`ToolSignals`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CodingAgentDimensions {
    /// Windowed max error severity in `[0, 1]`.
    pub severity: f64,
    /// `1.0` when a deep turn has no recognized observation, mutation, plan, or new activity.
    pub spinning: f64,
    /// `1.0` when a deep turn observes/plans but does not mutate or show new activity.
    pub exploring: f64,
    /// Fraction of recent tool ops that produced code (writes + edits).
    pub production_intensity: f64,
}

/// Outcome of [`pick_tier`]: either a resolved decision, or a signal that the
/// caller should consult its (impl-specific, async) classifier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PickOutcome {
    /// The tier was decided without the classifier.
    Resolved {
        /// The chosen tier.
        tier: Tier,
        /// What produced it.
        source: DecisionSource,
        /// Capable-tier probability in `(0, 1)`; `0.5` (neutral) for the
        /// hard-rule paths, which bypass the scorer.
        probability: f64,
        /// Scorer confidence (`None` where the scorer did not run).
        confidence: Option<f64>,
    },
    /// The scorer was below threshold. The caller runs its classifier; if it
    /// has none (or it fails), fall open to `default_tier`.
    ConsultClassifier {
        /// Capable-tier probability, for logging.
        probability: f64,
        /// Scorer confidence, for logging.
        confidence: f64,
        /// Tier to fall open to when no classifier resolves it.
        default_tier: Tier,
    },
}

/// Project a [`ToolSignals`] onto the two-axis dimension space.
pub fn dimensions_from_signal(signal: &ToolSignals) -> CodingAgentDimensions {
    let recent_ops = signal.recent_write_count
        + signal.recent_edit_count
        + signal.recent_read_count
        + signal.recent_todowrite_count;
    let deep_enough = signal.turn_depth >= STALL_MIN_TURN_DEPTH;
    let no_production = signal.recent_write_count == 0 && signal.recent_edit_count == 0;
    let investigating = signal.recent_read_count >= 1 || signal.recent_todowrite_count >= 1;
    let new_activity = signal.recent_new_count >= 1;
    // spinning vs exploring partition the "not producing" case by investigative
    // activity, so at most one fires — no double-counting on the production axis.
    let spinning = deep_enough && no_production && !investigating && !new_activity;
    let exploring = deep_enough && no_production && investigating && !new_activity;

    CodingAgentDimensions {
        severity: f64::from(signal.severity),
        spinning: if spinning { 1.0 } else { 0.0 },
        exploring: if exploring { 1.0 } else { 0.0 },
        production_intensity: ratio(
            signal.recent_write_count + signal.recent_edit_count,
            recent_ops,
        ),
    }
}

/// Records one stage-router decision with bounded labels.
pub(crate) fn record_routing_decision(source: DecisionSource, target_name: &str) {
    meter().u64_counter(ROUTING_DECISIONS_METRIC).build().add(
        1,
        &[
            KeyValue::new("decision_source", source.as_str()),
            KeyValue::new("target_name", target_name.to_string()),
        ],
    );
}

/// Records the scorer's bounded inputs and output as six explicit histograms.
fn record_score_metrics(signal: &ToolSignals, probability: f64, confidence: f64) {
    let dimensions = dimensions_from_signal(signal);
    let meter = meter();
    for (name, value, boundaries) in [
        (PROBABILITY_METRIC, probability, PROBABILITY_BUCKETS),
        (CONFIDENCE_METRIC, confidence, UNIT_BUCKETS),
        (SEVERITY_METRIC, dimensions.severity, UNIT_BUCKETS),
        (SPINNING_METRIC, dimensions.spinning, UNIT_BUCKETS),
        (EXPLORING_METRIC, dimensions.exploring, UNIT_BUCKETS),
        (
            PRODUCTION_INTENSITY_METRIC,
            dimensions.production_intensity,
            UNIT_BUCKETS,
        ),
    ] {
        meter
            .f64_histogram(name)
            .with_boundaries(boundaries.to_vec())
            .build()
            .record(value, &[]);
    }
}

struct ScoreLog<'a> {
    mode: PickerMode,
    threshold: f64,
    source: DecisionSource,
    tier: Option<&'a str>,
    probability: f64,
    confidence: f64,
}

/// Emits one debug log line per scored turn with inputs, dimensions, and outputs.
fn log_score(request: &Request, signal: &ToolSignals, log: ScoreLog<'_>) {
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    let metadata = request.metadata.as_ref();
    let session_id = metadata.and_then(|m| m.session_id.as_deref());
    let agent_id = metadata.and_then(|m| m.agent_id.as_deref());
    let turn_id = metadata.and_then(|m| m.turn_id.as_deref());
    let dimensions = dimensions_from_signal(signal);
    let clean_production = dimensions.production_intensity > 0.0 && dimensions.severity == 0.0;
    let scored = score_signal(signal);
    let override_reason = override_reason(signal).map(OverrideReason::as_str);

    tracing::debug!(
        session_id,
        agent_id,
        turn_id,
        mode = log.mode.as_str(),
        threshold = log.threshold,
        decision_source = log.source.as_str(),
        tier = log.tier,
        override_reason,
        score = scored.score,
        probability = log.probability,
        confidence = log.confidence,
        spinning = dimensions.spinning,
        exploring = dimensions.exploring,
        production_intensity = dimensions.production_intensity,
        clean_production,
        severity = signal.severity,
        repeated_failure = signal.repeated_failure,
        compacted = signal.compacted,
        turn_depth = signal.turn_depth,
        recent_write_count = signal.recent_write_count,
        recent_edit_count = signal.recent_edit_count,
        recent_read_count = signal.recent_read_count,
        recent_todowrite_count = signal.recent_todowrite_count,
        recent_new_count = signal.recent_new_count,
        no_error_streak = signal.no_error_streak,
        tests_passed = signal.tests_passed,
        tool_result_count = signal.tool_result_count,
        assistant_turn_count = signal.assistant_turn_count,
        pure_bash_streak = signal.pure_bash_streak,
        "stage router score write_count={} edit_count={} read_count={} todowrite_count={} new_count={}",
        signal.write_count,
        signal.edit_count,
        signal.read_count,
        signal.todowrite_count,
        signal.new_count,
    );
}

/// Score a signal: weighted sum of the dimensions, `tanh`-squashed.
///
/// The raw sum is small — one maxed signal is `±0.10`, two corroborating
/// signals `±0.20`. `tanh(gain·raw)` spreads that into a usable range, so the
/// `confidence_threshold` reads roughly: `~0.3` escalates on one signal, `~0.5`
/// needs about one-and-a-half, `~0.7` needs two to corroborate.
///
/// Production with no error in the window is its own signal toward efficient,
/// so clean production corroborates itself. Both efficient terms need
/// production, which turns off the stall signals and leaves at most one unit
/// toward capable. At a `0.5` threshold that unit stays inside the band, so
/// these terms do not remove an escalation there.
pub fn score_signal(signal: &ToolSignals) -> ScoreResult {
    let d = dimensions_from_signal(signal);
    let clean_production = if d.production_intensity > 0.0 && d.severity == 0.0 {
        CLEAN_PRODUCTION_WEIGHT
    } else {
        0.0
    };
    // Error axis (severity, spinning, exploring → +capable) minus the production
    // axis (→ −efficient). Each maxed signal is one SIGNAL_UNIT; severity is
    // normalised by its hard cap so it lands there too.
    let raw = SIGNAL_UNIT
        * (d.severity / HARD_SEVERITY + d.spinning + d.exploring
            - PRODUCTION_WEIGHT * d.production_intensity
            - clean_production);
    let score = (SCORE_GAIN * raw).tanh();
    ScoreResult {
        score,
        confidence: score.abs(),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OverrideReason {
    RepeatedFailure,
    CriticalError,
    Compaction,
}

impl OverrideReason {
    fn as_str(self) -> &'static str {
        match self {
            Self::RepeatedFailure => "repeated_failure",
            Self::CriticalError => "critical_error",
            Self::Compaction => "compaction",
        }
    }
}

/// Hard **escalate** — force the capable tier no matter what the scorer would say.
fn override_reason(signal: &ToolSignals) -> Option<OverrideReason> {
    // Compaction wipes the accumulated signals, so a task that had escalated
    // would snap back to efficient — a context big enough to overflow belongs capable.
    if signal.compacted {
        return Some(OverrideReason::Compaction);
    }
    // A critical error is unambiguous.
    if signal.severity >= SEVERITY_CRITICAL {
        return Some(OverrideReason::CriticalError);
    }
    signal
        .repeated_failure
        .then_some(OverrideReason::RepeatedFailure)
}

/// Decide a turn's tier from its signal.
///
/// The rules run in order; the first that fires wins:
///
/// 1. **Escalate** — repeated failure, critical error, or compaction.
/// 2. **Scorer** — no hard reason, so weigh the two axes; if confident, follow it.
/// 3. **Fall open** — not confident: hand to the classifier, else the default.
///
/// Deterministic and pure: the async classifier lives in the caller, so rule 3
/// returns [`PickOutcome::ConsultClassifier`] instead of calling it here. The
/// `no_signal` case (no tool activity yet) is handled one level up.
pub fn pick_tier(signal: &ToolSignals, mode: PickerMode, confidence_threshold: f64) -> PickOutcome {
    // 1. Escalate — a hard reason to go capable, ahead of everything else.
    if override_reason(signal).is_some() {
        return resolved(Tier::Capable, DecisionSource::Override, 0.5, Some(1.0));
    }

    // 2. Scorer — no hard reason, so weigh error vs production.
    //    Resolve outside the closed ambiguous band [0.5 - t/2, 0.5 + t/2].
    let scored = score_signal(signal);
    let probability = scored.probability();
    let half_threshold = confidence_threshold / 2.0;
    if probability > 0.5 + half_threshold || probability < 0.5 - half_threshold {
        let tier = if probability > 0.5 {
            Tier::Capable
        } else {
            Tier::Efficient
        };
        return resolved(
            tier,
            DecisionSource::Dimensions,
            probability,
            Some(scored.confidence),
        );
    }

    // 3. Fall open — the signals didn't corroborate enough to be sure. Hand off
    //    to the caller's classifier; with none, land on the picker's default.
    PickOutcome::ConsultClassifier {
        probability,
        confidence: scored.confidence,
        default_tier: mode.default_tier(),
    }
}

/// Build a resolved outcome (a decision made without the classifier).
fn resolved(
    tier: Tier,
    source: DecisionSource,
    probability: f64,
    confidence: Option<f64>,
) -> PickOutcome {
    PickOutcome::Resolved {
        tier,
        source,
        probability,
        confidence,
    }
}

fn ratio(numerator: u32, denominator: u32) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        f64::from(numerator) / f64::from(denominator)
    }
}

/// A tool result that hands execution from the capable model to the efficient model.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandoffCondition {
    /// Full name of the tool as it appears in the request.
    pub tool: String,
    /// Exact text returned by the tool on success.
    pub output: String,
}

impl HandoffCondition {
    fn matches_shell(&self, text: &str) -> bool {
        // Match the complete Codex header so a running command cannot signal success.
        static SUCCESS: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(concat!(
                r"\A(?:Chunk ID: [^\n]+\n)?",
                r"Wall time: [0-9]+(?:\.[0-9]+)? seconds\n",
                r"Process exited with code 0\n",
                r"(?:Original token count: [0-9]+\n)?Output:\n",
            ))
            .expect("constant Codex header pattern")
        });
        let Some(header) = SUCCESS.find(text) else {
            return false;
        };
        let output = &text[header.end()..];
        output.strip_suffix('\n').unwrap_or(output) == self.output
    }

    fn matches(&self, request: &Request) -> bool {
        // Codex may request a checkpoint immediately after a successful tool reply.
        let mut messages = request.llm_request.messages.as_slice();
        if request.llm_request.is_compaction
            && let [prior @ .., checkpoint] = messages
            && checkpoint.role == Role::User
            && let [ContentBlock::Text { text }] = checkpoint.content.as_slice()
            && text.starts_with("You are performing a CONTEXT CHECKPOINT")
        {
            messages = prior;
        }
        let [.., invocation, reply] = messages else {
            return false;
        };
        if invocation.role != Role::Assistant || !matches!(reply.role, Role::Tool | Role::User) {
            return false;
        }
        let [ContentBlock::ToolResult(result)] = reply.content.as_slice() else {
            return false;
        };
        let mut calls = invocation.content.iter().filter_map(|block| match block {
            ContentBlock::ToolCall(call) => Some(call),
            _ => None,
        });
        let (Some(call), None) = (calls.next(), calls.next()) else {
            return false;
        };
        if call.name != self.tool
            || call.id.trim().is_empty()
            || call.id != result.tool_call_id
            || result.is_error == Some(true)
        {
            return false;
        }
        if self.tool == "exec_command" {
            return matches!(result.content.as_slice(), [ContentBlock::Text { text }] if self.matches_shell(text));
        }
        match result.content.as_slice() {
            [ContentBlock::Text { text }] => text == &self.output,
            // Codex may put a timing header in a separate text block.
            [
                ContentBlock::Text { text: header },
                ContentBlock::Text { text },
            ] => {
                text == &self.output
                    && header
                        .strip_prefix("Wall time: ")
                        .and_then(|s| s.strip_suffix(" seconds\nOutput:"))
                        .and_then(|s| s.parse::<f64>().ok())
                        .is_some_and(|s| s.is_finite() && s >= 0.0)
            }
            _ => false,
        }
    }
}

/// The notes a stage router hands the model it routed to, and the gate deciding
/// which one a turn earns.
///
/// Stateless: a note describes the turn's own signals, so every turn they drive
/// carries one. It rides in the forwarded request only, never in the caller's
/// conversation, so notes cannot accumulate across turns.
#[derive(Clone, Debug, Deserialize)]
pub struct HandoffNoteConfig {
    /// Note handed to the capable tier on a signal-driven escalation.
    escalation_note: String,
    /// Optional note handed back to the efficient tier.
    #[serde(default)]
    deescalation_note: Option<String>,
    /// Restricts the escalation note to signal-driven escalations.
    #[serde(default = "escalation_gate_default")]
    only_on_wrong_signal_escalation: bool,
}

/// Gating the escalation note is the safe default: an ungated note can tell the
/// capable model the efficient one was stalling when it wasn't.
fn escalation_gate_default() -> bool {
    true
}

impl HandoffNoteConfig {
    /// Configure the notes: the `escalation_note` handed to the capable tier, an
    /// optional `deescalation_note` handed back to the efficient tier, and
    /// whether the escalation note fires only on a signal-driven escalation
    /// (`override` / `dimensions`) rather than an ambiguous default.
    pub fn new(
        escalation_note: impl Into<String>,
        deescalation_note: Option<String>,
        only_on_wrong_signal_escalation: bool,
    ) -> Self {
        Self {
            escalation_note: escalation_note.into(),
            deescalation_note,
            only_on_wrong_signal_escalation,
        }
    }

    /// The note for a turn routed to `tier` with picker `source`, or `None` when
    /// no note applies.
    fn note_for(&self, tier: Tier, source: DecisionSource) -> Option<&str> {
        match tier {
            // Escalation to the capable tier. When gated, only a signal-driven
            // escalation qualifies — never an ambiguous default, which would tell
            // the capable model the efficient one was stalling when it wasn't.
            Tier::Capable => {
                let signal_driven = matches!(
                    source,
                    DecisionSource::Override | DecisionSource::Dimensions
                );
                (!self.only_on_wrong_signal_escalation || signal_driven)
                    .then_some(self.escalation_note.as_str())
            }
            // Hand-back to the efficient tier, when a de-escalation note is configured.
            Tier::Efficient => self.deescalation_note.as_deref(),
        }
    }
}

/// Signal-only stage-router classifier: scores each turn onto the capable/efficient
/// tiers from tool-result signals, via the configured picker mode and the
/// confidence the scorer must reach before it acts on the signal alone.
///
/// With [`with_handoff_notes`](Self::with_handoff_notes) it adds a note to the
/// request explaining why the signals picked the model.
pub struct StageClassifier {
    mode: PickerMode,
    confidence_threshold: f64,
    capable_first_threshold: f64,
    compaction_override: bool,
    hold_turns: i64,
    capable_sticky: bool,
    efficient_sticky: bool,
    pub(crate) reset_on_user_turn: bool,
    pub(crate) cache_aware: Option<CacheAware>,
    pub(crate) tier_targets: Option<[switchyard_protocol::ModelId; 2]>,
    pool: Option<TargetPool>,
    signals: ToolSignalProcessor,
    pub(crate) handoff_on: Option<HandoffCondition>,
    handoff_notes: Option<HandoffNoteConfig>,
}

impl StageClassifier {
    /// Scores onto the runtime capable and efficient models, with the given
    /// default tier (`mode`) and `confidence_threshold`.
    pub fn new(mode: PickerMode, confidence_threshold: f64) -> Self {
        Self {
            mode,
            confidence_threshold,
            capable_first_threshold: 0.0,
            compaction_override: true,
            hold_turns: 2,
            capable_sticky: false,
            efficient_sticky: false,
            reset_on_user_turn: false,
            cache_aware: None,
            tier_targets: None,
            pool: None,
            signals: ToolSignalProcessor::default(),
            handoff_on: None,
            handoff_notes: None,
        }
    }

    /// Resolves clear non-override scores across an ordered target pool.
    pub fn with_pool(mut self, pool: TargetPool) -> Self {
        self.pool = Some(pool);
        self
    }

    /// Threshold used when an outer classifier selects capable-first.
    pub fn with_capable_first_threshold(mut self, threshold: f64) -> Self {
        self.capable_first_threshold = threshold;
        self
    }

    /// Whether context compaction forces the capable tier. Enabled by default.
    pub fn with_compaction_override(mut self, enabled: bool) -> Self {
        self.compaction_override = enabled;
        self
    }

    /// Keep the selected tier for this many requests after switching to it.
    /// Zero disables it. Validated by the enclosing stage router.
    pub fn with_hold_turns(mut self, turns: i64) -> Self {
        self.hold_turns = turns;
        self
    }

    /// Pin the capable tier after switching to it until the session resets.
    pub fn with_capable_sticky(mut self, sticky: bool) -> Self {
        self.capable_sticky = sticky;
        self
    }

    /// Pin the efficient tier after switching to it until the session resets.
    pub fn with_efficient_sticky(mut self, sticky: bool) -> Self {
        self.efficient_sticky = sticky;
        self
    }

    /// Extract signals only on requests that need a new classification.
    pub(crate) fn with_signals(mut self, signals: ToolSignalProcessor) -> Self {
        self.signals = signals;
        self
    }

    /// Hand the routed model a note on a signal-driven escalation, and on a
    /// hand-back to the efficient tier when a de-escalation note is configured.
    pub fn with_handoff_notes(mut self, config: HandoffNoteConfig) -> Self {
        self.handoff_notes = Some(config);
        self
    }

    /// The signals could not decide, so this turn belongs to whatever the cascade
    /// has behind this classifier.
    fn abstain() -> Classification {
        Classification::Ambiguous(Vec::new())
    }

    /// Returns the configured note for the model of `tier` when `source` sent the
    /// turn there.
    fn handoff_note(&self, tier: Tier, source: DecisionSource) -> Option<&str> {
        self.handoff_notes.as_ref()?.note_for(tier, source)
    }

    fn record_handoff_note(
        &self,
        state: &mut State,
        request: &mut Request,
        target: &switchyard_protocol::ModelId,
        tier: Tier,
        source: DecisionSource,
    ) {
        let Some(note) = self.handoff_note(tier, source) else {
            return;
        };
        if self.cache_aware.is_some() {
            // Price the original prompt before adding the final target's note.
            state.pick_note = Some((target.clone(), note.to_owned()));
        } else {
            append_note(&mut request.llm_request, note);
        }
    }

    fn agent_key(request: &Request, key: &str) -> String {
        request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.agent_id.as_deref())
            .map_or_else(|| key.to_string(), |agent_id| format!("{key}:{agent_id}"))
    }

    fn is_hold_active(state: &State, key: &str) -> bool {
        match state.extra.get(key) {
            Some(StateValue::Bool(true)) => true,
            Some(StateValue::Count(remaining)) => *remaining > 0,
            _ => false,
        }
    }

    fn consume_hold(state: &mut State, key: &str) -> bool {
        // Reuse the existing state values: a true flag is an unbounded hold.
        if matches!(state.extra.get(key), Some(StateValue::Bool(true))) {
            return true;
        }
        let Some(StateValue::Count(remaining)) = state.extra.get_mut(key) else {
            return false;
        };
        if *remaining == 0 {
            state.extra.remove(key);
            return false;
        }
        *remaining -= 1;
        if *remaining == 0 {
            state.extra.remove(key);
        }
        true
    }

    fn set_hold(state: &mut State, key: &str, sticky: bool, turns: i64) {
        if sticky {
            state.extra.insert(key.to_string(), StateValue::Bool(true));
        } else if let Ok(count) = u32::try_from(turns)
            && count > 0
        {
            state
                .extra
                .insert(key.to_string(), StateValue::Count(count));
        } else {
            state.extra.remove(key);
        }
    }

    fn held_pool_target<'a>(state: &'a State, previous_key: &str) -> Option<&'a str> {
        match state.extra.get(previous_key) {
            Some(StateValue::String(label)) => label.strip_prefix("pool:"),
            _ => None,
        }
    }
}

/// Observe the final cascade choice, including judge and fall-open decisions.
#[async_trait]
impl Processor for StageClassifier {
    fn tracks_calls(&self) -> bool {
        self.cache_aware.is_some()
    }

    fn revise_pick(&self, state: &State, request: &Request, driver: &Driver, pick: &mut Score) {
        if let (Some(cache), Some(session)) = (&self.cache_aware, &state.session) {
            cache.revise_pick(session, request, driver, self.pool.as_ref(), pick);
        }
    }

    async fn process(&self, state: &mut State, event: Event<'_>) -> Result<()> {
        if let Event::Request { request, driver } = event {
            if let Some(pair) = &self.tier_targets {
                driver.select_tier_targets(pair)?;
            }
            if let Some(pool) = &self.pool {
                pool.validate_targets(driver.models_for(&Category::Any))?;
                let efficient = driver.first_model_for(&Category::Efficient)?;
                let capable = driver.first_model_for(&Category::Capable)?;
                if pool.targets().first() != Some(efficient)
                    || pool.targets().last() != Some(capable)
                {
                    return Err(LibsyError::AlgorithmError {
                        message: format!(
                            "pool endpoints must match runtime efficient ({efficient}) and capable ({capable}) targets"
                        ),
                    });
                }
            }
            if self.reset_on_user_turn && has_new_user_turn(&request.llm_request.messages) {
                for key in [HOLD_TURNS_KEY, PREVIOUS_TIER_KEY] {
                    state.extra.remove(&Self::agent_key(request, key));
                }
                state.tool_signals = None;
                return Ok(());
            }
            // Explicit handoffs use the latest tool result directly.
            if self.handoff_on.is_some() {
                return Ok(());
            }
            // Only endpoint holds skip signal extraction; pool holds still
            // extract signals so hard overrides can escalate immediately.
            let hold_key = Self::agent_key(request, HOLD_TURNS_KEY);
            let previous_key = Self::agent_key(request, PREVIOUS_TIER_KEY);
            if Self::is_hold_active(state, &hold_key)
                && Self::held_pool_target(state, &previous_key).is_none()
            {
                state.tool_signals = None;
                return Ok(());
            }
            if self.reset_on_user_turn {
                state.tool_signals = Some(self.signals.for_user_turn(request));
                return Ok(());
            }
            return self
                .signals
                .process(state, Event::Request { request, driver })
                .await;
        }
        if let Event::Decision {
            request,
            category,
            selected_model_id,
            ..
        } = event
        {
            let (label, sticky) = match category {
                Some(Category::Capable) => (Tier::Capable.label().to_string(), self.capable_sticky),
                Some(Category::Efficient) => {
                    (Tier::Efficient.label().to_string(), self.efficient_sticky)
                }
                _ if self.pool.is_some() => (format!("pool:{selected_model_id}"), false),
                _ => return Ok(()),
            };
            let hold_key = Self::agent_key(request, HOLD_TURNS_KEY);
            let previous_key = Self::agent_key(request, PREVIOUS_TIER_KEY);
            let previous = state
                .extra
                .insert(previous_key, StateValue::String(label.clone()));
            // A session can start with a tool result in the supplied history.
            let initial_handoff = self.handoff_on.is_some()
                && previous.is_none()
                && category == Some(Category::Efficient);
            if initial_handoff
                || matches!(previous, Some(StateValue::String(ref prev)) if prev != &label)
            {
                Self::set_hold(state, &hold_key, sticky, self.hold_turns);
            } else if state.tool_signals.is_some() && category != Some(Category::Capable) {
                // A cost veto can cancel a capable hold armed during scoring even
                // when the final tier matches the previous turn.
                state.extra.remove(&hold_key);
            }
        }
        Ok(())
    }
}

#[async_trait]
impl Classifier for StageClassifier {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<switchyard_protocol::Response>)> {
        let hold_key = Self::agent_key(request, HOLD_TURNS_KEY);
        let locked = if Self::is_hold_active(state, &hold_key) {
            let previous_key = Self::agent_key(request, PREVIOUS_TIER_KEY);
            if let Some(name) = Self::held_pool_target(state, &previous_key).map(str::to_owned) {
                let has_override = state.tool_signals.as_ref().is_some_and(|signal| {
                    let mut signal = signal.clone();
                    signal.compacted &= self.compaction_override;
                    override_reason(&signal).is_some()
                });
                if has_override {
                    state.extra.remove(&hold_key);
                    None
                } else if Self::consume_hold(state, &hold_key) {
                    let target = switchyard_protocol::ModelId::from(name.as_str());
                    self.pool
                        .as_ref()
                        .filter(|pool| pool.contains(&target))
                        .map(|pool| {
                            let category = pool.category_for(&target);
                            (target, category, DecisionSource::PoolHold)
                        })
                } else {
                    None
                }
            } else if Self::consume_hold(state, &hold_key) {
                let (category, source) = match state.extra.get(&previous_key) {
                    Some(StateValue::String(label)) if label == Tier::Efficient.label() => {
                        (Category::Efficient, DecisionSource::EfficientHold)
                    }
                    _ => (Category::Capable, DecisionSource::CapableHold),
                };
                let target = driver.first_model_for(&category)?.clone();
                Some((target, Some(category), source))
            } else {
                None
            }
        } else if let Some(condition) = &self.handoff_on {
            let (category, tier, source) = if condition.matches(request) {
                (
                    Category::Efficient,
                    Tier::Efficient,
                    DecisionSource::Handoff,
                )
            } else {
                (
                    Category::Capable,
                    Tier::Capable,
                    DecisionSource::AwaitingHandoff,
                )
            };
            let target = driver.first_model_for(&category)?;
            self.record_handoff_note(state, request, target, tier, source);
            Some((target.clone(), Some(category), source))
        } else {
            None
        };
        if let Some((target, category, source)) = locked {
            // Clear any pool signals so the decision keeps the remaining hold.
            state.tool_signals = None;
            record_routing_decision(source, driver.provider_model(&target));
            driver.set_evidence(serde_json::json!({"source": source.as_str()}));
            return Ok((
                Classification::Scores(vec![Score {
                    target,
                    confidence: 1.0,
                    category,
                    target_locked: true,
                }]),
                None,
            ));
        }
        let Some(mut signal) = state.tool_signals.clone() else {
            // No tool activity yet — nothing to score, so the signals have no
            // opinion, same as a below-threshold turn.
            return Ok((Self::abstain(), None));
        };
        signal.compacted &= self.compaction_override;
        let (mode, threshold) = match fall_open_tier(state) {
            Some(Tier::Capable) => (PickerMode::CapableFirst, self.capable_first_threshold),
            Some(Tier::Efficient) => (PickerMode::EfficientFirst, self.confidence_threshold),
            None => (self.mode, self.confidence_threshold),
        };
        if let Some(pool) = &self.pool
            && override_reason(&signal).is_none()
        {
            let value = score_signal(&signal).probability();
            let confidence = pool.confidence(value)?;
            let clear = pool.is_clear(value, threshold)?;
            tracing::debug!(
                score = value,
                confidence,
                threshold,
                ambiguous = !clear,
                "Stage pool score classified"
            );
            record_score_metrics(&signal, value, confidence);
            if !clear {
                log_score(
                    request,
                    &signal,
                    ScoreLog {
                        mode,
                        threshold,
                        source: DecisionSource::Ambiguous,
                        tier: None,
                        probability: value,
                        confidence,
                    },
                );
                return Ok((Self::abstain(), None));
            }
            let target = pool.resolve(value)?.clone();
            let category = pool.category_for(&target);
            let tier = match category {
                Some(Category::Capable) => Some(Tier::Capable.label()),
                Some(Category::Efficient) => Some(Tier::Efficient.label()),
                _ => Some(INTERMEDIATE_TIER_LABEL),
            };
            log_score(
                request,
                &signal,
                ScoreLog {
                    mode,
                    threshold,
                    source: DecisionSource::Dimensions,
                    tier,
                    probability: value,
                    confidence,
                },
            );
            record_routing_decision(DecisionSource::Dimensions, driver.provider_model(&target));
            driver.set_evidence(serde_json::json!({
                "source": DecisionSource::Dimensions.as_str(),
                "score": value,
                "confidence": confidence,
                "threshold": threshold,
            }));
            if category == Some(Category::Capable) {
                if self.hold_turns > 0 {
                    Self::set_hold(state, &hold_key, false, self.hold_turns);
                }
                self.record_handoff_note(
                    state,
                    request,
                    &target,
                    Tier::Capable,
                    DecisionSource::Dimensions,
                );
            } else if category == Some(Category::Efficient) {
                self.record_handoff_note(
                    state,
                    request,
                    &target,
                    Tier::Efficient,
                    DecisionSource::Dimensions,
                );
            }
            return Ok((
                Classification::Scores(vec![Score {
                    target,
                    confidence,
                    category,
                    target_locked: false,
                }]),
                None,
            ));
        }
        let outcome = pick_tier(&signal, mode, threshold);
        let (source, tier, probability, confidence) = match &outcome {
            PickOutcome::Resolved {
                tier,
                source,
                probability,
                confidence,
            } => (
                *source,
                Some(tier.label()),
                *probability,
                // Distance from 0.5, doubled onto [0, 1] — probability's `score.abs()`.
                confidence.unwrap_or_else(|| 2.0 * (probability - 0.5).abs()),
            ),
            PickOutcome::ConsultClassifier {
                probability,
                confidence,
                ..
            } => (DecisionSource::Ambiguous, None, *probability, *confidence),
        };
        record_score_metrics(&signal, probability, confidence);
        log_score(
            request,
            &signal,
            ScoreLog {
                mode,
                threshold,
                source,
                tier,
                probability,
                confidence,
            },
        );
        match outcome {
            PickOutcome::Resolved {
                tier,
                source,
                probability,
                confidence,
            } => {
                let category = match tier {
                    Tier::Capable => Category::Capable,
                    Tier::Efficient => Category::Efficient,
                };
                let target = driver.first_model_for(&category)?;
                if tier == Tier::Capable
                    && self.hold_turns > 0
                    && matches!(
                        source,
                        DecisionSource::Override | DecisionSource::Dimensions
                    )
                {
                    Self::set_hold(state, &hold_key, false, self.hold_turns);
                }
                record_routing_decision(source, driver.provider_model(target));
                if source == DecisionSource::Override
                    && let Some(reason) = override_reason(&signal)
                {
                    tracing::info!(
                        decision_source = source.as_str(),
                        override_reason = reason.as_str(),
                        target = %target,
                        "stage router override"
                    );
                }
                // Only a resolved turn routes on this classifier's target, so it
                // is the only branch whose tier the signals actually chose — an
                // ambiguous turn is decided further down the cascade.
                self.record_handoff_note(state, request, target, tier, source);
                let evidence = match (source, confidence) {
                    (DecisionSource::Dimensions, Some(confidence)) => serde_json::json!({
                        "source": source.as_str(),
                        "confidence": confidence,
                        "threshold": threshold,
                    }),
                    _ => serde_json::json!({"source": source.as_str()}),
                };
                driver.set_evidence(evidence);
                // Prefer pick_tier's own confidence (e.g. 1.0 for an Override)
                // over re-deriving it from the neutral 0.5 placeholder.
                let conf = confidence.unwrap_or_else(|| 2.0 * (probability - 0.5).abs());
                Ok((
                    Classification::Scores(vec![Score {
                        target: target.clone(),
                        confidence: conf,
                        category: Some(category),
                        target_locked: source == DecisionSource::Override,
                    }]),
                    None,
                ))
            }
            PickOutcome::ConsultClassifier { .. } => Ok((Self::abstain(), None)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::algorithm::RuntimeModels;
    use serde_json::json;
    use std::sync::Arc;
    use switchyard_protocol::{Metadata, ModelId, Request, WireFormat, text_request};

    #[test]
    fn shell_handoff_needs_a_complete_successful_command() {
        let gate = HandoffCondition {
            tool: "exec_command".into(),
            output: "READY".into(),
        };
        let valid = "Chunk ID: 37ab\nWall time: 0.002 seconds\nProcess exited with code 0\nOriginal token count: 1\nOutput:\nREADY\n";
        assert!(gate.matches_shell(valid));
        assert!(!gate.matches_shell("READY"));
        for (from, to) in [
            ("code 0", "code 1"),
            ("code 0", "code 00"),
            (
                "Process exited with code 0",
                "Process running with session ID 1",
            ),
            ("READY", "not READY"),
            ("READY", "more\nREADY"),
            ("READY", "READY\nextra"),
            ("READY", "READY\n"),
            ("READY", "READY\nOutput:\nREADY"),
            ("0.002", "NaN"),
        ] {
            assert!(!gate.matches_shell(&valid.replace(from, to)));
        }
    }

    fn driver() -> Driver {
        Driver::new(
            "stage_test",
            Arc::new(RuntimeModels::new(
                [
                    (Category::Capable, vec![ModelId::from("strong")]),
                    (Category::Efficient, vec![ModelId::from("weak")]),
                ]
                .into(),
            )),
        )
        .0
    }

    fn signal_from(messages: serde_json::Value) -> ToolSignals {
        let raw_request = Some(json!({"model": "m", "messages": messages}));
        let request = Request {
            raw_request,
            metadata: Some(Metadata {
                wire_format: Some(WireFormat::OpenAiChat),
                ..Default::default()
            }),
            ..Default::default()
        };
        ToolSignals::from_request(&request, None)
    }

    #[test]
    fn rejected_samples_do_not_cycle_between_tiers() {
        use RejectedOutput::{OutputLimit, Unusable};
        use Tier::{Capable, Efficient};

        assert_eq!(retry_tier(Efficient, OutputLimit, 1), Some(Capable));
        assert_eq!(retry_tier(Capable, OutputLimit, 2), None);
        assert_eq!(retry_tier(Efficient, Unusable, 1), Some(Efficient));
        assert_eq!(retry_tier(Efficient, Unusable, 2), Some(Capable));
        assert_eq!(retry_tier(Capable, Unusable, 3), None);
    }

    #[test]
    fn critical_severity_overrides_to_capable() {
        let mut signal = signal_from(json!([{"role": "user", "content": "hi"}]));
        signal.severity = SEVERITY_CRITICAL;
        match pick_tier(&signal, PickerMode::EfficientFirst, 0.5) {
            PickOutcome::Resolved { tier, source, .. } => {
                assert_eq!(tier, Tier::Capable);
                assert_eq!(source, DecisionSource::Override);
            }
            other => panic!("expected override, got {other:?}"),
        }
    }

    #[test]
    fn compaction_overrides_to_capable() {
        let mut signal = signal_from(json!([{"role": "user", "content": "hi"}]));
        signal.compacted = true;
        assert!(matches!(
            pick_tier(&signal, PickerMode::EfficientFirst, 0.5),
            PickOutcome::Resolved {
                tier: Tier::Capable,
                source: DecisionSource::Override,
                ..
            }
        ));
    }

    #[test]
    fn repeated_failure_overrides_to_capable() {
        let signal = ToolSignals {
            severity: HARD_SEVERITY as f32,
            repeated_failure: true,
            ..Default::default()
        };
        assert!(matches!(
            pick_tier(&signal, PickerMode::EfficientFirst, 0.5),
            PickOutcome::Resolved {
                tier: Tier::Capable,
                source: DecisionSource::Override,
                ..
            }
        ));
    }

    #[test]
    fn override_reasons_are_specific() {
        assert_eq!(
            override_reason(&ToolSignals {
                repeated_failure: true,
                ..Default::default()
            }),
            Some(OverrideReason::RepeatedFailure)
        );
        assert_eq!(
            override_reason(&ToolSignals {
                severity: SEVERITY_CRITICAL,
                ..Default::default()
            }),
            Some(OverrideReason::CriticalError)
        );
        assert_eq!(
            override_reason(&ToolSignals {
                compacted: true,
                ..Default::default()
            }),
            Some(OverrideReason::Compaction)
        );
    }

    #[test]
    fn one_signal_scores_below_half() {
        // A single full wrong signal ≈ 0.46 confidence — just under 0.5.
        let mut signal = signal_from(json!([{"role": "user", "content": "hi"}]));
        signal.severity = HARD_SEVERITY as f32;
        let scored = score_signal(&signal);
        assert!(scored.score > 0.0);
        assert!(
            scored.confidence < 0.5,
            "one signal should not clear 0.5: {scored:?}"
        );
    }

    #[test]
    fn scorer_ceilings_match_the_documented_values() {
        // The stage-router guide's "How the score is built" quotes these four
        // scores. A constant change that moves them must update the guide too.
        let base = signal_from(json!([{"role": "user", "content": "hi"}]));
        let cases = [
            (
                "hard error alone",
                ToolSignals {
                    severity: HARD_SEVERITY as f32,
                    turn_depth: 1,
                    ..base.clone()
                },
                0.4621,
            ),
            (
                "hard error plus stall",
                ToolSignals {
                    severity: HARD_SEVERITY as f32,
                    turn_depth: STALL_MIN_TURN_DEPTH,
                    ..base.clone()
                },
                0.7616,
            ),
            (
                "one write among three operations, no error",
                ToolSignals {
                    recent_write_count: 1,
                    recent_read_count: 2,
                    turn_depth: 1,
                    ..base.clone()
                },
                -0.6911,
            ),
            (
                "full clean production",
                ToolSignals {
                    recent_write_count: 3,
                    turn_depth: 1,
                    ..base.clone()
                },
                -0.8741,
            ),
        ];
        for (name, signal, expected) in cases {
            let scored = score_signal(&signal);
            assert!(
                (scored.score - expected).abs() < 0.0005,
                "{name}: {scored:?}, documented {expected}"
            );
        }
    }

    #[test]
    fn pick_tier_treats_the_exact_threshold_score_as_ambiguous() {
        // score == threshold maps to p == 0.5 + t/2 exactly, the closed
        // ambiguous-band endpoint — a deliberate boundary reclassification
        // from the old `confidence >= threshold` framing.
        let mut signal = signal_from(json!([{"role": "user", "content": "hi"}]));
        signal.severity = HARD_SEVERITY as f32;
        let threshold = score_signal(&signal).confidence;
        assert!(matches!(
            pick_tier(&signal, PickerMode::EfficientFirst, threshold),
            PickOutcome::ConsultClassifier { .. }
        ));
    }

    #[test]
    fn the_picker_mode_names_the_tier_an_undecided_turn_falls_back_to() {
        assert_eq!(PickerMode::CapableFirst.default_tier(), Tier::Capable);
        assert_eq!(PickerMode::EfficientFirst.default_tier(), Tier::Efficient);
    }

    #[test]
    fn quiet_signal_falls_open_to_default() {
        let signal = signal_from(json!([{"role": "user", "content": "hi"}]));
        match pick_tier(&signal, PickerMode::EfficientFirst, 0.5) {
            PickOutcome::ConsultClassifier { default_tier, .. } => {
                assert_eq!(default_tier, Tier::Efficient);
            }
            other => panic!("expected consult-classifier, got {other:?}"),
        }
    }

    #[test]
    fn new_activity_suppresses_stall_dimensions_without_biasing_the_score() {
        let signal = ToolSignals {
            turn_depth: STALL_MIN_TURN_DEPTH,
            recent_new_count: 1,
            ..Default::default()
        };

        let dimensions = dimensions_from_signal(&signal);

        assert_eq!(dimensions.spinning, 0.0);
        assert_eq!(dimensions.exploring, 0.0);
        assert_eq!(score_signal(&signal).score, 0.0);
    }

    #[test]
    fn old_new_activity_does_not_suppress_a_current_stall() {
        let signal = ToolSignals {
            turn_depth: STALL_MIN_TURN_DEPTH,
            new_count: 1,
            recent_new_count: 0,
            ..Default::default()
        };

        let dimensions = dimensions_from_signal(&signal);

        assert_eq!(dimensions.spinning, 1.0);
        assert_eq!(dimensions.exploring, 0.0);
        assert!(score_signal(&signal).score > 0.0);
    }

    #[test]
    fn new_activity_does_not_dilute_existing_production() {
        let baseline = ToolSignals {
            turn_depth: STALL_MIN_TURN_DEPTH,
            recent_write_count: 1,
            ..Default::default()
        };
        let with_new = ToolSignals {
            recent_new_count: 2,
            new_count: 2,
            ..baseline.clone()
        };

        assert_eq!(
            dimensions_from_signal(&with_new).production_intensity,
            dimensions_from_signal(&baseline).production_intensity
        );
        assert_eq!(score_signal(&with_new), score_signal(&baseline));
    }

    #[test]
    fn clean_production_resolves_to_efficient() {
        let signal = ToolSignals {
            turn_depth: STALL_MIN_TURN_DEPTH,
            recent_write_count: 2,
            recent_read_count: 1,
            ..Default::default()
        };
        assert!(matches!(
            pick_tier(&signal, PickerMode::CapableFirst, 0.5),
            PickOutcome::Resolved {
                tier: Tier::Efficient,
                source: DecisionSource::Dimensions,
                ..
            }
        ));
    }

    #[test]
    fn one_clean_write_among_many_reads_resolves_to_efficient() {
        let signal = ToolSignals {
            turn_depth: STALL_MIN_TURN_DEPTH,
            recent_write_count: 1,
            recent_read_count: 15,
            ..Default::default()
        };
        assert!(matches!(
            pick_tier(&signal, PickerMode::CapableFirst, 0.5),
            PickOutcome::Resolved {
                tier: Tier::Efficient,
                source: DecisionSource::Dimensions,
                ..
            }
        ));
    }

    #[test]
    fn production_after_a_recent_error_stays_undecided() {
        let signal = ToolSignals {
            turn_depth: STALL_MIN_TURN_DEPTH,
            severity: 0.3,
            recent_write_count: 1,
            ..Default::default()
        };
        assert!(matches!(
            pick_tier(&signal, PickerMode::CapableFirst, 0.5),
            PickOutcome::ConsultClassifier {
                default_tier: Tier::Capable,
                ..
            }
        ));
    }

    #[test]
    fn production_never_escalates() {
        for severity in [0.0, 0.3, HARD_SEVERITY as f32] {
            for writes in 1..=3 {
                for reads in 0..=3 {
                    let signal = ToolSignals {
                        turn_depth: STALL_MIN_TURN_DEPTH,
                        severity,
                        recent_write_count: writes,
                        recent_read_count: reads,
                        ..Default::default()
                    };
                    let scored = score_signal(&signal);
                    assert!(
                        scored.score < 0.5,
                        "severity {severity}, {writes} writes, {reads} reads: {scored:?}"
                    );
                }
            }
        }
    }

    // ─── StageClassifier ─────────────────────────────────────────────────

    /// A `State` carrying `signal` as its tool signals.
    fn state_with(signal: ToolSignals) -> State {
        State {
            tool_signals: Some(signal),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn classified_tier_controls_the_stage_threshold() -> Result<()> {
        let mut state = state_with(ToolSignals {
            severity: 0.3,
            recent_edit_count: 1,
            tool_result_count: 1,
            ..Default::default()
        });
        for (tier, threshold, expected) in [
            (Tier::Capable, 0.0, Some(ModelId::from("weak"))),
            (Tier::Efficient, 0.0, None),
            (Tier::Capable, 0.5, None),
        ] {
            set_fall_open(&mut state, tier);
            let (classification, _) = StageClassifier::new(PickerMode::EfficientFirst, 0.5)
                .with_capable_first_threshold(threshold)
                .score(&mut state, &mut Request::default(), &driver())
                .await?;
            assert_eq!(
                classification.argmax(false)?.map(|score| score.target),
                expected
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn classifier_defaults_without_tool_signals() -> Result<()> {
        // No tool activity yet — nothing to score, so the signals have no opinion
        // and the turn belongs to whatever the cascade has behind them.
        let mut state = State::default();
        let classification = StageClassifier::new(PickerMode::EfficientFirst, 0.5)
            .score(&mut state, &mut Request::default(), &driver())
            .await?;
        assert!(classification.0.argmax(false)?.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn classifier_escalates_critical_severity_to_strong() -> Result<()> {
        // Critical severity is a hard override → a definite score for the capable tier.
        let signal = ToolSignals {
            severity: SEVERITY_CRITICAL,
            ..Default::default()
        };
        let mut state = state_with(signal);
        let driver = driver();
        let classification = StageClassifier::new(PickerMode::EfficientFirst, 0.5)
            .score(&mut state, &mut Request::default(), &driver)
            .await?;
        match classification.0 {
            Classification::Scores(scores) => {
                assert_eq!(scores.len(), 1);
                assert_eq!(scores[0].target, "strong");
                // An override is maximally certain, not `score.abs() == 0.0`.
                assert_eq!(scores[0].confidence, 1.0);
                assert!(scores[0].target_locked);
            }
            _ => panic!("expected a definite classification"),
        }
        Ok(())
    }

    #[tokio::test]
    async fn clean_production_resolves_to_the_efficient_tier() -> Result<()> {
        let signal = ToolSignals {
            tests_passed: true,
            no_error_streak: 1,
            recent_write_count: 1,
            severity: 0.0,
            ..Default::default()
        };
        let mut state = state_with(signal);
        let driver = driver();
        let classification = StageClassifier::new(PickerMode::EfficientFirst, 0.5)
            .score(&mut state, &mut Request::default(), &driver)
            .await?;
        match classification.0 {
            Classification::Scores(scores) => {
                assert_eq!(scores[0].target, "weak");
                assert!(!scores[0].target_locked);
            }
            _ => panic!("expected a definite classification"),
        }
        Ok(())
    }

    #[tokio::test]
    async fn escalation_holds_capable_for_two_more_turns() -> Result<()> {
        let classifier = StageClassifier::new(PickerMode::EfficientFirst, 0.5);
        let mut state = state_with(critical());
        let driver = driver();

        for _ in 0..3 {
            let classification = classifier
                .score(&mut state, &mut Request::default(), &driver)
                .await?;
            assert_eq!(classification.0.argmax(false)?.unwrap().target, "strong");
            state.tool_signals = Some(ToolSignals::default());
        }

        let classification = classifier
            .score(&mut state, &mut Request::default(), &driver)
            .await?;
        assert!(classification.0.argmax(false)?.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn passing_tests_do_not_interrupt_the_capable_hold() -> Result<()> {
        let classifier = StageClassifier::new(PickerMode::EfficientFirst, 0.5);
        let mut state = state_with(critical());
        let driver = driver();
        classifier
            .score(&mut state, &mut Request::default(), &driver)
            .await?;
        state.tool_signals = Some(ToolSignals {
            tests_passed: true,
            no_error_streak: 1,
            severity: HARD_SEVERITY as f32,
            ..Default::default()
        });

        let classification = classifier
            .score(&mut state, &mut Request::default(), &driver)
            .await?;
        assert_eq!(classification.0.argmax(false)?.unwrap().target, "strong");
        assert_eq!(state.extra.get(HOLD_TURNS_KEY), Some(&StateValue::Count(1)));
        Ok(())
    }

    #[tokio::test]
    async fn capable_hold_is_isolated_per_agent() -> Result<()> {
        let classifier = StageClassifier::new(PickerMode::EfficientFirst, 0.5);
        let mut state = state_with(critical());
        let driver = driver();
        let mut parent = Request {
            metadata: Some(Metadata {
                agent_id: Some("parent".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        classifier.score(&mut state, &mut parent, &driver).await?;

        state.tool_signals = Some(ToolSignals::default());
        let mut child = Request {
            metadata: Some(Metadata {
                agent_id: Some("child".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let classification = classifier.score(&mut state, &mut child, &driver).await?;

        assert!(classification.0.argmax(false)?.is_none());
        assert!(matches!(
            state.extra.get("hold_turns:parent"),
            Some(StateValue::Count(2))
        ));
        Ok(())
    }

    #[tokio::test]
    async fn zero_disables_the_capable_hold() -> Result<()> {
        let classifier = StageClassifier::new(PickerMode::EfficientFirst, 0.5).with_hold_turns(0);
        let mut state = state_with(critical());
        let driver = driver();
        classifier
            .score(&mut state, &mut Request::default(), &driver)
            .await?;
        state.tool_signals = Some(ToolSignals::default());

        let classification = classifier
            .score(&mut state, &mut Request::default(), &driver)
            .await?;
        assert!(classification.0.argmax(false)?.is_none());
        Ok(())
    }

    /// Holds skip signal extraction and notes, then resolve at full confidence.
    #[tokio::test]
    async fn held_decisions_have_full_confidence_without_tool_signals() -> Result<()> {
        for (tier_label, target, category) in [
            (Tier::Capable.label(), "strong", Category::Capable),
            (Tier::Efficient.label(), "weak", Category::Efficient),
        ] {
            for value in [StateValue::Count(1), StateValue::Bool(true)] {
                let mut state = State::default();
                state.extra.insert(HOLD_TURNS_KEY.to_string(), value);
                state.extra.insert(
                    PREVIOUS_TIER_KEY.to_string(),
                    StateValue::String(tier_label.to_string()),
                );
                let classifier = StageClassifier::new(PickerMode::EfficientFirst, 0.5)
                    .with_handoff_notes(config(false));
                let mut request = crate::algorithms::util::tier_fixtures::turn_request(true);
                let original = request.llm_request.clone();
                let driver = driver();
                classifier
                    .process(
                        &mut state,
                        Event::Request {
                            request: &mut request,
                            driver: &driver,
                        },
                    )
                    .await?;
                assert!(
                    state.tool_signals.is_none(),
                    "held turns must not extract signals"
                );
                let (classification, _) =
                    classifier.score(&mut state, &mut request, &driver).await?;
                let winner = classification.argmax(false)?.expect("a hold must resolve");
                assert_eq!(winner.target, target);
                assert_eq!(winner.category, Some(category.clone()));
                assert_eq!(winner.confidence, 1.0);
                assert!(winner.target_locked);
                assert_eq!(
                    request.llm_request, original,
                    "held turns must not add handoff notes"
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn classifier_falls_open_to_default_and_records_it() -> Result<()> {
        // A quiet signal corroborates neither axis, so the scorer abstains.
        let mut state = state_with(ToolSignals::default());
        let classification = StageClassifier::new(PickerMode::EfficientFirst, 0.5)
            .score(&mut state, &mut Request::default(), &driver())
            .await?;
        assert!(classification.0.argmax(false)?.is_none());
        Ok(())
    }

    const ESCALATION: &str = "recovering from an error";
    const DEESCALATION: &str = "settled — carry on";

    fn config(only_on_wrong_signal_escalation: bool) -> HandoffNoteConfig {
        HandoffNoteConfig::new(
            ESCALATION,
            Some(DEESCALATION.to_string()),
            only_on_wrong_signal_escalation,
        )
    }

    #[test]
    fn escalation_note_applies_to_signal_driven_capable() {
        for source in [DecisionSource::Override, DecisionSource::Dimensions] {
            assert_eq!(
                config(true).note_for(Tier::Capable, source),
                Some(ESCALATION)
            );
        }
    }

    #[test]
    fn no_escalation_note_on_an_ambiguous_turn_when_gated() {
        assert_eq!(
            config(true).note_for(Tier::Capable, DecisionSource::Ambiguous),
            None
        );
    }

    #[test]
    fn escalation_note_on_an_ambiguous_turn_when_not_gated() {
        assert_eq!(
            config(false).note_for(Tier::Capable, DecisionSource::Ambiguous),
            Some(ESCALATION)
        );
    }

    #[test]
    fn deescalation_note_applies_to_efficient_when_configured() {
        assert_eq!(
            config(true).note_for(Tier::Efficient, DecisionSource::Dimensions),
            Some(DEESCALATION)
        );
    }

    #[test]
    fn no_deescalation_note_when_unconfigured() {
        let config = HandoffNoteConfig::new(ESCALATION, None, true);
        assert_eq!(
            config.note_for(Tier::Efficient, DecisionSource::Dimensions),
            None
        );
    }

    // ─── handoff notes ───────────────────────────────────────────────────

    /// A classifier that hands the capable tier an escalation note, gated to
    /// signal-driven escalations.
    fn noting_classifier(mode: PickerMode) -> StageClassifier {
        StageClassifier::new(mode, 0.5).with_handoff_notes(HandoffNoteConfig::new(
            ESCALATION,
            Some(DEESCALATION.to_string()),
            true,
        ))
    }

    /// A one-user-turn request, the thing a note gets spliced into.
    fn request() -> Request {
        Request {
            llm_request: text_request(Some("auto".to_string()), "hi"),
            raw_request: None,
            metadata: None,
        }
    }

    /// The trailing user turn's text, note included.
    fn trailing_text(request: &Request) -> Option<String> {
        request
            .llm_request
            .messages
            .last()
            .and_then(|message| message.text_content("|"))
    }

    /// The signal that forces an escalation on the override path.
    fn critical() -> ToolSignals {
        ToolSignals {
            severity: SEVERITY_CRITICAL,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn a_signal_driven_escalation_carries_the_note() -> Result<()> {
        let mut state = state_with(critical());
        let mut request = request();
        let driver = driver();

        noting_classifier(PickerMode::EfficientFirst)
            .score(&mut state, &mut request, &driver)
            .await?;

        assert_eq!(trailing_text(&request), Some(ESCALATION.to_string()));
        Ok(())
    }

    #[tokio::test]
    async fn held_turns_do_not_repeat_the_escalation_note() -> Result<()> {
        let classifier = noting_classifier(PickerMode::EfficientFirst);
        let mut state = state_with(critical());
        let driver = driver();

        let mut first = request();
        classifier.score(&mut state, &mut first, &driver).await?;
        assert_eq!(trailing_text(&first), Some(ESCALATION.to_string()));

        for _ in 0..2 {
            let mut held = request();
            classifier.score(&mut state, &mut held, &driver).await?;
            assert_eq!(trailing_text(&held), Some("hi".to_string()));
        }
        Ok(())
    }

    #[tokio::test]
    async fn clean_production_hands_back_with_the_deescalation_note() -> Result<()> {
        let signal = ToolSignals {
            tests_passed: true,
            no_error_streak: 1,
            recent_write_count: 1,
            ..Default::default()
        };
        let mut state = state_with(signal);
        let mut request = request();
        let driver = driver();

        noting_classifier(PickerMode::EfficientFirst)
            .score(&mut state, &mut request, &driver)
            .await?;

        assert_eq!(trailing_text(&request), Some(DEESCALATION.to_string()));
        Ok(())
    }

    #[tokio::test]
    async fn no_note_on_an_ambiguous_turn() -> Result<()> {
        // A quiet signal falls open: the cascade, not these signals, picks the
        // tier, so there is no signal-driven handover to narrate.
        let mut state = state_with(ToolSignals::default());
        let mut request = request();

        let classification = noting_classifier(PickerMode::CapableFirst)
            .score(&mut state, &mut request, &driver())
            .await?;

        assert!(matches!(classification.0, Classification::Ambiguous(_)));
        assert_eq!(trailing_text(&request), Some("hi".to_string()));
        Ok(())
    }

    #[tokio::test]
    async fn no_note_when_notes_are_unconfigured() -> Result<()> {
        let mut state = state_with(critical());
        let mut request = request();
        let driver = driver();

        StageClassifier::new(PickerMode::EfficientFirst, 0.5)
            .score(&mut state, &mut request, &driver)
            .await?;

        assert_eq!(trailing_text(&request), Some("hi".to_string()));
        Ok(())
    }
}
