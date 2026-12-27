// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Signal-driven stage routing for coding agents.
//!
//! [`StageRouter`] is the assembled algorithm: a [`FallThrough`] pre-wired with
//! the tool-signal processor that reads each turn's tool results and the
//! [`StageClassifier`] that scores them onto the capable/efficient tiers. The cascade
//! is an internal detail — callers drive the algorithm, not its parts.
//!
//! Signals do not decide every turn. An under-threshold turn abstains and falls
//! through to the optional [`LlmTaskClassifier`] — the capability route's judge,
//! joined in unchanged — and then to the picker's default tier, or to an
//! override a decider ahead of stage set in its place.
//!
use std::sync::Arc;

use async_trait::async_trait;

use super::fall_through::FallThrough;
use super::llm_class::{
    CustomClassifierConfig, LlmClassifierConfig, LlmTaskClassifier, TaskClassifierConfig,
};
use super::util::affinity::{ClassifyTrigger, has_new_user_turn};
use super::util::cache_aware::CacheAware;
use super::util::stage::{
    DecisionSource, HandoffClassifier, HandoffCondition, HandoffNoteConfig, PickerMode,
    StageClassifier, Tier, fall_open_tier, record_routing_decision, score_signal,
};
use super::util::target_pool::TargetPool;
use super::util::tool_signals::{DEFAULT_RECENT_WINDOW, ToolSemantics, ToolSignalProcessor};
use crate::core::algorithm::{Algorithm, Driver};
use crate::core::classifier::{Classification, Classifier, Score};
use crate::core::processor::{Event, Processor};
use crate::core::state::State;
use crate::{LibsyError, Result};
use switchyard_protocol::{Category, Request, Response, SessionKey};

/// Telemetry name for a router this module assembles.
const STAGE_ROUTER: &str = "stage_router";

struct TierPromptProcessor {
    capable: Option<String>,
    efficient: Option<String>,
}

#[async_trait]
impl Processor for TierPromptProcessor {
    async fn process(&self, state: &mut State, event: Event<'_>) -> Result<()> {
        if let Event::Decision {
            driver,
            category,
            selected_model_id,
            ..
        } = event
        {
            state.target_prompts.clear();
            for (tier, prompt) in [
                (Category::Capable, &self.capable),
                (Category::Efficient, &self.efficient),
            ] {
                if let Some(prompt) = prompt {
                    for target in driver.models_for(&tier) {
                        if target != selected_model_id || category.as_ref() == Some(&tier) {
                            state.target_prompts.insert(target.clone(), prompt.clone());
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Attributes a turn to the classifier it wraps, when that classifier decides it.
///
/// The classifiers themselves are composition-agnostic and write no state; only
/// this router knows where each sits in its cascade.
struct SourceStamp {
    inner: Arc<dyn Classifier>,
    source: DecisionSource,
    judge: Option<switchyard_protocol::ModelId>,
    skip_user_turn: bool,
    pool: Option<TargetPool>,
}

#[async_trait]
impl Classifier for SourceStamp {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        if self.skip_user_turn && has_new_user_turn(&request.llm_request.messages) {
            return Ok((Classification::Ambiguous(Vec::new()), None));
        }
        let scoped = self
            .judge
            .as_ref()
            .map(|judge| driver.for_judge(judge.clone()));
        let driver = scoped.as_ref().unwrap_or(driver);
        let (mut classification, served) = self.inner.score(state, request, driver).await?;
        // An abstaining classifier passes the turn on, so it is not its to claim.
        if let Some(mut winner) = classification.argmax(false)? {
            if let Some(pool) = &self.pool {
                if !pool.contains(&winner.target) {
                    return Err(LibsyError::AlgorithmError {
                        message: format!(
                            "classifier selected target {} outside the target pool",
                            winner.target
                        ),
                    });
                }
                winner.category = pool.category_for(&winner.target);
            }
            record_routing_decision(self.source, driver.provider_model(&winner.target));
            driver.set_evidence_if_empty(serde_json::json!({
                "source": self.source.as_str(),
            }));
            if self.pool.is_some() {
                classification = Classification::Scores(vec![winner]);
            }
        }
        Ok((classification, served))
    }
}

/// Closes the cascade at zero confidence: a fallback, not a judgement.
struct FallOpen {
    default_tier: Tier,
    pool: Option<TargetPool>,
}

#[async_trait]
impl Classifier for FallOpen {
    async fn score(
        &self,
        state: &mut State,
        _request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let tier = fall_open_tier(state).unwrap_or(self.default_tier);
        let (target, category) = if let (Some(pool), Some(signal)) =
            (&self.pool, state.tool_signals.as_ref())
            && let value = score_signal(signal).probability()
            && (signal.tool_result_count > 0 || value != 0.5)
        {
            let target = pool
                .resolve_ambiguous(value, tier == Tier::Capable)?
                .clone();
            let category = pool.category_for(&target);
            (target, category)
        } else {
            let category = match tier {
                Tier::Capable => Category::Capable,
                Tier::Efficient => Category::Efficient,
            };
            (driver.first_model_for(&category)?.clone(), Some(category))
        };
        Ok((
            Classification::Scores(vec![Score {
                target,
                confidence: 0.0,
                category,
                target_locked: false,
            }]),
            None,
        ))
    }
}

/// The capability judge a stage router falls through to.
pub struct LlmFallback {
    /// Overrides the runtime judge for this stage configuration.
    pub target: Option<switchyard_protocol::ModelId>,
    /// Judge configuration. Its `recent_turn_window` counts trailing messages, while
    /// this router's `recent_window` counts tool results.
    /// Note: `classify_trigger` and `message_hash_fallback` have no effect here. The judge
    /// runs as a cascade classifier on every ambiguous turn, not as a standalone algorithm,
    /// so no verdict is retained.
    pub config: TaskClassifierConfig,
}

/// Categorical JSON Schema judge for pools with more than two targets.
///
/// The judge's target-selector policy looks up the chosen label as a named
/// category in [`crate::RuntimeModels`]. When using labels `target_0` through
/// `target_{n-1}`, runtime models must map `Category::Named("target_{i}")` to
/// `pool.targets()[i]`.
pub struct CategoricalFallback {
    /// Overrides the runtime judge for this stage configuration.
    pub target: Option<switchyard_protocol::ModelId>,
    /// Custom schema and target-selector contract.
    pub config: CustomClassifierConfig,
    /// Whether judge call errors fall open to the picker default.
    pub fail_open: bool,
}

/// How a stage router scores turns, and what it hands the model it picks.
pub struct StageRouterConfig {
    /// Optional capable and efficient targets for this stage profile.
    pub tier_targets: Option<[switchyard_protocol::ModelId; 2]>,
    /// Optional ordered target pool for multi-target score resolution.
    pub pool: Option<TargetPool>,
    /// Tier a turn falls open to when the scorer is not confident.
    pub mode: PickerMode,
    /// How much corroboration a decisive pick needs, in `[0.0, 1.0]`.
    pub confidence_threshold: f64,
    /// Checks discretionary switches against the estimated change in call cost.
    pub cache_aware: bool,
    /// Largest allowed cache penalty: the destination's predicted bill divided
    /// by the bill for the current model's predicted tokens at the
    /// destination's rates. Must be finite and `1.0` or greater.
    pub max_cache_penalty: f64,
    /// Threshold after an outer classifier selects capable-first. Defaults to `0.0`.
    pub capable_first_threshold: f64,
    /// Trailing tool results the signals are computed over. `None` uses
    /// [`DEFAULT_RECENT_WINDOW`].
    pub recent_window: Option<usize>,
    /// Exact tool-name semantics added to the built-in coding vocabulary.
    pub tool_semantics: ToolSemantics,
    /// Switches a capable-first route to efficient when a named tool returns the exact text.
    pub handoff_on: Option<HandoffCondition>,
    /// Escalate on context compaction. Enabled by default.
    pub compaction_override: bool,
    /// Requests to keep on the selected tier after switching to it. `0`
    /// disables the hold.
    pub hold_turns: i64,
    /// Pin the capable tier after switching to it until the session resets.
    pub capable_sticky: bool,
    /// Pin the efficient tier after switching to it until the session resets.
    /// Defaults to `true` with `handoff_on` or composite's capable-first profile.
    /// Otherwise defaults to `false`.
    pub efficient_sticky: Option<bool>,
    /// Note handed to the model on a signal-driven escalation, and on a
    /// hand-back to the efficient tier when a de-escalation note is configured.
    pub handoff_notes: Option<HandoffNoteConfig>,
    /// System prompt handed to the runtime capable model.
    pub capable_system_prompt: Option<String>,
    /// System prompt handed to the runtime efficient model.
    pub efficient_system_prompt: Option<String>,
    /// Capability judge consulted on turns the signals leave undecided. It uses
    /// the runtime judge model and the standalone capability route's settings.
    pub llm_fallback: Option<LlmFallback>,
    /// Categorical JSON Schema judge consulted on undecided turns for N-target pools.
    pub categorical_fallback: Option<CategoricalFallback>,
}

impl StageRouterConfig {
    /// The signal-only configuration: no notes, no per-tier prompts, no judge.
    /// Set the optional fields to add them.
    pub fn new(mode: PickerMode, confidence_threshold: f64) -> Self {
        Self {
            mode,
            tier_targets: None,
            pool: None,
            confidence_threshold,
            cache_aware: false,
            // A move has a penalty of 2.5 in this example, which counts input cost
            // only. Cache reads cost a tenth of the input rate. The current model reads
            // the whole prompt from its cache. The destination reads five sixths of the
            // prompt from its cache and pays the full input rate for the other sixth.
            max_cache_penalty: 2.5,
            capable_first_threshold: 0.0,
            recent_window: None,
            tool_semantics: ToolSemantics::default(),
            handoff_on: None,
            compaction_override: true,
            hold_turns: 2,
            capable_sticky: false,
            efficient_sticky: None,
            handoff_notes: None,
            capable_system_prompt: None,
            efficient_system_prompt: None,
            llm_fallback: None,
            categorical_fallback: None,
        }
    }
}

/// Routes coding-agent turns between a capable and an efficient tier: tool signals
/// decide first, an optional capability judge takes the turns they cannot, and
/// the picker's default tier closes the cascade so a turn is never left unrouted.
pub struct StageRouter {
    route: FallThrough,
    explicit_handoff: bool,
}

impl StageRouter {
    /// Routes between the runtime `capable` and `efficient` models. The judge,
    /// when configured, is called through the runtime `judge` model.
    ///
    /// Errors if either threshold in `config` is outside `[0.0, 1.0]`, or if
    /// `hold_turns` is outside `0..=u32::MAX`. Also rejects a
    /// fallback judge configured to retain verdicts: it runs on every ambiguous
    /// turn, so `classify_trigger` and `message_hash_fallback` would do nothing.
    pub fn new(config: StageRouterConfig) -> Result<Self> {
        Ok(Self {
            explicit_handoff: config.handoff_on.is_some(),
            route: build_stage_route(config, false)?,
        })
    }
}

#[async_trait]
impl Algorithm for StageRouter {
    fn name(&self) -> &str {
        STAGE_ROUTER
    }

    /// Cache-aware routes use completed calls to estimate switch costs.
    fn tracks_calls(&self, request: &Request) -> bool {
        self.route.tracks_calls(request)
    }

    async fn observe_call(
        &self,
        session_key: &SessionKey,
        call: switchyard_costs::session::SessionCall,
    ) {
        self.route.observe_call(session_key, call).await;
    }

    async fn route(
        self: Arc<Self>,
        driver: Driver,
        request: Request,
    ) -> Result<crate::RoutingOutcome> {
        let mut outcome = self.route.execute(driver, request).await?;
        if self.explicit_handoff {
            // Keep only the chosen tier so a fallback retry cannot bypass the handoff gate.
            outcome.selected_model_ids.truncate(1);
        }
        Ok(outcome)
    }
}

fn reject_fallback_retention(
    classify_trigger: ClassifyTrigger,
    message_hash_fallback: bool,
) -> Result<()> {
    if classify_trigger != ClassifyTrigger::EveryRequest || message_hash_fallback {
        return Err(LibsyError::AlgorithmError {
            message: "classify_trigger and message_hash_fallback have no effect on the \
                      stage fallback judge, which runs on every ambiguous turn. Remove \
                      them, or use a composite route to judge once per user turn"
                .to_string(),
        });
    }
    Ok(())
}

fn validate_stage_config(config: &StageRouterConfig) -> Result<()> {
    let err = |message: String| LibsyError::AlgorithmError { message };
    let pool_len = config.pool.as_ref().map_or(0, TargetPool::target_count);
    if config.pool.is_some() && config.tier_targets.is_some() {
        return Err(err(
            "tier target overrides cannot be combined with a target pool".into(),
        ));
    }
    if config.llm_fallback.is_some() && config.categorical_fallback.is_some() {
        return Err(err("configure only one stage fallback judge".into()));
    }
    if config.categorical_fallback.is_some() && pool_len <= 2 {
        return Err(err(
            "categorical stage fallback requires a target pool with more than 2 targets".into(),
        ));
    }
    if pool_len > 2 && config.llm_fallback.is_some() {
        return Err(err(format!(
            "binary stage fallback supports at most 2 pool targets, but {pool_len} are configured; use a categorical fallback"
        )));
    }
    if let Some(fb) = &config.llm_fallback {
        reject_fallback_retention(fb.config.classify_trigger, fb.config.message_hash_fallback)?;
    }
    if let Some(fb) = &config.categorical_fallback {
        reject_fallback_retention(fb.config.classify_trigger, fb.config.message_hash_fallback)?;
    }
    for (name, threshold) in [
        ("confidence_threshold", config.confidence_threshold),
        ("capable_first_threshold", config.capable_first_threshold),
    ] {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(err(format!(
                "{name} must be between 0 and 1, got {threshold}"
            )));
        }
    }
    if !config.max_cache_penalty.is_finite() || config.max_cache_penalty < 1.0 {
        return Err(err(format!(
            "max_cache_penalty must be a finite number, 1 or greater, got {}",
            config.max_cache_penalty
        )));
    }
    config.tool_semantics.validate()?;
    if !(0..=i64::from(u32::MAX)).contains(&config.hold_turns) {
        let message = if config.hold_turns == -1 {
            "hold_turns = -1 is rejected; use capable_sticky or efficient_sticky, or use the pinned model directly instead".into()
        } else {
            format!(
                "hold_turns must be between 0 and {}, got {}",
                u32::MAX,
                config.hold_turns
            )
        };
        return Err(err(message));
    }
    Ok(())
}

/// Builds the stage cascade so composite routers can prepend a classifier.
pub(crate) fn build_stage_route(
    config: StageRouterConfig,
    reset_on_user_turn: bool,
) -> Result<FallThrough> {
    validate_stage_config(&config)?;
    if let Some(condition) = config.handoff_on {
        if config.mode != PickerMode::CapableFirst
            || config.pool.is_some()
            || config.llm_fallback.is_some()
            || config.categorical_fallback.is_some()
            || reset_on_user_turn
        {
            return Err(LibsyError::AlgorithmError {
                message: "handoff_on requires a standalone capable_first route without a pool or classifier".into(),
            });
        }
        if config.cache_aware {
            return Err(LibsyError::AlgorithmError {
                message: "handoff_on cannot be combined with cache_aware".into(),
            });
        }
        if condition.tool.trim().is_empty() || condition.output.trim().is_empty() {
            return Err(LibsyError::AlgorithmError {
                message: "handoff_on requires nonempty tool and output values".into(),
            });
        }
        let handoff = Arc::new(HandoffClassifier {
            condition,
            hold_turns: config.hold_turns,
            capable_sticky: config.capable_sticky,
            efficient_sticky: config.efficient_sticky.unwrap_or(true),
            tier_targets: config.tier_targets,
            handoff_notes: config.handoff_notes,
            capable_system_prompt: config.capable_system_prompt,
            efficient_system_prompt: config.efficient_system_prompt,
        });
        return Ok(FallThrough::new_with_state()
            .with_name(STAGE_ROUTER)
            .with_processor(handoff.clone())
            .with_classifier(handoff));
    }
    let fall_open = FallOpen {
        default_tier: config.mode.default_tier(),
        pool: config.pool.clone(),
    };
    let mut classifier = StageClassifier::new(config.mode, config.confidence_threshold)
        .with_capable_first_threshold(config.capable_first_threshold)
        .with_compaction_override(config.compaction_override)
        .with_hold_turns(config.hold_turns)
        .with_capable_sticky(config.capable_sticky)
        .with_efficient_sticky(config.efficient_sticky.unwrap_or(false));
    classifier.reset_on_user_turn = reset_on_user_turn;
    classifier.tier_targets = config.tier_targets;
    if config.cache_aware {
        classifier.cache_aware = Some(CacheAware::new(config.max_cache_penalty)?);
    }
    if let Some(pool) = config.pool.clone() {
        tracing::debug!(pool = ?pool, "Stage target pool configured");
        classifier = classifier.with_pool(pool);
    }
    if let Some(notes) = config.handoff_notes {
        classifier = classifier.with_handoff_notes(notes);
    }
    let signals = ToolSignalProcessor {
        recent_window: config.recent_window.unwrap_or(DEFAULT_RECENT_WINDOW),
        tool_semantics: config.tool_semantics,
    };
    let classifier = Arc::new(classifier.with_signals(signals));
    let mut router = FallThrough::new_with_state()
        .with_name(STAGE_ROUTER)
        .with_processor(classifier.clone())
        .with_classifier(classifier);
    let fallback: Option<(Arc<dyn Classifier>, Option<switchyard_protocol::ModelId>)> =
        if let Some(fb) = config.llm_fallback {
            Some((
                Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Capability {
                    config: fb.config,
                })?),
                fb.target,
            ))
        } else if let Some(fb) = config.categorical_fallback {
            Some((
                LlmTaskClassifier::custom_classifier(&fb.config, fb.fail_open, !fb.fail_open)?,
                fb.target,
            ))
        } else {
            None
        };
    if let Some((inner, judge)) = fallback {
        router = router.with_classifier(Arc::new(SourceStamp {
            inner,
            source: DecisionSource::LlmClassifier,
            judge,
            skip_user_turn: reset_on_user_turn,
            pool: config.pool,
        }));
    }
    router = router.with_classifier(Arc::new(SourceStamp {
        inner: Arc::new(fall_open),
        source: DecisionSource::FallOpen,
        judge: None,
        skip_user_turn: false,
        pool: None,
    }));
    if config.capable_system_prompt.is_some() || config.efficient_system_prompt.is_some() {
        router = router.with_processor(Arc::new(TierPromptProcessor {
            capable: config.capable_system_prompt,
            efficient: config.efficient_system_prompt,
        }));
    }
    Ok(router)
}

#[cfg(test)]
mod tests {
    use crate::{CapabilityJudgeConfig, LlmCapabilityConfig};
    use std::collections::HashMap;
    use std::sync::Arc;

    use async_trait::async_trait;
    use parking_lot::Mutex;

    use super::*;
    use crate::algorithms::util::stage::{clear_fall_open, set_fall_open};
    use crate::algorithms::util::tier_fixtures::{JUDGE, Recorder, turn_request};
    use crate::core::testing::test_drive_with_models;
    use switchyard_protocol::{Category, ModelId};

    /// A classifier that always picks `target`, standing in for a cascade member.
    struct Fixed(&'static str);

    #[async_trait]
    impl Classifier for Fixed {
        async fn score(
            &self,
            _state: &mut State,
            _request: &mut Request,
            _driver: &Driver,
        ) -> Result<(Classification, Option<Response>)> {
            Ok((
                Classification::Scores(vec![Score {
                    target: ModelId::from(self.0),
                    confidence: 1.0,
                    category: None,
                    target_locked: false,
                }]),
                None,
            ))
        }
    }

    /// A classifier that never decides.
    struct Abstains;

    #[async_trait]
    impl Classifier for Abstains {
        async fn score(
            &self,
            _state: &mut State,
            _request: &mut Request,
            _driver: &Driver,
        ) -> Result<(Classification, Option<Response>)> {
            Ok((Classification::Ambiguous(vec![]), None))
        }
    }

    async fn stamped(inner: Arc<dyn Classifier>) -> Result<Option<String>> {
        let stamp = SourceStamp {
            inner,
            source: DecisionSource::LlmClassifier,
            judge: None,
            skip_user_turn: false,
            pool: None,
        };
        let (driver, mut rx) = Driver::new("test", Arc::new(crate::RuntimeModels::default()));
        stamp
            .score(&mut State::default(), &mut Request::default(), &driver)
            .await?;
        driver
            .finish(Ok(crate::RoutingOutcome::route_to(
                "strong".into(),
                Vec::new(),
                Request::default(),
            )))
            .await?;
        let Some(Ok(crate::Step::Done(outcome))) = rx.recv().await else {
            panic!("expected Done step");
        };
        Ok(outcome
            .metadata
            .and_then(|metadata| metadata.evidence)
            .and_then(|evidence| evidence.get("source")?.as_str().map(str::to_string)))
    }

    #[tokio::test]
    async fn source_stamp_credits_winners_and_rejects_out_of_pool_targets() -> Result<()> {
        assert_eq!(
            stamped(Arc::new(Fixed("strong"))).await?.as_deref(),
            Some("llm-classifier")
        );
        assert_eq!(stamped(Arc::new(Abstains)).await?, None);
        let stamp = SourceStamp {
            inner: Arc::new(Fixed("outsider")),
            source: DecisionSource::LlmClassifier,
            judge: None,
            skip_user_turn: false,
            pool: Some(target_pool(&["weak", "middle", "strong"])),
        };
        let (driver, _rx) = Driver::new("test", Arc::new(crate::RuntimeModels::default()));
        let err = stamp
            .score(&mut State::default(), &mut Request::default(), &driver)
            .await
            .err()
            .expect("out-of-pool target must return an error")
            .to_string();
        assert!(
            err.contains("outsider") && err.contains("outside the target pool"),
            "{err}"
        );
        Ok(())
    }

    fn routed_targets(recorder: &Recorder) -> Vec<String> {
        recorder.routed().into_iter().map(|c| c.target).collect()
    }

    fn config() -> StageRouterConfig {
        StageRouterConfig::new(PickerMode::EfficientFirst, 0.5)
    }

    fn runtime_models() -> HashMap<Category, Vec<ModelId>> {
        runtime_models_for("strong", "weak")
    }

    fn runtime_models_for(capable: &str, efficient: &str) -> HashMap<Category, Vec<ModelId>> {
        [
            (Category::Judge, vec![ModelId::from(JUDGE)]),
            (Category::Efficient, vec![ModelId::from(efficient)]),
            (Category::Capable, vec![ModelId::from(capable)]),
            (
                Category::Any,
                vec![ModelId::from(capable), ModelId::from(efficient)],
            ),
        ]
        .into()
    }

    /// A completed 20,000-token call. Provider model IDs differ from route targets.
    fn cache_call(target: &str, read: u64) -> switchyard_costs::session::SessionCall {
        let model = if target == "weak" { "cold" } else { "warm" };
        let mut call =
            switchyard_costs::session::SessionCall::new(switchyard_protocol::ObservedCall {
                outcome: switchyard_protocol::ModelCallObservation {
                    logical_call_id: None,
                    selected_model: model.into(),
                    is_success: true,
                    duration: std::time::Duration::ZERO,
                    usage: Some(switchyard_protocol::Usage {
                        input_tokens: Some(20_000 - read),
                        output_tokens: Some(500),
                        cache: switchyard_protocol::Usage::cache_details(Some(read), None),
                        ..Default::default()
                    }),
                },
                request: Default::default(),
                response: None,
            });
        call.request_metadata = Some(switchyard_protocol::Metadata::default());
        call.response_metadata = Some(switchyard_protocol::Metadata {
            served_model: Some(target.into()),
            ..Default::default()
        });
        // Calibrate prompt size against a clean tool-result turn.
        let bytes = switchyard_costs::session::prompt_bytes(&turn_request(false).llm_request);
        call.record_sent_request(bytes);
        call
    }

    /// The current model read 19,000 cached tokens on stays. Each return to
    /// the destination read only 2,000, so the cache penalty of a switch is
    /// above the default limit.
    fn cache_history(
        current: &str,
        destination: &str,
    ) -> [switchyard_costs::session::SessionCall; 8] {
        let stay = (current, 19_000);
        let visit = (destination, 2_000);
        [
            (destination, 0),
            (current, 0),
            stay,
            visit,
            stay,
            stay,
            visit,
            stay,
        ]
        .map(|(target, read)| cache_call(target, read))
    }

    fn priced_models() -> Result<crate::RuntimeModels> {
        let pricing = switchyard_costs::Pricing::parse(
            br#"{"prices":[{"models":["cold","warm"],
            "input":10,"output":20,"cache_read":0,"cache_write":10}]}"#,
        )
        .map_err(|message| LibsyError::AlgorithmError { message })?;
        Ok(crate::RuntimeModels::new(runtime_models())
            .with_provider_models(
                [
                    ("weak".into(), "cold".into()),
                    ("strong".into(), "warm".into()),
                ]
                .into(),
            )
            .with_pricing(Arc::new(pricing)))
    }

    #[tokio::test]
    async fn cost_check_can_veto_a_judge_or_default_pick() -> Result<()> {
        let models = priced_models()?;
        for (judge, pick, current) in [(None, "weak", "strong"), (Some(0.0), "strong", "weak")] {
            let recorder = Arc::new(Recorder::default());
            let mut config =
                judge.map_or_else(config, |p_solve| config_with_judge(&recorder, p_solve));
            config.cache_aware = true;
            config.hold_turns = 0;
            let router = Arc::new(StageRouter::new(config)?);
            // A clean tool result gives no signal, so the judge or the default decides.
            let run = |session: &str, agent: Option<&str>| {
                let mut request = turn_request(false);
                let metadata = request.metadata.as_mut().unwrap();
                metadata.session_id = Some(session.into());
                metadata.agent_id = agent.map(Into::into);
                test_drive_with_models(router.clone(), request, models.clone(), recorder.serve())
            };
            assert!(router.tracks_calls(&turn_request(false)));
            // The first request opens the session and has no history to check.
            assert_eq!(run("s", None).await?.0.as_str(), pick);
            // The host reports the agent's calls.
            for call in cache_history(current, pick) {
                router.observe_call(&SessionKey::new("s", None), call).await;
            }
            assert_eq!(run("s", None).await?.0.as_str(), current);
            // Another agent in the same session and another session have no history.
            assert_eq!(run("s", Some("child")).await?.0.as_str(), pick);
            assert_eq!(run("other", None).await?.0.as_str(), pick);
        }
        Ok(())
    }

    /// A failed command makes Stage escalate to `strong` with a handoff note and a
    /// capable hold. If the cost check keeps `weak`, neither should survive.
    #[tokio::test]
    async fn the_note_and_the_hold_follow_the_final_pick() -> Result<()> {
        let (driver, _) = Driver::new("test", Arc::new(priced_models()?));
        let weak_history = || {
            let mut session = switchyard_costs::session::SessionState::new("session-1", vec![]);
            for call in cache_history("weak", "strong") {
                session.append_call(call).unwrap();
            }
            session
        };
        for kept in [false, true] {
            let mut config = config();
            config.cache_aware = true;
            config.confidence_threshold = 0.4;
            config.handoff_notes = Some(HandoffNoteConfig::new("escalated", None, false));
            let route = build_stage_route(config, false)?;
            let mut state = State {
                session: kept.then(weak_history),
                ..State::default()
            };
            let mut request = hard_error_only_request();
            let (pick, _) = route.route(&mut state, &driver, &mut request).await?;
            assert!(!pick.target_locked);
            assert_eq!(pick.target.as_str(), if kept { "weak" } else { "strong" });
            let last = request.llm_request.messages.last();
            let noted = last.and_then(|message| message.text_content("|"));
            assert_eq!(noted.as_deref() == Some("escalated"), !kept, "kept {kept}");
            assert_eq!(state.extra.contains_key("hold_turns"), !kept, "kept {kept}");
            if !kept {
                state.session = Some(weak_history());
                let mut held_request = turn_request(false);
                let (held, _) = route.route(&mut state, &driver, &mut held_request).await?;
                assert!(held.target_locked);
                assert_eq!(held.target.as_str(), "strong");
            }
        }
        Ok(())
    }

    #[test]
    fn validates_stage_router_config() -> Result<()> {
        assert_eq!(StageRouter::new(config())?.name(), STAGE_ROUTER);
        let mut bad = config();
        bad.confidence_threshold = 1.5;
        assert!(StageRouter::new(bad).is_err());

        for limit in [0.99, f64::NAN, f64::INFINITY] {
            let mut c = config();
            c.max_cache_penalty = limit;
            assert!(StageRouter::new(c).is_err(), "{limit}");
        }

        let mut bad_judge = config();
        bad_judge.llm_fallback = Some(LlmFallback {
            target: None,
            config: TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: -0.1,
                    ..LlmCapabilityConfig::default()
                }),
                ..Default::default()
            },
        });
        assert!(StageRouter::new(bad_judge).is_err());

        for (trigger, hash) in [
            (ClassifyTrigger::UserTurn, false),
            (ClassifyTrigger::NewSession, false),
            (ClassifyTrigger::EveryRequest, true),
        ] {
            let mut c = config();
            c.llm_fallback = Some(LlmFallback {
                target: None,
                config: TaskClassifierConfig {
                    classify_trigger: trigger,
                    message_hash_fallback: hash,
                    ..Default::default()
                },
            });
            assert!(StageRouter::new(c).is_err());
        }

        for turns in [-2, -1, 0, i64::from(u32::MAX), i64::from(u32::MAX) + 1] {
            let mut c = config();
            c.hold_turns = turns;
            let res = StageRouter::new(c);
            assert_eq!(
                res.is_ok(),
                (0..=i64::from(u32::MAX)).contains(&turns),
                "turns={turns}"
            );
            if turns == -1 {
                assert!(
                    res.err()
                        .unwrap()
                        .to_string()
                        .contains("use the pinned model directly")
                );
            }
        }
        Ok(())
    }

    /// A clean write selects efficient without ending finite capable holds early.
    fn production_request() -> Request {
        let mut request = turn_request(false);
        if let switchyard_protocol::ContentBlock::ToolCall(call) =
            &mut request.llm_request.messages[1].content[0]
        {
            call.name = "Write".to_string();
        }
        request
    }

    fn handoff_router(threshold: f64) -> Result<Arc<StageRouter>> {
        let mut config = StageRouterConfig::new(PickerMode::CapableFirst, threshold);
        config.capable_system_prompt = Some("Plan".into());
        config.efficient_system_prompt = Some("Execute".into());
        config.handoff_on = Some(HandoffCondition {
            tool: "validate_plan".into(),
            output: "READY".into(),
        });
        StageRouter::new(config).map(Arc::new)
    }

    fn tool_reply(name: &str, id: &str, output: &str, failed: bool) -> Request {
        use switchyard_protocol::ContentBlock;
        let mut request = turn_request(failed);
        let messages = &mut request.llm_request.messages;
        let ContentBlock::ToolCall(call) = &mut messages[1].content[0] else {
            unreachable!()
        };
        call.name = name.into();
        call.id = id.into();
        let ContentBlock::ToolResult(reply) = &mut messages[2].content[0] else {
            unreachable!()
        };
        reply.content = vec![ContentBlock::Text {
            text: output.into(),
        }];
        request
    }

    async fn assert_handoff_target(
        router: &Arc<StageRouter>,
        request: Request,
        model: &str,
    ) -> Result<()> {
        let (driver, _events) = Driver::new(
            "stage_test",
            Arc::new(crate::RuntimeModels::new(runtime_models())),
        );
        let outcome = router.clone().route(driver, request).await?;
        assert_eq!(outcome.selected_model_ids, [ModelId::from(model)]);
        assert!(outcome.candidate_requests.is_empty());
        let prompt = if model == "strong" { "Plan" } else { "Execute" };
        assert_eq!(first_instruction(&outcome), Some(prompt));
        Ok(())
    }

    #[tokio::test]
    async fn handoff_matches_latest_success_and_compaction_checkpoint() -> Result<()> {
        use switchyard_protocol::{ContentBlock, Message, Role};
        let router = handoff_router(0.0)?;
        let ready = tool_reply("validate_plan", "call_1", "READY", false);
        let mut stale = ready.clone();
        stale
            .llm_request
            .messages
            .push(Message::text(Role::User, "READY"));
        let mut parallel = ready.clone();
        let first_call = parallel.llm_request.messages[1].content[0].clone();
        parallel.llm_request.messages[1].content.push(first_call);
        for req in [
            production_request(),
            stale,
            parallel,
            tool_reply("Write", "call_1", "READY", false),
            tool_reply("validate_plan", "other", "READY", false),
            tool_reply("validate_plan", "call_1", "READY", true),
            tool_reply("validate_plan", "call_1", "READY extra", false),
        ] {
            assert_handoff_target(&router, req, "strong").await?;
        }
        assert_handoff_target(&router, ready, "weak").await?;
        assert_handoff_target(&router, turn_request(true), "weak").await?;
        let mut sibling = turn_request(false);
        sibling.metadata.as_mut().unwrap().agent_id = Some("sibling".into());
        assert_handoff_target(&router, sibling, "strong").await?;
        let mut other = turn_request(false);
        other.metadata.as_mut().unwrap().session_id = Some("another".into());
        assert_handoff_target(&router, other, "strong").await?;

        // A split timing header with a trailing checkpoint matches only when is_compaction is true.
        let mut ckpt = tool_reply("validate_plan", "call_1", "READY", false);
        if let ContentBlock::ToolResult(r) = &mut ckpt.llm_request.messages[2].content[0] {
            r.content.insert(
                0,
                ContentBlock::Text {
                    text: "Wall time: 0.013 seconds\nOutput:".into(),
                },
            );
        }
        ckpt.llm_request.messages.push(Message::text(
            Role::User,
            "You are performing a CONTEXT CHECKPOINT COMPACTION.",
        ));
        assert_handoff_target(&handoff_router(0.0)?, ckpt.clone(), "strong").await?;
        ckpt.llm_request.is_compaction = true;
        let fresh = handoff_router(1.0)?;
        assert_handoff_target(&fresh, ckpt, "weak").await?;
        assert_handoff_target(&fresh, turn_request(false), "weak").await
    }

    #[tokio::test]
    async fn compaction_override_can_be_disabled() -> Result<()> {
        for mode in [PickerMode::EfficientFirst, PickerMode::CapableFirst] {
            for enabled in [true, false] {
                let mut config = StageRouterConfig::new(mode, 0.5);
                assert!(config.compaction_override);
                config.compaction_override = enabled;
                config.hold_turns = 0;
                let router = Arc::new(StageRouter::new(config)?);
                let recorder = Arc::new(Recorder::default());
                for mut req in [production_request(), turn_request(true)] {
                    req.llm_request.has_compaction = true;
                    test_drive_with_models(router.clone(), req, runtime_models(), recorder.serve())
                        .await?;
                }
                assert_eq!(
                    routed_targets(&recorder),
                    [if enabled { "strong" } else { "weak" }, "strong"]
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn holds_expire_or_pin_after_switching_in_both_pickers() -> Result<()> {
        for mode in [PickerMode::EfficientFirst, PickerMode::CapableFirst] {
            for capable in [true, false] {
                for (turns, sticky) in [(0, false), (1, false), (2, false), (0, true)] {
                    let mut config = StageRouterConfig::new(mode, 0.5);
                    config.hold_turns = turns;
                    if capable {
                        config.capable_sticky = sticky;
                    } else {
                        config.efficient_sticky = Some(sticky);
                    }
                    let router = Arc::new(StageRouter::new(config)?);
                    let recorder = Arc::new(Recorder::default());
                    let (switch, opposing, held, other) = if capable {
                        (turn_request(true), production_request(), "strong", "weak")
                    } else {
                        (production_request(), turn_request(true), "weak", "strong")
                    };
                    let mut requests = vec![opposing.clone()];
                    if !capable && turns > 0 {
                        requests.extend(std::iter::repeat_n(switch.clone(), turns as usize));
                    }
                    requests.push(switch);
                    requests.extend(std::iter::repeat_n(opposing, 4));
                    for req in requests {
                        test_drive_with_models(
                            router.clone(),
                            req,
                            runtime_models(),
                            recorder.serve(),
                        )
                        .await?;
                    }
                    let mut expected = vec![other];
                    if !capable && turns > 0 {
                        expected.extend(std::iter::repeat_n(other, turns as usize));
                    }
                    expected.push(held);
                    expected.extend((0..4).map(|i| if sticky || i < turns { held } else { other }));
                    assert_eq!(
                        routed_targets(&recorder),
                        expected,
                        "{mode:?} capable={capable} turns={turns} sticky={sticky}"
                    );
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn pins_survive_signals_and_remain_isolated() -> Result<()> {
        for mode in [PickerMode::EfficientFirst, PickerMode::CapableFirst] {
            for capable in [true, false] {
                let mut config = StageRouterConfig::new(mode, 0.5);
                config.hold_turns = 0;
                config.capable_sticky = capable;
                config.efficient_sticky = Some(!capable);
                let router = Arc::new(StageRouter::new(config)?);
                let recorder = Arc::new(Recorder::default());
                let (initial, switch, held, other) = if capable {
                    (production_request(), turn_request(true), "strong", "weak")
                } else {
                    (turn_request(true), production_request(), "weak", "strong")
                };
                let mut no_signals = turn_request(false);
                no_signals.llm_request.messages.truncate(1);
                let mut passing = turn_request(false);
                if let switchyard_protocol::ContentBlock::ToolResult(r) =
                    &mut passing.llm_request.messages[2].content[0]
                {
                    r.content = vec![switchyard_protocol::ContentBlock::Text {
                        text: "test result: ok. 1 passed; 0 failed".into(),
                    }];
                }
                let mut child = initial.clone();
                child.metadata.as_mut().unwrap().agent_id = Some("child".into());
                let mut other_session = initial.clone();
                other_session.metadata.as_mut().unwrap().session_id = Some("other".into());
                let mut final_req = initial.clone();
                final_req.metadata.as_mut().unwrap().session_final = Some(true);
                for req in [
                    initial.clone(),
                    switch,
                    no_signals,
                    passing,
                    initial.clone(),
                    child,
                    other_session,
                    final_req,
                    initial,
                ] {
                    test_drive_with_models(router.clone(), req, runtime_models(), recorder.serve())
                        .await?;
                }
                assert_eq!(
                    routed_targets(&recorder),
                    [other, held, held, held, held, other, other, held, other]
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn judge_switches_arm_pins_and_held_turns_skip_the_judge() -> Result<()> {
        for capable in [true, false] {
            let recorder = Arc::new(Recorder::default());
            let mut config = config_with_judge(&recorder, if capable { 1.0 } else { 0.0 });
            config.hold_turns = 0;
            config.capable_sticky = capable;
            config.efficient_sticky = Some(!capable);
            let router = Arc::new(StageRouter::new(config)?);
            let scores = if capable {
                [1.0, 0.0, 1.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            for p_solve in scores {
                *recorder.judge_p_solve.lock() = p_solve;
                test_drive_with_models(
                    router.clone(),
                    turn_request(false),
                    runtime_models(),
                    recorder.serve(),
                )
                .await?;
            }
            assert_eq!(
                routed_targets(&recorder),
                if capable {
                    ["weak", "strong", "strong"]
                } else {
                    ["strong", "weak", "weak"]
                }
            );
            assert_eq!(recorder.judge_calls(), 2);
        }
        Ok(())
    }

    const ESCALATION: &str = "the previous model was stalling; pick up the diagnosis";

    fn config_with_judge(recorder: &Arc<Recorder>, p_solve: f64) -> StageRouterConfig {
        *recorder.judge_p_solve.lock() = p_solve;
        let mut c = config();
        c.llm_fallback = Some(LlmFallback {
            target: None,
            config: TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.5,
                    ..LlmCapabilityConfig::default()
                }),
                recent_turn_window: Some(3),
                ..Default::default()
            },
        });
        c
    }

    /// Stands in for a decider ahead of stage: sets the override once, clears it
    /// once, and leaves the turns between alone.
    #[derive(Default)]
    struct TierDecider {
        requests: Mutex<u32>,
    }

    #[async_trait]
    impl Processor for TierDecider {
        async fn process(&self, state: &mut State, event: Event<'_>) -> Result<()> {
            if matches!(event, Event::Request { .. }) {
                let mut requests = self.requests.lock();
                *requests += 1;
                match *requests {
                    1 => set_fall_open(state, Tier::Efficient),
                    4 => clear_fall_open(state),
                    _ => {}
                }
            }
            Ok(())
        }
    }

    #[tokio::test]
    async fn an_override_replaces_the_picker_default_and_leaves_the_signals_alone() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        // The picker would fall open to "strong"; the override says "weak".
        let config = StageRouterConfig::new(PickerMode::CapableFirst, 0.5);
        let route: Arc<dyn Algorithm> = Arc::new(
            build_stage_route(config, false)?.with_processor(Arc::new(TierDecider::default())),
        );

        for failed in [false, false, true, false] {
            test_drive_with_models(
                route.clone(),
                turn_request(failed),
                runtime_models(),
                recorder.serve(),
            )
            .await?;
        }
        assert_eq!(
            routed_targets(&recorder),
            ["weak", "weak", "strong", "strong"]
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_signal_driven_escalation_hands_the_note_to_the_model() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let mut cfg = config();
        cfg.handoff_notes = Some(HandoffNoteConfig::new(ESCALATION, None, true));
        let router = Arc::new(StageRouter::new(cfg)?);
        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        test_drive_with_models(
            router,
            turn_request(true),
            runtime_models_for("runtime-strong", "runtime-weak"),
            recorder.serve(),
        )
        .await?;
        let calls = recorder.routed();
        assert_eq!(
            (calls[0].target.as_str(), calls[1].target.as_str()),
            ("weak", "runtime-strong")
        );
        assert!(!calls[0].messages.iter().any(|t| t.contains(ESCALATION)));
        assert!(
            calls[1]
                .messages
                .last()
                .is_some_and(|t| t.ends_with(ESCALATION))
        );
        Ok(())
    }

    #[tokio::test]
    async fn judge_decides_undecided_turns_per_turn_and_falls_open_on_error() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = Arc::new(StageRouter::new(config_with_judge(&recorder, 0.1))?);
        for (p_solve, expected) in [(0.1, "strong"), (0.9, "weak")] {
            *recorder.judge_p_solve.lock() = p_solve;
            let (selected, _) = test_drive_with_models(
                router.clone(),
                turn_request(false),
                runtime_models(),
                recorder.serve(),
            )
            .await?;
            assert_eq!(selected, expected);
        }
        let fresh = |p| StageRouter::new(config_with_judge(&recorder, p)).map(Arc::new);
        let (selected, _) = test_drive_with_models(
            fresh(42.0)?,
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        assert_eq!((selected.as_str(), recorder.judge_calls()), ("weak", 3));
        let judged = recorder
            .calls
            .lock()
            .iter()
            .find(|c| c.target == JUDGE)
            .unwrap()
            .messages
            .join("|");
        assert!(judged.contains("fix the build"));

        // Decisive signals skip the judge.
        let (selected, _) = test_drive_with_models(
            fresh(0.9)?,
            turn_request(true),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        assert_eq!((selected.as_str(), recorder.judge_calls()), ("strong", 3));
        Ok(())
    }

    fn target_pool(names: &[&str]) -> TargetPool {
        TargetPool::new(names.iter().map(|n| ModelId::from(*n)).collect(), vec![])
            .expect("valid pool")
    }

    fn pool_models_for(names: &[&str]) -> HashMap<Category, Vec<ModelId>> {
        let mut map = HashMap::from([
            (Category::Judge, vec![ModelId::from(JUDGE)]),
            (Category::Efficient, vec![ModelId::from(names[0])]),
            (
                Category::Capable,
                vec![ModelId::from(*names.last().unwrap())],
            ),
            (
                Category::Any,
                names.iter().map(|n| ModelId::from(*n)).collect(),
            ),
        ]);
        for (i, name) in names.iter().enumerate() {
            map.insert(
                Category::Named(format!("target_{i}").into()),
                vec![ModelId::from(*name)],
            );
        }
        map
    }

    fn categorical_config(count: usize) -> CustomClassifierConfig {
        let labels: Vec<_> = (0..count).map(|i| format!("target_{i}")).collect();
        CustomClassifierConfig::new(
            "Choose a target.",
            serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {"target": {"type": "string", "enum": labels}},
                "required": ["target"]
            }),
            crate::CustomClassifierPolicy::target_selector("/target"),
        )
    }

    fn first_instruction(outcome: &crate::RoutingOutcome) -> Option<&str> {
        outcome
            .request
            .llm_request
            .instructions
            .first()?
            .content
            .first()
            .and_then(|b| match b {
                switchyard_protocol::ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
    }

    fn hard_error_only_request() -> Request {
        let mut request = turn_request(true);
        if let switchyard_protocol::ContentBlock::ToolResult(r) =
            &mut request.llm_request.messages[2].content[0]
        {
            r.content = vec![switchyard_protocol::ContentBlock::Text {
                text: "command failed with exit code 1".into(),
            }];
        }
        request
    }

    #[tokio::test]
    async fn three_target_pool_routes_intermediate_overrides_holds_and_prompts() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        cfg.pool = Some(target_pool(&["weak", "middle", "strong"]));
        cfg.hold_turns = 2;
        cfg.capable_system_prompt = Some("CAPABLE PROMPT".into());
        cfg.efficient_system_prompt = Some("EFFICIENT PROMPT".into());
        let router = Arc::new(StageRouter::new(cfg)?);
        let models = pool_models_for(&["weak", "middle", "strong"]);
        for (req, expected_target, expected_prompt) in [
            (turn_request(false), "middle", None),
            (turn_request(true), "strong", Some("CAPABLE PROMPT")),
            (turn_request(false), "strong", Some("CAPABLE PROMPT")),
            (turn_request(false), "strong", Some("CAPABLE PROMPT")),
            (turn_request(false), "middle", None),
            (production_request(), "middle", None),
            (turn_request(true), "strong", Some("CAPABLE PROMPT")),
        ] {
            let outcome = crate::core::testing::test_drive_with_state(
                router.clone(),
                req,
                models.clone(),
                State::default(),
                recorder.serve(),
            )
            .await?;
            assert_eq!(
                (
                    outcome.selected_model_id()?.as_str(),
                    first_instruction(&outcome)
                ),
                (expected_target, expected_prompt)
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn categorical_fallback_normalizes_endpoints_and_keeps_intermediate_category_none()
    -> Result<()> {
        let models = pool_models_for(&["weak", "middle", "strong"]);
        for (choice, expected_target, expected_prompt) in [
            ("target_0", "weak", Some("EFFICIENT PROMPT")),
            ("target_1", "middle", None),
            ("target_2", "strong", Some("CAPABLE PROMPT")),
        ] {
            let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 1.0);
            cfg.pool = Some(target_pool(&["weak", "middle", "strong"]));
            cfg.hold_turns = 0;
            cfg.capable_system_prompt = Some("CAPABLE PROMPT".into());
            cfg.efficient_system_prompt = Some("EFFICIENT PROMPT".into());
            cfg.categorical_fallback = Some(CategoricalFallback {
                target: Some(ModelId::from(JUDGE)),
                config: categorical_config(3),
                fail_open: false,
            });
            let router = Arc::new(StageRouter::new(cfg)?);
            let serve = move |target: ModelId, _| async move {
                let text = if target == JUDGE {
                    format!(r#"{{"target":"{choice}"}}"#)
                } else {
                    target.to_string()
                };
                Ok(crate::core::testing::reply(text))
            };
            let outcome = crate::core::testing::test_drive_with_state(
                router,
                turn_request(false),
                models.clone(),
                State::default(),
                serve,
            )
            .await?;
            assert_eq!(
                (
                    outcome.selected_model_id()?.as_str(),
                    first_instruction(&outcome)
                ),
                (expected_target, expected_prompt)
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn pool_endpoints_must_match_runtime_tier_targets() -> Result<()> {
        let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        cfg.pool = Some(target_pool(&["weak", "middle", "strong"]));
        let router = Arc::new(StageRouter::new(cfg)?);
        let mut models = pool_models_for(&["weak", "middle", "strong"]);
        models.insert(Category::Efficient, vec![ModelId::from("strong")]);
        models.insert(Category::Capable, vec![ModelId::from("weak")]);
        let err = test_drive_with_models(
            router,
            turn_request(false),
            models,
            Arc::new(Recorder::default()).serve(),
        )
        .await
        .err()
        .expect("mismatched pool endpoints must fail");
        assert!(err.to_string().contains("pool endpoints must match"));
        Ok(())
    }

    #[test]
    fn rejects_invalid_pool_and_fallback_combinations() {
        fn check(mutate: impl FnOnce(&mut StageRouterConfig), expected: &str) {
            let mut cfg = config();
            mutate(&mut cfg);
            let err = StageRouter::new(cfg)
                .err()
                .expect("should fail")
                .to_string();
            assert!(err.contains(expected), "expected {expected:?} in {err}");
        }
        let cat = |config| {
            Some(CategoricalFallback {
                target: None,
                config,
                fail_open: true,
            })
        };
        let p3 = || Some(target_pool(&["weak", "middle", "strong"]));
        let mut retention = categorical_config(3);
        retention.classify_trigger = ClassifyTrigger::UserTurn;
        check(
            |c| {
                c.pool = p3();
                c.tier_targets = Some([ModelId::from("strong"), ModelId::from("weak")]);
            },
            "tier target overrides cannot be combined with a target pool",
        );
        check(
            |c| {
                c.llm_fallback = Some(LlmFallback {
                    target: None,
                    config: TaskClassifierConfig::default(),
                });
                c.categorical_fallback = cat(categorical_config(3));
            },
            "configure only one stage fallback judge",
        );
        check(
            |c| {
                c.categorical_fallback = cat(categorical_config(3));
            },
            "more than 2 targets",
        );
        check(
            |c| {
                c.pool = Some(target_pool(&["weak", "strong"]));
                c.categorical_fallback = cat(categorical_config(3));
            },
            "more than 2 targets",
        );
        check(
            |c| {
                c.pool = p3();
                c.llm_fallback = Some(LlmFallback {
                    target: None,
                    config: TaskClassifierConfig::default(),
                });
            },
            "at most 2 pool targets",
        );
        check(
            |c| {
                c.pool = p3();
                c.categorical_fallback = cat(retention);
            },
            "have no effect on the stage fallback judge",
        );
        check(
            |c| {
                c.pool = p3();
                c.categorical_fallback = cat(CustomClassifierConfig::new(
                    "   ",
                    serde_json::json!({"type": "object"}),
                    crate::CustomClassifierPolicy::target_selector("/target"),
                ));
            },
            "classifier prompt must not be empty",
        );
        check(
            |c| {
                c.pool = p3();
                c.categorical_fallback = cat(CustomClassifierConfig::new(
                    "pick",
                    serde_json::json!({"json_schema": {}}),
                    crate::CustomClassifierPolicy::target_selector("/target"),
                ));
            },
            "inner JSON Schema",
        );
        check(
            |c| {
                c.pool = p3();
                c.categorical_fallback = cat(CustomClassifierConfig::new(
                    "pick",
                    serde_json::json!({"type": "object"}),
                    crate::CustomClassifierPolicy::target_selector("no-slash"),
                ));
            },
            "valid JSON Pointer",
        );
    }

    #[tokio::test]
    async fn four_target_pool_adjacent_fallback_and_no_signal_endpoints() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let mut no_signals = turn_request(false);
        no_signals.llm_request.messages.truncate(1);
        let models = pool_models_for(&["luna", "terra", "sol", "astra"]);
        for (mode, opening, hard_err, neutral) in [
            (
                PickerMode::EfficientFirst,
                ("luna", Some("EFFICIENT PROMPT")),
                ("sol", None),
                ("terra", None),
            ),
            (
                PickerMode::CapableFirst,
                ("astra", Some("CAPABLE PROMPT")),
                ("astra", Some("CAPABLE PROMPT")),
                ("sol", None),
            ),
        ] {
            let mut cfg = StageRouterConfig::new(mode, 0.5);
            cfg.pool = Some(target_pool(&["luna", "terra", "sol", "astra"]));
            cfg.hold_turns = 0;
            cfg.efficient_sticky = Some(true);
            cfg.capable_system_prompt = Some("CAPABLE PROMPT".into());
            cfg.efficient_system_prompt = Some("EFFICIENT PROMPT".into());
            let router = Arc::new(StageRouter::new(cfg)?);
            let mut state = State::default();
            for (mut req, (expected_target, expected_prompt)) in [
                (no_signals.clone(), opening),
                (hard_error_only_request(), hard_err),
                (turn_request(false), neutral),
            ] {
                if let Some(m) = req.metadata.as_mut() {
                    m.session_id = None;
                }
                let outcome = crate::core::testing::test_drive_with_state(
                    router.clone(),
                    req,
                    models.clone(),
                    state,
                    recorder.serve(),
                )
                .await?;
                assert_eq!(
                    (
                        outcome.selected_model_id()?.as_str(),
                        first_instruction(&outcome)
                    ),
                    (expected_target, expected_prompt),
                    "{mode:?}"
                );
                state = outcome.state;
            }
            assert_eq!(
                state.extra.get("stage_previous_tier"),
                Some(&crate::StateValue::String(format!("pool:{}", neutral.0)))
            );
            assert!(!state.extra.contains_key("hold_turns"));
        }
        Ok(())
    }

    #[tokio::test]
    async fn categorical_judge_precedes_adjacent_fallback_and_fails_open_to_adjacent() -> Result<()>
    {
        let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        cfg.pool = Some(target_pool(&["luna", "terra", "sol", "astra"]));
        cfg.hold_turns = 0;
        cfg.categorical_fallback = Some(CategoricalFallback {
            target: Some(ModelId::from(JUDGE)),
            config: categorical_config(4),
            fail_open: true,
        });
        let router = Arc::new(StageRouter::new(cfg)?);
        let models = pool_models_for(&["luna", "terra", "sol", "astra"]);
        for (judge_reply, expected) in
            [(r#"{"target":"target_3"}"#, "astra"), ("not json", "terra")]
        {
            let serve = move |target: ModelId, _| async move {
                Ok(crate::core::testing::reply(if target == JUDGE {
                    judge_reply.into()
                } else {
                    target.to_string()
                }))
            };
            let (selected, _) =
                test_drive_with_models(router.clone(), turn_request(false), models.clone(), serve)
                    .await?;
            assert_eq!(selected.as_str(), expected);
        }
        Ok(())
    }
}
