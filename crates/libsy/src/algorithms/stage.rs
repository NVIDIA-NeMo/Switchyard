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
    affinity_router,
};
use super::util::affinity::{AffinityRouter, ClassifyTrigger, has_new_user_turn};
use super::util::cache_aware::CacheAware;
use super::util::stage::{
    DecisionSource, HandoffNoteConfig, PickerMode, StageClassifier, Tier, fall_open_tier,
    record_routing_decision, score_signal,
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

/// Latches a judge win into affinity, and nothing else.
///
/// Affinity's processor role latches every decision it is replayed, and the
/// cascade's post-decision replay does not say who won, so registering
/// affinity as a processor here would pin signal and fall-open wins too. The
/// judge wrapper replays its own win through the same processor logic, which
/// leaves the standalone and subagent routes' latch-everything behavior
/// untouched.
struct JudgeVerdictLatch {
    inner: Arc<dyn Classifier>,
    affinity: Arc<AffinityRouter>,
}

#[async_trait]
impl Classifier for JudgeVerdictLatch {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let (classification, served) = self.inner.score(state, request, driver).await?;
        if let Some(winner) = classification.argmax(false)? {
            self.affinity
                .process(
                    state,
                    Event::Decision {
                        request,
                        selected_model_id: &winner.target,
                        category: winner.category.clone(),
                        driver,
                    },
                )
                .await?;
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
    /// Judge configuration. `recent_turn_window` is worth setting to this router's
    /// `recent_window` so the judge reads the same span the signal scorer scored.
    /// `classify_trigger` and `message_hash_fallback` apply here: a retaining
    /// trigger keeps the judge's verdict for the rest of the user turn or the
    /// session, so a later undecided turn reuses it instead of calling the
    /// judge again.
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
    /// Escalate on context compaction. Enabled by default.
    pub compaction_override: bool,
    /// Requests to keep on the selected tier after switching to it. `0`
    /// disables the hold.
    pub hold_turns: i64,
    /// Pin the capable tier after switching to it until the session resets.
    pub capable_sticky: bool,
    /// Pin the efficient tier after switching to it until the session resets.
    /// `None` defaults to `true` under composite's capable-first profile,
    /// otherwise `false`.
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
}

impl StageRouter {
    /// Routes between the runtime `capable` and `efficient` models. The judge,
    /// when configured, is called through the runtime `judge` model.
    ///
    /// Errors if either threshold in `config` is outside `[0.0, 1.0]`, or if
    /// `hold_turns` is outside `0..=u32::MAX`. A fallback judge configured
    /// with a retaining `classify_trigger` keeps its verdict for the rest of
    /// the user turn or the session.
    pub fn new(config: StageRouterConfig) -> Result<Self> {
        Ok(Self {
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
        self.route.execute(driver, request).await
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

/// Wires the cascade the wrapper drives. Exposed so a composition above can
/// stack a prelude onto it.
pub(crate) fn build_stage_route(
    config: StageRouterConfig,
    reset_on_user_turn: bool,
) -> Result<FallThrough> {
    if config.pool.is_some() && config.tier_targets.is_some() {
        return Err(LibsyError::AlgorithmError {
            message: "tier target overrides cannot be combined with a target pool".to_string(),
        });
    }
    if config.llm_fallback.is_some() && config.categorical_fallback.is_some() {
        return Err(LibsyError::AlgorithmError {
            message: "configure only one stage fallback judge".to_string(),
        });
    }
    if config.categorical_fallback.is_some()
        && !config
            .pool
            .as_ref()
            .is_some_and(|pool| pool.target_count() > 2)
    {
        return Err(LibsyError::AlgorithmError {
            message: "categorical stage fallback requires a target pool with more than 2 targets"
                .to_string(),
        });
    }
    if let Some(pool) = &config.pool
        && pool.target_count() > 2
        && config.llm_fallback.is_some()
    {
        return Err(LibsyError::AlgorithmError {
            message: format!(
                "binary stage fallback supports at most 2 pool targets, but {} are configured; use a categorical fallback",
                pool.target_count()
            ),
        });
    }
    if let Some(fallback) = &config.categorical_fallback {
        reject_fallback_retention(
            fallback.config.classify_trigger,
            fallback.config.message_hash_fallback,
        )?;
    }
    for (name, threshold) in [
        ("confidence_threshold", config.confidence_threshold),
        ("capable_first_threshold", config.capable_first_threshold),
    ] {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(LibsyError::AlgorithmError {
                message: format!("{name} must be between 0 and 1, got {threshold}"),
            });
        }
    }
    if !config.max_cache_penalty.is_finite() || config.max_cache_penalty < 1.0 {
        return Err(LibsyError::AlgorithmError {
            message: format!(
                "max_cache_penalty must be a finite number, 1 or greater, got {}",
                config.max_cache_penalty
            ),
        });
    }
    config.tool_semantics.validate()?;
    if !(0..=i64::from(u32::MAX)).contains(&config.hold_turns) {
        let message = if config.hold_turns == -1 {
            "hold_turns = -1 is rejected; use capable_sticky or efficient_sticky, or use the pinned model directly instead".to_string()
        } else {
            format!(
                "hold_turns must be between 0 and {}, got {}",
                u32::MAX,
                config.hold_turns
            )
        };
        return Err(LibsyError::AlgorithmError { message });
    }
    let default_tier = config.mode.default_tier();
    let fall_open = FallOpen {
        default_tier,
        pool: config.pool.clone(),
    };

    let mut classifier = StageClassifier::new(config.mode, config.confidence_threshold)
        .with_capable_first_threshold(config.capable_first_threshold)
        .with_compaction_override(config.compaction_override)
        .with_hold_turns(config.hold_turns)
        .with_capable_sticky(config.capable_sticky)
        .with_efficient_sticky(config.efficient_sticky.unwrap_or(false));
    classifier.reset_on_user_turn = reset_on_user_turn;
    if config.cache_aware {
        classifier.cache_aware = Some(CacheAware::new(config.max_cache_penalty)?);
    }
    classifier.tier_targets = config.tier_targets;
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
    if let Some(fallback) = config.llm_fallback {
        // A retaining trigger keeps the judge's verdict, so the cascade needs
        // the affinity component the standalone route builds for itself. The
        // classifier sits ahead of the judge so a retained verdict
        // short-circuits the judge call, but affinity is never a processor
        // here: the post-decision replay would latch signal and fall-open
        // wins too. The judge wrapper below latches only the judge's win.
        let trigger = fallback.config.classify_trigger;
        let hash_fallback = fallback.config.message_hash_fallback;
        let judge = Arc::new(SourceStamp {
            inner: Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Capability {
                config: fallback.config,
            })?),
            source: DecisionSource::LlmClassifier,
            judge: fallback.target,
            skip_user_turn: reset_on_user_turn,
            pool: config.pool,
        });
        let judge: Arc<dyn Classifier> = match affinity_router(trigger, hash_fallback) {
            Some(affinity) => {
                router = router.with_classifier(affinity.clone());
                Arc::new(JudgeVerdictLatch {
                    inner: judge,
                    affinity,
                })
            }
            None => judge,
        };
        router = router.with_classifier(judge);
    } else if let Some(fallback) = config.categorical_fallback {
        router = router.with_classifier(Arc::new(SourceStamp {
            inner: LlmTaskClassifier::custom_classifier(
                &fallback.config,
                fallback.fail_open,
                !fallback.fail_open,
            )?,
            source: DecisionSource::LlmClassifier,
            judge: fallback.target,
            skip_user_turn: reset_on_user_turn,
            pool: config.pool,
        }));
    }
    // Nothing behind this, so no turn is left unrouted.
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
    use switchyard_protocol::{Category, Message, ModelId, Role};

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
    async fn a_deciding_classifier_is_credited_with_the_turn() -> Result<()> {
        assert_eq!(
            stamped(Arc::new(Fixed("strong"))).await?.as_deref(),
            Some("llm-classifier")
        );
        Ok(())
    }

    #[tokio::test]
    async fn an_abstaining_classifier_claims_nothing() -> Result<()> {
        // It passed the turn on, so the next classifier is the one that decided.
        assert_eq!(stamped(Arc::new(Abstains)).await?, None);
        Ok(())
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
            switchyard_costs::session::SessionCall::new(switchyard_observability::ObservedCall {
                outcome: switchyard_observability::ModelCallObservation {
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
            let mut request = turn_request(true);
            // A scored failure can be reconsidered. The critical failure in
            // turn_request(true) would trigger a forced override.
            let switchyard_protocol::ContentBlock::ToolResult(result) =
                &mut request.llm_request.messages[2].content[0]
            else {
                panic!("expected a tool result");
            };
            result.content = vec![switchyard_protocol::ContentBlock::Text {
                text: "command failed with exit code 1".into(),
            }];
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
    fn rejects_an_out_of_range_confidence_threshold() {
        let mut config = config();
        config.confidence_threshold = 1.5;
        assert!(matches!(
            StageRouter::new(config),
            Err(LibsyError::AlgorithmError { .. })
        ));
    }

    #[test]
    fn rejects_an_invalid_cache_penalty_limit() {
        for limit in [0.99, f64::NAN, f64::INFINITY] {
            let mut config = config();
            config.max_cache_penalty = limit;
            assert!(
                matches!(
                    StageRouter::new(config),
                    Err(LibsyError::AlgorithmError { .. })
                ),
                "{limit}"
            );
        }
    }

    #[test]
    fn rejects_an_out_of_range_judge_threshold() {
        let mut config = config();
        config.llm_fallback = Some(LlmFallback {
            target: None,
            config: TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: -0.1,
                    ..LlmCapabilityConfig::default()
                }),
                ..Default::default()
            },
        });
        assert!(matches!(
            StageRouter::new(config),
            Err(LibsyError::AlgorithmError { .. })
        ));
    }

    #[test]
    fn builds() -> Result<()> {
        let router = StageRouter::new(config())?;
        assert_eq!(router.name(), STAGE_ROUTER);
        Ok(())
    }

    #[test]
    fn hold_turns_rejects_negative_and_overflowing_counts() {
        for turns in [-2, -1, 0, 1, i64::from(u32::MAX), i64::from(u32::MAX) + 1] {
            let mut config = config();
            config.hold_turns = turns;
            let expected = (0..=i64::from(u32::MAX)).contains(&turns);
            let result = StageRouter::new(config);
            assert_eq!(result.is_ok(), expected, "turns={turns}");
            if turns == -1 {
                let err = result.err().unwrap().to_string();
                assert!(err.contains("use the pinned model directly"), "{err}");
            }
        }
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

    /// Disabling compaction escalation preserves normal signals in both pickers.
    #[tokio::test]
    async fn compaction_override_can_be_disabled() -> Result<()> {
        for mode in [PickerMode::EfficientFirst, PickerMode::CapableFirst] {
            for enabled in [true, false] {
                let mut config = StageRouterConfig::new(mode, 0.5);
                assert!(config.compaction_override);
                config.compaction_override = enabled;
                config.hold_turns = 0;
                let router = recording_router(config)?;
                let recorder = Arc::new(Recorder::default());
                for mut request in [production_request(), turn_request(true)] {
                    request.llm_request.has_compaction = true;
                    test_drive_with_models(
                        router.clone(),
                        request,
                        runtime_models(),
                        recorder.serve(),
                    )
                    .await?;
                }
                let actual: Vec<_> = recorder
                    .routed()
                    .into_iter()
                    .map(|call| call.target)
                    .collect();
                assert_eq!(actual, [if enabled { "strong" } else { "weak" }, "strong"]);
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn standalone_pickers_default_to_no_efficient_hold() -> Result<()> {
        for mode in [PickerMode::EfficientFirst, PickerMode::CapableFirst] {
            let mut config = StageRouterConfig::new(mode, 0.5);
            config.hold_turns = 0;
            let router = recording_router(config)?;
            let recorder = Arc::new(Recorder::default());
            for request in [turn_request(true), production_request(), turn_request(true)] {
                test_drive_with_models(router.clone(), request, runtime_models(), recorder.serve())
                    .await?;
            }
            let actual: Vec<_> = recorder
                .routed()
                .into_iter()
                .map(|call| call.target)
                .collect();
            assert_eq!(actual, ["strong", "weak", "strong"]);
        }
        Ok(())
    }

    /// Both pickers honor finite holds and sticky pins; the switch request is
    /// not one of the held turns.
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
                    let router = recording_router(config)?;
                    let recorder = Arc::new(Recorder::default());
                    let (switch, opposing, held_target, other_target) = if capable {
                        (turn_request(true), production_request(), "strong", "weak")
                    } else {
                        (production_request(), turn_request(true), "weak", "strong")
                    };
                    let mut requests = vec![opposing.clone()];
                    // When testing efficient holds, the initial critical error
                    // arms a finite capable hold of `turns`, so drain it first.
                    if !capable && turns > 0 {
                        requests.extend(std::iter::repeat_n(switch.clone(), turns as usize));
                    }
                    requests.push(switch);
                    requests.extend(std::iter::repeat_n(opposing, 4));
                    for request in requests {
                        test_drive_with_models(
                            router.clone(),
                            request,
                            runtime_models(),
                            recorder.serve(),
                        )
                        .await?;
                    }
                    let actual: Vec<_> = recorder
                        .routed()
                        .into_iter()
                        .map(|call| call.target)
                        .collect();
                    let mut expected = vec![other_target];
                    if !capable && turns > 0 {
                        expected.extend(std::iter::repeat_n(other_target, turns as usize));
                    }
                    expected.push(held_target);
                    expected.extend((0..4).map(|i| {
                        if sticky || i < turns {
                            held_target
                        } else {
                            other_target
                        }
                    }));
                    assert_eq!(
                        actual, expected,
                        "{mode:?}, capable={capable}, turns={turns}, sticky={sticky}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Initial selection does not pin. Once switched, sticky pins survive
    /// missing signals, passing tests, and critical errors, and remain scoped
    /// to one session/agent.
    #[tokio::test]
    async fn pins_survive_signals_and_remain_isolated() -> Result<()> {
        for mode in [PickerMode::EfficientFirst, PickerMode::CapableFirst] {
            for capable in [true, false] {
                let mut config = StageRouterConfig::new(mode, 0.5);
                config.hold_turns = 0;
                config.capable_sticky = capable;
                config.efficient_sticky = Some(!capable);
                let router = recording_router(config)?;
                let recorder = Arc::new(Recorder::default());
                let (initial, switch, held, other) = if capable {
                    (production_request(), turn_request(true), "strong", "weak")
                } else {
                    (turn_request(true), production_request(), "weak", "strong")
                };
                let mut no_signals = turn_request(false);
                no_signals.llm_request.messages.truncate(1);
                let mut passing = turn_request(false);
                if let switchyard_protocol::ContentBlock::ToolResult(result) =
                    &mut passing.llm_request.messages[2].content[0]
                {
                    result.content = vec![switchyard_protocol::ContentBlock::Text {
                        text: "test result: ok. 1 passed; 0 failed".into(),
                    }];
                }
                let mut child = initial.clone();
                child.metadata.as_mut().unwrap().agent_id = Some("child".into());
                let mut other_session = initial.clone();
                other_session.metadata.as_mut().unwrap().session_id = Some("other".into());
                let mut final_request = initial.clone();
                final_request.metadata.as_mut().unwrap().session_final = Some(true);
                let requests = [
                    initial.clone(),
                    switch,
                    no_signals,
                    passing,
                    initial.clone(),
                    child,
                    other_session,
                    final_request,
                    initial,
                ];
                for request in requests {
                    test_drive_with_models(
                        router.clone(),
                        request,
                        runtime_models(),
                        recorder.serve(),
                    )
                    .await?;
                }
                let actual: Vec<_> = recorder
                    .routed()
                    .into_iter()
                    .map(|call| call.target)
                    .collect();
                assert_eq!(
                    actual,
                    [other, held, held, held, held, other, other, held, other]
                );
            }
        }
        Ok(())
    }

    /// Judge-driven switches must arm sticky pins and held turns must skip the judge.
    #[tokio::test]
    async fn judge_switches_arm_pins_and_held_turns_skip_the_judge() -> Result<()> {
        for capable in [true, false] {
            let recorder = Arc::new(Recorder::default());
            let mut config = config_with_judge(&recorder, if capable { 1.0 } else { 0.0 });
            config.hold_turns = 0;
            config.capable_sticky = capable;
            config.efficient_sticky = Some(!capable);
            let router = recording_router(config)?;
            for p_solve in [
                if capable { 1.0 } else { 0.0 },
                if capable { 0.0 } else { 1.0 },
                if capable { 1.0 } else { 0.0 },
            ] {
                *recorder.judge_p_solve.lock() = p_solve;
                test_drive_with_models(
                    router.clone(),
                    turn_request(false),
                    runtime_models(),
                    recorder.serve(),
                )
                .await?;
            }
            let actual: Vec<_> = recorder
                .routed()
                .into_iter()
                .map(|call| call.target)
                .collect();
            assert_eq!(
                actual,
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

    // ── routing integration tests ────────────────────────────────────────────

    const ESCALATION: &str = "the previous model was stalling; pick up the diagnosis";
    fn recording_router(config: StageRouterConfig) -> Result<Arc<StageRouter>> {
        Ok(Arc::new(StageRouter::new(config)?))
    }

    fn config_with_notes() -> StageRouterConfig {
        let mut c = config();
        c.handoff_notes = Some(HandoffNoteConfig::new(ESCALATION, None, true));
        c
    }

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

        let models = runtime_models();
        for is_turn_failed in [false, false, true, false] {
            test_drive_with_models(
                route.clone(),
                turn_request(is_turn_failed),
                models.clone(),
                recorder.serve(),
            )
            .await?;
        }

        let routed = recorder.routed();
        assert_eq!(
            routed[0].target, "weak",
            "an undecided turn takes the override"
        );
        assert_eq!(
            routed[1].target, "weak",
            "which outlives the turn that set it"
        );
        assert_eq!(
            routed[2].target, "strong",
            "a critical failure still reaches the signals"
        );
        assert_eq!(
            routed[3].target, "strong",
            "clearing restores the picker default"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_signal_driven_escalation_hands_the_note_to_the_model() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = recording_router(config_with_notes())?;

        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        test_drive_with_models(
            router.clone(),
            turn_request(true),
            runtime_models_for("runtime-strong", "runtime-weak"),
            recorder.serve(),
        )
        .await?;

        let calls = recorder.routed();
        assert_eq!(calls[0].target, "weak");
        assert_eq!(calls[1].target, "runtime-strong");
        assert!(
            !calls[0].messages.iter().any(|t| t.contains(ESCALATION)),
            "steady-state turn should carry no note: {:?}",
            calls[0].messages
        );
        assert!(
            calls[1]
                .messages
                .last()
                .is_some_and(|t| t.ends_with(ESCALATION)),
            "escalating turn should carry the note last: {:?}",
            calls[1].messages
        );
        Ok(())
    }

    #[tokio::test]
    async fn the_judge_decides_a_turn_the_signals_leave_undecided() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = recording_router(config_with_judge(&recorder, 0.1))?;

        let (selected_model, _) = test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        let calls = recorder.calls.lock();
        assert!(
            calls.iter().any(|call| call.target == JUDGE),
            "the judge should be recorded as a routing side call"
        );
        assert!(
            calls.iter().any(|call| call.target == "strong"),
            "the selected target should be recorded as an answer call"
        );
        drop(calls);
        assert_eq!(selected_model, "strong");
        Ok(())
    }

    #[tokio::test]
    async fn a_decisive_signal_never_reaches_the_judge() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = recording_router(config_with_judge(&recorder, 0.9))?;

        test_drive_with_models(
            router.clone(),
            turn_request(true),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        assert!(
            !recorder.calls.lock().iter().any(|c| c.target == JUDGE),
            "a resolved turn should not pay for a judge call"
        );
        assert_eq!(recorder.routed()[0].target, "strong");
        Ok(())
    }

    #[tokio::test]
    async fn the_judges_verdict_is_not_pinned_to_the_session() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = recording_router(config_with_judge(&recorder, 0.1))?;

        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        *recorder.judge_p_solve.lock() = 0.9;
        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        let routed = recorder.routed();
        assert_eq!(routed[0].target, "strong");
        assert_eq!(routed[1].target, "weak");
        assert_eq!(
            recorder
                .calls
                .lock()
                .iter()
                .filter(|c| c.target == JUDGE)
                .count(),
            2,
            "each undecided turn is its own question"
        );
        Ok(())
    }

    fn config_with_judge_trigger(
        recorder: &Arc<Recorder>,
        p_solve: f64,
        trigger: ClassifyTrigger,
    ) -> StageRouterConfig {
        let mut c = config_with_judge(recorder, p_solve);
        // The capable hold also keeps a tier across requests. It is off here
        // so only the trigger's retention can pin the verdict.
        c.hold_turns = 0;
        if let Some(fallback) = c.llm_fallback.as_mut() {
            fallback.config.classify_trigger = trigger;
        }
        c
    }

    fn judge_call_count(recorder: &Arc<Recorder>) -> usize {
        recorder
            .calls
            .lock()
            .iter()
            .filter(|c| c.target == JUDGE)
            .count()
    }

    /// The same turn shape with a new user message on the end, so the turn the
    /// request belongs to is a new one.
    fn next_user_turn_request() -> Request {
        let mut request = turn_request(false);
        request
            .llm_request
            .messages
            .push(Message::text(Role::User, "now rewrite the parser"));
        request
    }

    #[tokio::test]
    async fn a_user_turn_trigger_pins_the_judges_verdict_within_one_turn() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = recording_router(config_with_judge_trigger(
            &recorder,
            0.1,
            ClassifyTrigger::UserTurn,
        ))?;

        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        // The judge would now pick the other tier, but a tool step inside the
        // same user turn reuses the retained verdict instead of paying for a
        // second judge call.
        *recorder.judge_p_solve.lock() = 0.9;
        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        let routed = recorder.routed();
        assert_eq!(routed[0].target, "strong");
        assert_eq!(routed[1].target, "strong");
        assert_eq!(
            judge_call_count(&recorder),
            1,
            "one user turn should pay for one judge call"
        );

        // A new user message starts a new turn, so the judge runs again.
        test_drive_with_models(
            router.clone(),
            next_user_turn_request(),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        assert_eq!(recorder.routed()[2].target, "weak");
        assert_eq!(judge_call_count(&recorder), 2);
        Ok(())
    }

    #[tokio::test]
    async fn a_new_session_trigger_pins_the_judges_verdict_for_the_session() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = recording_router(config_with_judge_trigger(
            &recorder,
            0.1,
            ClassifyTrigger::NewSession,
        ))?;

        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        *recorder.judge_p_solve.lock() = 0.9;
        test_drive_with_models(
            router.clone(),
            next_user_turn_request(),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        let routed = recorder.routed();
        assert_eq!(routed[0].target, "strong");
        assert_eq!(routed[1].target, "strong");
        assert_eq!(
            judge_call_count(&recorder),
            1,
            "one session should pay for one judge call"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_signal_decision_does_not_latch_for_later_turns() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = recording_router(config_with_judge_trigger(
            &recorder,
            0.9,
            ClassifyTrigger::NewSession,
        ))?;

        // A failed tool result decides the turn on signals alone: strong,
        // and the judge is never called.
        test_drive_with_models(
            router.clone(),
            turn_request(true),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        assert_eq!(recorder.routed()[0].target, "strong");
        assert_eq!(judge_call_count(&recorder), 0);

        // The next turn's signals leave it undecided. Had the signal win
        // latched, affinity would serve "strong" and the judge would never
        // run; instead the judge decides this turn.
        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        assert_eq!(judge_call_count(&recorder), 1);
        assert_eq!(recorder.routed()[1].target, "weak");
        Ok(())
    }

    #[tokio::test]
    async fn a_fall_open_win_does_not_latch_for_later_turns() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = recording_router(config_with_judge_trigger(
            &recorder,
            42.0,
            ClassifyTrigger::NewSession,
        ))?;

        // The judge cannot tell, so the turn lands on the picker default —
        // and the judge call is still recorded.
        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        assert_eq!(recorder.routed()[0].target, "weak");
        assert_eq!(judge_call_count(&recorder), 1);

        // The next turn's signals leave it undecided too. Had the fall-open
        // win latched, affinity would serve "weak" and the judge would never
        // run; instead the judge decides this turn.
        *recorder.judge_p_solve.lock() = 0.1;
        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        assert_eq!(judge_call_count(&recorder), 2);
        assert_eq!(recorder.routed()[1].target, "strong");
        Ok(())
    }

    #[tokio::test]
    async fn a_judge_that_cannot_tell_lands_on_the_picker_default() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = recording_router(config_with_judge(&recorder, 42.0))?;

        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        assert_eq!(recorder.routed()[0].target, "weak");
        Ok(())
    }

    #[tokio::test]
    async fn the_judge_reads_the_window_it_was_configured_with() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let router = recording_router(config_with_judge(&recorder, 0.9))?;

        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        let judged = recorder
            .calls
            .lock()
            .iter()
            .find(|c| c.target == JUDGE)
            .map(|c| c.messages.join("|"));
        let Some(judged) = judged else {
            panic!("the judge was never called");
        };
        assert!(
            judged.contains("fix the build"),
            "the judge should see the opening task: {judged}"
        );
        Ok(())
    }

    fn pool_models() -> HashMap<Category, Vec<ModelId>> {
        [
            (Category::Judge, vec![ModelId::from(JUDGE)]),
            (Category::Efficient, vec![ModelId::from("weak")]),
            (Category::Capable, vec![ModelId::from("strong")]),
            (
                Category::Any,
                vec![
                    ModelId::from("weak"),
                    ModelId::from("middle"),
                    ModelId::from("strong"),
                ],
            ),
            (
                Category::Named("target_0".into()),
                vec![ModelId::from("weak")],
            ),
            (
                Category::Named("target_1".into()),
                vec![ModelId::from("middle")],
            ),
            (
                Category::Named("target_2".into()),
                vec![ModelId::from("strong")],
            ),
        ]
        .into()
    }

    fn three_target_pool() -> TargetPool {
        TargetPool::new(
            vec![
                ModelId::from("weak"),
                ModelId::from("middle"),
                ModelId::from("strong"),
            ],
            vec![],
        )
        .expect("valid 3-target pool")
    }

    fn categorical_fallback_config() -> CustomClassifierConfig {
        CustomClassifierConfig::new(
            "Choose target_0, target_1, or target_2.",
            serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "target": {
                        "type": "string",
                        "enum": ["target_0", "target_1", "target_2"]
                    },
                    "reason": { "type": "string" }
                },
                "required": ["target", "reason"]
            }),
            crate::CustomClassifierPolicy::target_selector("/target"),
        )
    }

    fn first_instruction(outcome: &crate::RoutingOutcome) -> Option<&str> {
        outcome
            .request
            .llm_request
            .instructions
            .first()
            .and_then(|block| block.content.first())
            .and_then(|block| match block {
                switchyard_protocol::ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
    }

    #[tokio::test]
    async fn three_target_pool_routes_intermediate_overrides_holds_and_prompts() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let mut config = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        config.pool = Some(three_target_pool());
        config.hold_turns = 2;
        config.capable_system_prompt = Some("CAPABLE PROMPT".to_string());
        config.efficient_system_prompt = Some("EFFICIENT PROMPT".to_string());
        let router = Arc::new(StageRouter::new(config)?);

        // Turn 1: neutral signal -> middle (initial choice, no endpoint prompt).
        // Turn 2: critical failure -> strong (override, capable prompt, arms 2-turn hold).
        // Turns 3-4: held on strong.
        // Turn 5: hold expired, neutral signal -> middle (switches strong -> middle, arms 2-turn hold).
        // Turn 6: clean production (would normally pick weak) -> held on middle.
        // Turn 7: critical failure -> override breaks through pool hold to strong.
        let turns = [
            (turn_request(false), "middle", None),
            (turn_request(true), "strong", Some("CAPABLE PROMPT")),
            (turn_request(false), "strong", Some("CAPABLE PROMPT")),
            (turn_request(false), "strong", Some("CAPABLE PROMPT")),
            (turn_request(false), "middle", None),
            (production_request(), "middle", None),
            (turn_request(true), "strong", Some("CAPABLE PROMPT")),
        ];
        for (request, expected_target, expected_prompt) in turns {
            let outcome = crate::core::testing::test_drive_with_state(
                router.clone(),
                request,
                pool_models(),
                State::default(),
                recorder.serve(),
            )
            .await?;
            let selected = outcome.selected_model_id()?.clone();
            assert_eq!(selected.as_str(), expected_target);
            assert_eq!(
                first_instruction(&outcome),
                expected_prompt,
                "target={expected_target}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn intermediate_pool_hold_lasts_all_hold_turns_and_allows_override() -> Result<()> {
        let sequences = [
            // Hold lasts both turns against opposing non-override signals, then expires.
            vec![
                (production_request(), "weak", "dimensions"),
                (turn_request(false), "middle", "dimensions"),
                (production_request(), "middle", "pool_hold"),
                (production_request(), "middle", "pool_hold"),
                (production_request(), "weak", "dimensions"),
            ],
            // A hard override still breaks through on the second held turn.
            vec![
                (production_request(), "weak", "dimensions"),
                (turn_request(false), "middle", "dimensions"),
                (production_request(), "middle", "pool_hold"),
                (turn_request(true), "strong", "override"),
            ],
        ];
        for turns in sequences {
            let mut config = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
            config.pool = Some(three_target_pool());
            config.hold_turns = 2;
            let router = Arc::new(StageRouter::new(config)?);
            let recorder = Arc::new(Recorder::default());
            for (request, expected_target, expected_source) in turns {
                let outcome = crate::core::testing::test_drive_with_state(
                    router.clone(),
                    request,
                    pool_models(),
                    State::default(),
                    recorder.serve(),
                )
                .await?;
                assert_eq!(outcome.selected_model_id()?.as_str(), expected_target);
                let source = outcome
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.evidence.as_ref())
                    .and_then(|evidence| evidence.get("source"))
                    .and_then(|value| value.as_str());
                assert_eq!(source, Some(expected_source));
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn categorical_fallback_normalizes_endpoints_and_keeps_intermediate_category_none()
    -> Result<()> {
        for (choice, expected_target, expected_prompt) in [
            ("target_0", "weak", Some("EFFICIENT PROMPT")),
            ("target_1", "middle", None),
            ("target_2", "strong", Some("CAPABLE PROMPT")),
        ] {
            let mut config = StageRouterConfig::new(PickerMode::EfficientFirst, 1.0);
            config.pool = Some(three_target_pool());
            config.hold_turns = 0;
            config.capable_system_prompt = Some("CAPABLE PROMPT".to_string());
            config.efficient_system_prompt = Some("EFFICIENT PROMPT".to_string());
            config.categorical_fallback = Some(CategoricalFallback {
                target: Some(ModelId::from(JUDGE)),
                config: categorical_fallback_config(),
                fail_open: false,
            });
            let router = Arc::new(StageRouter::new(config)?);
            let serve = move |target: ModelId, _request: Request| async move {
                if target == JUDGE {
                    return Ok(crate::core::testing::reply(
                        serde_json::json!({
                            "target": choice,
                            "reason": "picked"
                        })
                        .to_string(),
                    ));
                }
                Ok(crate::core::testing::reply(target.to_string()))
            };

            let outcome = crate::core::testing::test_drive_with_state(
                router,
                turn_request(false),
                pool_models(),
                State::default(),
                serve,
            )
            .await?;
            let selected = outcome.selected_model_id()?.clone();
            assert_eq!(selected.as_str(), expected_target);
            assert_eq!(
                first_instruction(&outcome),
                expected_prompt,
                "choice={choice}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn source_stamp_rejects_target_outside_pool() {
        let stamp = SourceStamp {
            inner: Arc::new(Fixed("outsider")),
            source: DecisionSource::LlmClassifier,
            judge: None,
            skip_user_turn: false,
            pool: Some(three_target_pool()),
        };
        let (driver, _rx) = Driver::new("test", Arc::new(crate::RuntimeModels::default()));
        let Err(err) = stamp
            .score(&mut State::default(), &mut Request::default(), &driver)
            .await
        else {
            panic!("out-of-pool target must return an error");
        };
        let msg = err.to_string();
        assert!(
            msg.contains("outsider") && msg.contains("outside the target pool"),
            "unexpected error: {msg}"
        );
    }

    #[tokio::test]
    async fn pool_endpoints_must_match_runtime_tier_targets() -> Result<()> {
        let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        cfg.pool = Some(three_target_pool());
        let router = Arc::new(StageRouter::new(cfg)?);
        let mut models = pool_models();
        // Swap Capable and Efficient so they disagree with pool endpoints.
        models.insert(Category::Efficient, vec![ModelId::from("strong")]);
        models.insert(Category::Capable, vec![ModelId::from("weak")]);
        let recorder = Arc::new(Recorder::default());
        let Err(err) =
            test_drive_with_models(router, turn_request(false), models, recorder.serve()).await
        else {
            panic!("mismatched pool endpoints must fail");
        };
        assert!(err.to_string().contains("pool endpoints must match"));
        Ok(())
    }

    #[test]
    fn rejects_invalid_pool_and_fallback_combinations() {
        let expect_err = |cfg: StageRouterConfig, expected: &str| {
            let Err(err) = StageRouter::new(cfg) else {
                panic!("expected error containing {expected:?}");
            };
            assert!(
                err.to_string().contains(expected),
                "expected {expected:?} in {err}"
            );
        };

        // pool + tier_targets
        let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        cfg.pool = Some(three_target_pool());
        cfg.tier_targets = Some([ModelId::from("strong"), ModelId::from("weak")]);
        expect_err(
            cfg,
            "tier target overrides cannot be combined with a target pool",
        );

        // both fallbacks set
        let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        cfg.llm_fallback = Some(LlmFallback {
            target: None,
            config: TaskClassifierConfig::default(),
        });
        cfg.categorical_fallback = Some(CategoricalFallback {
            target: None,
            config: categorical_fallback_config(),
            fail_open: true,
        });
        expect_err(cfg, "configure only one stage fallback judge");

        // categorical_fallback requires a pool with more than 2 targets
        let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        cfg.categorical_fallback = Some(CategoricalFallback {
            target: None,
            config: categorical_fallback_config(),
            fail_open: true,
        });
        expect_err(
            cfg,
            "categorical stage fallback requires a target pool with more than 2 targets",
        );

        let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        cfg.pool = Some(
            TargetPool::new(vec![ModelId::from("weak"), ModelId::from("strong")], vec![]).unwrap(),
        );
        cfg.categorical_fallback = Some(CategoricalFallback {
            target: None,
            config: categorical_fallback_config(),
            fail_open: true,
        });
        expect_err(
            cfg,
            "categorical stage fallback requires a target pool with more than 2 targets",
        );

        // N > 2 pool + binary llm_fallback
        let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        cfg.pool = Some(three_target_pool());
        cfg.llm_fallback = Some(LlmFallback {
            target: None,
            config: TaskClassifierConfig::default(),
        });
        expect_err(cfg, "binary stage fallback supports at most 2 pool targets");

        // categorical_fallback retention settings rejected
        let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        cfg.pool = Some(three_target_pool());
        let mut custom = categorical_fallback_config();
        custom.classify_trigger = ClassifyTrigger::UserTurn;
        cfg.categorical_fallback = Some(CategoricalFallback {
            target: None,
            config: custom,
            fail_open: true,
        });
        expect_err(cfg, "have no effect on the stage fallback judge");

        // invalid custom contracts (blank prompt, invalid schema, bad selector)
        for (bad_config, expected) in [
            (
                CustomClassifierConfig::new(
                    "   ",
                    serde_json::json!({"type": "object"}),
                    crate::CustomClassifierPolicy::target_selector("/target"),
                ),
                "classifier prompt must not be empty",
            ),
            (
                CustomClassifierConfig::new(
                    "pick",
                    serde_json::json!({"json_schema": {}}),
                    crate::CustomClassifierPolicy::target_selector("/target"),
                ),
                "response_schema must be the inner JSON Schema",
            ),
            (
                CustomClassifierConfig::new(
                    "pick",
                    serde_json::json!({"type": "object"}),
                    crate::CustomClassifierPolicy::target_selector("no-leading-slash"),
                ),
                "valid JSON Pointer",
            ),
        ] {
            let mut cfg = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
            cfg.pool = Some(three_target_pool());
            cfg.categorical_fallback = Some(CategoricalFallback {
                target: None,
                config: bad_config,
                fail_open: true,
            });
            expect_err(cfg, expected);
        }
    }

    fn four_target_pool() -> TargetPool {
        TargetPool::new(
            vec![
                ModelId::from("luna"),
                ModelId::from("terra"),
                ModelId::from("sol"),
                ModelId::from("astra"),
            ],
            vec![],
        )
        .expect("valid 4-target pool")
    }

    fn four_pool_models() -> HashMap<Category, Vec<ModelId>> {
        [
            (Category::Judge, vec![ModelId::from(JUDGE)]),
            (Category::Efficient, vec![ModelId::from("luna")]),
            (Category::Capable, vec![ModelId::from("astra")]),
            (
                Category::Any,
                vec![
                    ModelId::from("luna"),
                    ModelId::from("terra"),
                    ModelId::from("sol"),
                    ModelId::from("astra"),
                ],
            ),
            (
                Category::Named("target_0".into()),
                vec![ModelId::from("luna")],
            ),
            (
                Category::Named("target_1".into()),
                vec![ModelId::from("terra")],
            ),
            (
                Category::Named("target_2".into()),
                vec![ModelId::from("sol")],
            ),
            (
                Category::Named("target_3".into()),
                vec![ModelId::from("astra")],
            ),
        ]
        .into()
    }

    fn hard_error_only_request() -> Request {
        let mut request = turn_request(true);
        let switchyard_protocol::ContentBlock::ToolResult(result) =
            &mut request.llm_request.messages[2].content[0]
        else {
            panic!("expected a tool result");
        };
        result.content = vec![switchyard_protocol::ContentBlock::Text {
            text: "command failed with exit code 1".into(),
        }];
        request
    }

    #[tokio::test]
    async fn four_target_pool_adjacent_fallback_and_no_signal_endpoints() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        let mut no_signals = turn_request(false);
        no_signals.llm_request.messages.truncate(1);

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
            let mut config = StageRouterConfig::new(mode, 0.5);
            config.pool = Some(four_target_pool());
            config.hold_turns = 0;
            config.efficient_sticky = Some(true);
            config.capable_system_prompt = Some("CAPABLE PROMPT".to_string());
            config.efficient_system_prompt = Some("EFFICIENT PROMPT".to_string());
            let router = Arc::new(StageRouter::new(config)?);

            let mut state = State::default();
            for (mut request, (expected_target, expected_prompt)) in [
                (no_signals.clone(), opening),
                (hard_error_only_request(), hard_err),
                (turn_request(false), neutral),
            ] {
                if let Some(metadata) = request.metadata.as_mut() {
                    metadata.session_id = None;
                }
                let outcome = crate::core::testing::test_drive_with_state(
                    router.clone(),
                    request,
                    four_pool_models(),
                    state,
                    recorder.serve(),
                )
                .await?;
                assert_eq!(
                    outcome.selected_model_id()?.as_str(),
                    expected_target,
                    "{mode:?}"
                );
                assert_eq!(
                    first_instruction(&outcome),
                    expected_prompt,
                    "{mode:?} target={expected_target}"
                );
                state = outcome.state;
            }
            assert_eq!(
                state.extra.get("stage_previous_tier"),
                Some(&crate::StateValue::String(format!("pool:{}", neutral.0))),
                "{mode:?}"
            );
            assert!(!state.extra.contains_key("hold_turns"));
        }
        Ok(())
    }

    #[tokio::test]
    async fn categorical_judge_precedes_adjacent_fallback_and_fails_open_to_adjacent() -> Result<()>
    {
        let mut config = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        config.pool = Some(four_target_pool());
        config.hold_turns = 0;
        config.categorical_fallback = Some(CategoricalFallback {
            target: Some(ModelId::from(JUDGE)),
            config: CustomClassifierConfig::new(
                "Choose target_0..target_3.",
                serde_json::json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "target": {
                            "type": "string",
                            "enum": ["target_0", "target_1", "target_2", "target_3"]
                        }
                    },
                    "required": ["target"]
                }),
                crate::CustomClassifierPolicy::target_selector("/target"),
            ),
            fail_open: true,
        });
        let router = Arc::new(StageRouter::new(config)?);

        for (judge_reply, expected_target) in
            [(r#"{"target":"target_3"}"#, "astra"), ("not json", "terra")]
        {
            let serve = move |target: ModelId, _request: Request| async move {
                if target == JUDGE {
                    return Ok(crate::core::testing::reply(judge_reply.to_string()));
                }
                Ok(crate::core::testing::reply(target.to_string()))
            };
            let (selected, _) = test_drive_with_models(
                router.clone(),
                turn_request(false),
                four_pool_models(),
                serve,
            )
            .await?;
            assert_eq!(selected.as_str(), expected_target);
        }
        Ok(())
    }
}
