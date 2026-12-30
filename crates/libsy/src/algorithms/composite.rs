// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Routing that stacks a judge over a stage router.
//!
//! The judge runs as a [`Processor`]: it sets configuration the stage router reads,
//! and picks no target itself.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;

use super::fall_through::FallThrough;
use super::llm_class::{CustomClassifierConfig, LlmTaskClassifier, TaskClassifierConfig};
use super::stage::{StageRouterConfig, build_stage_route};
use super::util::affinity::{ClassifyTrigger, evict_if_full, has_new_user_turn, retention_key};
use super::util::stage::{PickerMode, Tier, clear_fall_open, fall_open_tier, set_fall_open};
use crate::core::algorithm::{Algorithm, Driver, RoutingIdentity};
use crate::core::classifier::{Classification, Classifier};
use crate::core::processor::{Event, Processor};
use crate::core::state::{State, StateValue};
use crate::{LibsyError, Result};
use switchyard_protocol::{Category, Request, Response};

const COMPOSITE: &str = "composite";

struct Fnv1a64(u64);

impl Default for Fnv1a64 {
    fn default() -> Self {
        Self(0xcbf29ce484222325)
    }
}

impl Fnv1a64 {
    fn finish(self) -> u64 {
        self.0
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }

    fn u8(&mut self, v: u8) {
        self.bytes(&[v]);
    }

    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }

    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    fn i64(&mut self, v: i64) {
        self.bytes(&v.to_le_bytes());
    }

    fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.bytes(s.as_bytes());
    }

    fn strings(&mut self, items: &[String]) {
        self.u64(items.len() as u64);
        for item in items {
            self.str(item);
        }
    }

    fn opt_usize(&mut self, v: Option<usize>) {
        match v {
            Some(n) => {
                self.u8(1);
                self.u64(n as u64);
            }
            None => self.u8(0),
        }
    }

    fn opt_u64(&mut self, v: Option<u64>) {
        match v {
            Some(n) => {
                self.u8(1);
                self.u64(n);
            }
            None => self.u8(0),
        }
    }
}

fn hash_custom_classifier(h: &mut Fnv1a64, cfg: &CustomClassifierConfig) {
    h.str(&cfg.prompt);
    h.str(&cfg.response_schema.to_string());
    h.str(&format!("{:?}", cfg.policy));
    h.u8(cfg.classify_trigger as u8);
    h.bool(cfg.message_hash_fallback);
    h.opt_usize(cfg.recent_turn_window);
    h.opt_usize(cfg.judge_max_images);
    h.u64(cfg.max_output_tokens);
    h.opt_u64(cfg.judge_deadline_ms);
}

fn profile_seed(judge: &CompositeJudgeConfig, profiles: [&StageRouterConfig; 2]) -> u64 {
    let mut h = Fnv1a64::default();
    match judge {
        CompositeJudgeConfig::Capability(cfg) => {
            h.u8(0);
            h.str(&format!("{cfg:?}"));
        }
        CompositeJudgeConfig::Custom(cfg) => {
            h.u8(1);
            hash_custom_classifier(&mut h, cfg);
        }
    }
    for (idx, p) in profiles.into_iter().enumerate() {
        let StageRouterConfig {
            tier_targets,
            pool,
            mode,
            confidence_threshold,
            cache_aware,
            max_cache_penalty,
            capable_first_threshold,
            recent_window,
            tool_semantics,
            compaction_override,
            hold_turns,
            capable_sticky,
            efficient_sticky,
            handoff_notes: _,
            capable_system_prompt: _,
            efficient_system_prompt: _,
            llm_fallback,
            categorical_fallback,
        } = p;
        let super::util::tool_signals::ToolSemantics {
            observe,
            mutate,
            plan,
            new,
        } = tool_semantics;
        h.u64(idx as u64);
        h.u8(*mode as u8);
        h.u64(confidence_threshold.to_bits());
        h.u64(capable_first_threshold.to_bits());
        h.bool(*cache_aware);
        h.u64(max_cache_penalty.to_bits());
        h.opt_usize(*recent_window);
        h.strings(observe);
        h.strings(mutate);
        h.strings(plan);
        h.strings(new);
        h.bool(*compaction_override);
        h.i64(*hold_turns);
        h.bool(*capable_sticky);
        match efficient_sticky {
            Some(v) => {
                h.u8(1);
                h.bool(*v);
            }
            None => h.u8(0),
        }
        match tier_targets {
            Some([cap, eff]) => {
                h.u8(1);
                h.str(cap.as_str());
                h.str(eff.as_str());
            }
            None => h.u8(0),
        }
        h.str(&format!("{pool:?}"));
        match llm_fallback {
            Some(super::stage::LlmFallback { target, config }) => {
                h.u8(1);
                match target {
                    Some(t) => {
                        h.u8(1);
                        h.str(t.as_str());
                    }
                    None => h.u8(0),
                }
                h.str(&format!("{config:?}"));
            }
            None => h.u8(0),
        }
        match categorical_fallback {
            Some(super::stage::CategoricalFallback {
                target,
                config,
                fail_open,
            }) => {
                h.u8(1);
                match target {
                    Some(t) => {
                        h.u8(1);
                        h.str(t.as_str());
                    }
                    None => h.u8(0),
                }
                h.bool(*fail_open);
                hash_custom_classifier(&mut h, config);
            }
            None => h.u8(0),
        }
    }
    h.finish()
}

fn host_binding_id(seed: u64, driver: &Driver) -> u64 {
    let mut h = Fnv1a64(seed);
    for cat in [
        Category::Judge,
        Category::Efficient,
        Category::Capable,
        Category::Any,
    ] {
        h.str(cat.as_str());
        let models = driver.models_for(&cat);
        h.u64(models.len() as u64);
        for model in models {
            h.str(model.as_str());
        }
    }
    h.finish()
}

fn host_retained_tier(state: &State, binding: u64) -> Result<Option<Tier>> {
    let key = format!("composite.{binding:016x}.tier");
    match state.extra.get(&key) {
        None => Ok(None),
        Some(StateValue::String(s)) if s == "capable" => Ok(Some(Tier::Capable)),
        Some(StateValue::String(s)) if s == "efficient" => Ok(Some(Tier::Efficient)),
        Some(_) => Err(LibsyError::InvalidRequest {
            message: format!("invalid caller-managed state value for {key}"),
        }),
    }
}

fn set_host_retained_tier(state: &mut State, binding: u64, tier: Tier) {
    let label = match tier {
        Tier::Capable => "capable",
        Tier::Efficient => "efficient",
    };
    state.extra.insert(
        format!("composite.{binding:016x}.tier"),
        StateValue::String(label.to_string()),
    );
    set_fall_open(state, tier);
}

/// Sets the stage router's fall-open tier from a judge verdict.
///
/// Retains the tier per routing identity, so it survives requests that carry no
/// session ID when `message_hash_fallback` is on. The retained tier is replayed
/// into state on every request so the cascade below reads it.
struct TierSetter {
    judge: Arc<dyn Classifier>,
    trigger: ClassifyTrigger,
    message_hash_fallback: bool,
    default_tier: Tier,
    config_seed: u64,
    tiers: Mutex<HashMap<RoutingIdentity, Tier>>,
}

impl TierSetter {
    fn tier_for(category: Option<Category>) -> Option<Tier> {
        match category {
            Some(Category::Capable) => Some(Tier::Capable),
            Some(Category::Efficient) => Some(Tier::Efficient),
            _ => None,
        }
    }

    /// Two requests for one identity can both pass this and both judge, since a
    /// judge call sits between here and [`retain`](Self::retain). The later wins.
    fn is_due(&self, identity: Option<&RoutingIdentity>, state: &State, request: &Request) -> bool {
        match self.trigger {
            ClassifyTrigger::UserTurn => {
                !request.llm_request.is_compaction
                    && has_new_user_turn(&request.llm_request.messages)
            }
            // Unkeyed requests with no carried tier cannot be told apart, so every one
            // is a new session.
            ClassifyTrigger::NewSession => {
                identity.is_none_or(|identity| !self.tiers.lock().contains_key(identity))
                    && fall_open_tier(state).is_none()
            }
            // Rejected by the constructor, and only in the enum for the standalone route.
            ClassifyTrigger::EveryRequest => true,
        }
    }

    fn retain(&self, identity: RoutingIdentity, tier: Tier) {
        let mut tiers = self.tiers.lock();
        // A user turn re-decides, so it overwrites. A session keeps its first verdict,
        // matching how affinity retains an assignment.
        let writable = self.trigger == ClassifyTrigger::UserTurn || !tiers.contains_key(&identity);
        if writable {
            evict_if_full(&mut tiers, &identity);
            tiers.insert(identity, tier);
        }
    }
}

#[async_trait]
impl Processor for TierSetter {
    async fn process(&self, state: &mut State, event: Event<'_>) -> Result<()> {
        let Event::Request { request, driver } = event else {
            return Ok(());
        };
        let host_managed = driver.is_host_managed();
        let binding = host_managed.then(|| host_binding_id(self.config_seed, driver));
        let prior_host_tier = match binding {
            Some(b) => host_retained_tier(state, b)?,
            None => None,
        };
        if host_managed {
            clear_fall_open(state);
            if let Some(tier) = prior_host_tier {
                set_fall_open(state, tier);
            }
        }
        let identity = (!host_managed)
            .then(|| retention_key(request, self.message_hash_fallback))
            .flatten();
        if self.is_due(identity.as_ref(), state, request) {
            let (classification, _) = if host_managed {
                let mut judge_state = State::default();
                self.judge.score(&mut judge_state, request, driver).await?
            } else {
                self.judge.score(state, request, driver).await?
            };
            if let Some(winner) = classification.argmax(false)?
                && let Some(tier) = Self::tier_for(winner.category)
            {
                if let Some(b) = binding {
                    set_host_retained_tier(state, b, tier);
                } else {
                    set_fall_open(state, tier);
                }
                if let Some(identity) = identity {
                    self.retain(identity, tier);
                }
                return Ok(());
            }
            if self.trigger == ClassifyTrigger::NewSession {
                // A failed opening judgment is still the session's one judgment.
                if let Some(identity) = identity.as_ref() {
                    self.retain(identity.clone(), self.default_tier);
                } else if let Some(b) = binding
                    && prior_host_tier.is_none()
                {
                    set_host_retained_tier(state, b, self.default_tier);
                }
            }
        }
        // Either not this request's turn or the judge had no verdict, so the last
        // tier stands rather than dropping back to the picker default.
        if let Some(tier) = identity
            .and_then(|identity| self.tiers.lock().get(&identity).copied())
            .or(prior_host_tier)
            .or_else(|| (!host_managed).then(|| fall_open_tier(state)).flatten())
        {
            if let Some(b) = binding {
                set_host_retained_tier(state, b, tier);
            } else {
                set_fall_open(state, tier);
            }
            driver.set_evidence_if_empty(serde_json::json!({"source": "retained"}));
        }
        Ok(())
    }
}

/// Classifier settings for the composite router's retained tier.
pub enum CompositeJudgeConfig {
    /// Selects a tier from a capability verdict.
    Capability(TaskClassifierConfig),
    /// Selects a tier using a custom schema and policy, retaining the fallback on failure.
    Custom(CustomClassifierConfig),
}

/// Runs a stage router with a tier the judge picks.
pub struct CompositeRouter {
    route: FallThrough,
}

impl CompositeRouter {
    /// Builds two independent stage profiles selected by the judge.
    ///
    /// The judge's efficient tier selects `profile_0` and its capable tier `profile_1`.
    /// Errors on a configuration either algorithm rejects and on `every_request`.
    pub fn new(
        judge: CompositeJudgeConfig,
        mut profile_0: StageRouterConfig,
        mut profile_1: StageRouterConfig,
    ) -> Result<Self> {
        for profile in [&mut profile_0, &mut profile_1] {
            // Only standalone Stage routes collect completed-call history.
            profile.cache_aware = false;
            if profile.mode == PickerMode::CapableFirst {
                profile.efficient_sticky.get_or_insert(true);
            }
        }
        let config_seed = profile_seed(&judge, [&profile_0, &profile_1]);
        let mut setter = Self::tier_setter(judge)?;
        setter.config_seed = config_seed;
        let reset_on_user_turn = setter.trigger == ClassifyTrigger::UserTurn;
        let profiles = StageProfiles {
            routes: [
                build_stage_route(profile_0, reset_on_user_turn)?,
                build_stage_route(profile_1, reset_on_user_turn)?,
            ],
            config_seed,
        };
        let route = FallThrough::new_with_state()
            .with_name(COMPOSITE)
            .with_processor(Arc::new(setter))
            .with_classifier(Arc::new(profiles));
        Ok(Self { route })
    }

    fn tier_setter(judge: CompositeJudgeConfig) -> Result<TierSetter> {
        let (trigger, message_hash_fallback) = match &judge {
            CompositeJudgeConfig::Capability(judge) => {
                (judge.classify_trigger, judge.message_hash_fallback)
            }
            CompositeJudgeConfig::Custom(config) => {
                (config.classify_trigger, config.message_hash_fallback)
            }
        };
        if trigger == ClassifyTrigger::EveryRequest {
            return Err(LibsyError::AlgorithmError {
                message: "composite: classify_trigger must be user_turn or new_session".to_string(),
            });
        }
        let judge: Arc<dyn Classifier> = match judge {
            CompositeJudgeConfig::Capability(judge) => {
                // Composite owns the trigger and retained verdict.
                Arc::new(LlmTaskClassifier::build_capability(
                    TaskClassifierConfig {
                        classify_trigger: ClassifyTrigger::EveryRequest,
                        message_hash_fallback: false,
                        ..judge
                    },
                    true,
                )?)
            }
            CompositeJudgeConfig::Custom(config) => {
                LlmTaskClassifier::custom_classifier(&config, true, false)?
            }
        };
        Ok(TierSetter {
            judge,
            trigger,
            message_hash_fallback,
            default_tier: Tier::Efficient,
            config_seed: 0,
            tiers: Mutex::new(HashMap::new()),
        })
    }
}

struct StageProfiles {
    routes: [FallThrough; 2],
    config_seed: u64,
}

#[async_trait]
impl Classifier for StageProfiles {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let (profile, idx) = match fall_open_tier(state) {
            Some(Tier::Capable) => (&self.routes[1], 1),
            _ => (&self.routes[0], 0),
        };
        let prefix = if driver.is_host_managed() {
            format!(
                "composite.{:016x}.profile_{idx}.",
                host_binding_id(self.config_seed, driver)
            )
        } else {
            format!("composite.profile_{idx}.")
        };
        let prefix = prefix.as_str();
        // Each profile retains its own holds, including in caller-carried state.
        let mut profile_state = State {
            extra: state
                .extra
                .iter()
                .filter_map(|(key, value)| {
                    key.strip_prefix(prefix)
                        .map(|key| (key.to_string(), value.clone()))
                })
                .collect(),
            ..State::default()
        };
        let result = profile.route(&mut profile_state, driver, request).await;
        state.extra.retain(|key, _| !key.starts_with(prefix));
        state.extra.extend(
            profile_state
                .extra
                .into_iter()
                .map(|(key, value)| (format!("{prefix}{key}"), value)),
        );
        state.tool_signals = profile_state.tool_signals;
        state.target_prompts = profile_state.target_prompts;
        let (score, response) = result?;
        Ok((Classification::Scores(vec![score]), response))
    }
}

#[async_trait]
impl Algorithm for CompositeRouter {
    fn name(&self) -> &str {
        COMPOSITE
    }

    fn supports_host_state(&self) -> bool {
        self.route.supports_host_state()
    }

    async fn route(
        self: Arc<Self>,
        driver: Driver,
        request: Request,
    ) -> Result<crate::RoutingOutcome> {
        self.route.execute(driver, request).await
    }
}

#[cfg(test)]
mod tests {
    use crate::{CapabilityJudgeConfig, LlmCapabilityConfig};
    use std::collections::HashMap;
    use std::sync::Arc;

    use switchyard_protocol::{Category, LlmClientError, Message, ModelId, Role};

    use super::*;
    use crate::algorithms::util::affinity::MAX_ASSIGNMENTS;
    use crate::algorithms::util::tier_fixtures::{JUDGE, Recorder, turn_request};
    use crate::core::testing::test_drive_with_models;

    fn runtime_models() -> HashMap<Category, Vec<ModelId>> {
        [
            (Category::Judge, vec![ModelId::from(JUDGE)]),
            (Category::Efficient, vec![ModelId::from("weak")]),
            (Category::Capable, vec![ModelId::from("strong")]),
            (
                Category::Any,
                vec![ModelId::from("strong"), ModelId::from("weak")],
            ),
        ]
        .into()
    }

    fn user_turn_request() -> Request {
        let mut request = turn_request(false);
        request
            .llm_request
            .messages
            .push(Message::text(Role::User, "now rewrite the parser"));
        request
    }

    /// The same request shape with no session ID, so only the hash can key it.
    fn unkeyed(mut request: Request) -> Request {
        if let Some(metadata) = request.metadata.as_mut() {
            metadata.session_id = None;
        }
        request
    }

    /// Builds a router with an efficient-first and a capable-first profile.
    fn router_with_judge(judge: CompositeJudgeConfig) -> Result<Arc<CompositeRouter>> {
        let efficient = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        let capable = StageRouterConfig::new(PickerMode::CapableFirst, 0.0);
        Ok(Arc::new(CompositeRouter::new(judge, efficient, capable)?))
    }

    fn hash_keyed_router() -> Result<Arc<CompositeRouter>> {
        router_with_judge(CompositeJudgeConfig::Capability(TaskClassifierConfig {
            judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                base_threshold: 0.5,
                ..LlmCapabilityConfig::default()
            }),
            classify_trigger: ClassifyTrigger::UserTurn,
            message_hash_fallback: true,
            ..Default::default()
        }))
    }

    fn router() -> Result<Arc<CompositeRouter>> {
        router_with_trigger(ClassifyTrigger::UserTurn)
    }

    #[test]
    fn updates_at_capacity_preserve_other_sessions() -> Result<()> {
        let setter =
            CompositeRouter::tier_setter(CompositeJudgeConfig::Capability(TaskClassifierConfig {
                classify_trigger: ClassifyTrigger::UserTurn,
                ..TaskClassifierConfig::default()
            }))?;
        for index in 0..MAX_ASSIGNMENTS {
            setter.retain(
                RoutingIdentity::Session(format!("session-{index}")),
                Tier::Efficient,
            );
        }
        let identities: Vec<_> = setter.tiers.lock().keys().cloned().collect();
        setter.retain(identities[1].clone(), Tier::Capable);
        let tiers = setter.tiers.lock();
        assert_eq!(tiers.len(), MAX_ASSIGNMENTS);
        assert_eq!(tiers.get(&identities[0]), Some(&Tier::Efficient));
        assert_eq!(tiers.get(&identities[1]), Some(&Tier::Capable));
        Ok(())
    }

    #[tokio::test]
    async fn decision_input_omits_inline_instructions() -> Result<()> {
        let mut opening = turn_request(false);
        opening.llm_request.messages.truncate(1);
        for (classify_trigger, mut request) in [
            (ClassifyTrigger::NewSession, opening),
            (ClassifyTrigger::UserTurn, user_turn_request()),
        ] {
            let messages = &mut request.llm_request.messages;
            let expected = serde_json::json!(messages);
            messages.insert(0, Message::text(Role::Developer, "Permissions"));
            messages.insert(0, Message::text(Role::System, "Instructions"));
            let judge = CompositeJudgeConfig::Capability(TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Decision(Default::default()),
                classify_trigger,
                ..Default::default()
            });
            let router = router_with_judge(judge)?;
            let models = Arc::new(runtime_models().into());
            let outcome = crate::drive(router, request.clone(), models, |call| async {
                let crate::Call::Decision(call) = call else {
                    panic!("expected a decision")
                };
                assert_eq!(call.request.input, expected);
                crate::core::testing::serve_decision(*call).await
            })
            .await?;
            assert_eq!(outcome.metadata.unwrap().judgments.len(), 1);
            let solver = outcome.request.llm_request.messages;
            assert_eq!(solver, request.llm_request.messages);
        }
        Ok(())
    }

    #[tokio::test]
    async fn compaction_retains_the_profile_until_a_real_user_turn() -> Result<()> {
        let router = router()?;
        let recorder = Arc::new(Recorder::default());
        let mut compacted = user_turn_request();
        compacted.llm_request.is_compaction = true;
        for (request, verdict, calls, target) in [
            (user_turn_request(), 1.0, 1, "weak"),
            (compacted, 0.0, 1, "weak"),
            (user_turn_request(), 0.0, 2, "strong"),
        ] {
            *recorder.judge_p_solve.lock() = verdict;
            let (model, _) =
                test_drive_with_models(router.clone(), request, runtime_models(), recorder.serve())
                    .await?;
            assert_eq!(recorder.judge_calls(), calls);
            assert_eq!(model.as_str(), target);
        }
        Ok(())
    }

    #[tokio::test]
    async fn efficient_sticky_pins_or_uses_hold_turns_after_a_switch() -> Result<()> {
        for capable_first in [false, true] {
            for (hold_turns, sticky) in [
                (0, None),
                (0, Some(false)),
                (1, Some(false)),
                (0, Some(true)),
            ] {
                let mut efficient = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
                efficient.hold_turns = hold_turns;
                efficient.efficient_sticky = sticky;
                let mut capable = StageRouterConfig::new(PickerMode::CapableFirst, 0.0);
                capable.hold_turns = hold_turns;
                capable.efficient_sticky = sticky;
                let router = Arc::new(CompositeRouter::new(
                    CompositeJudgeConfig::Capability(TaskClassifierConfig {
                        judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                            base_threshold: 0.5,
                            ..LlmCapabilityConfig::default()
                        }),
                        classify_trigger: ClassifyTrigger::UserTurn,
                        ..Default::default()
                    }),
                    efficient,
                    capable,
                )?);
                let recorder = Arc::new(Recorder::default());
                *recorder.judge_p_solve.lock() = if capable_first { 0.0 } else { 1.0 };
                let mut initial = turn_request(false);
                initial.llm_request.messages.truncate(1);
                let mut write = turn_request(false);
                if let switchyard_protocol::ContentBlock::ToolCall(call) =
                    &mut write.llm_request.messages[1].content[0]
                {
                    call.name = "Write".into();
                }
                let mut requests = vec![initial, turn_request(true)];
                requests.extend(std::iter::repeat_n(write, (hold_turns + 1) as usize));
                requests.extend(std::iter::repeat_n(turn_request(true), 3));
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
                let initial = if capable_first { "strong" } else { "weak" };
                let mut expected = vec![initial, "strong"];
                expected.extend(std::iter::repeat_n("strong", hold_turns as usize));
                expected.push("weak");
                let effective_sticky = sticky.unwrap_or(capable_first);
                expected.extend((0..3).map(|i| {
                    if effective_sticky || i < hold_turns {
                        "weak"
                    } else {
                        "strong"
                    }
                }));
                assert_eq!(
                    actual, expected,
                    "capable_first={capable_first}, hold_turns={hold_turns}, sticky={sticky:?}"
                );
                assert_eq!(recorder.judge_calls(), 1);
            }
        }
        Ok(())
    }

    fn router_with_trigger(classify_trigger: ClassifyTrigger) -> Result<Arc<CompositeRouter>> {
        router_with_judge(CompositeJudgeConfig::Capability(TaskClassifierConfig {
            judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                base_threshold: 0.5,
                ..LlmCapabilityConfig::default()
            }),
            classify_trigger,
            ..Default::default()
        }))
    }

    #[tokio::test]
    async fn profiles_reset_holds_and_keep_prompts_when_the_judge_switches() -> Result<()> {
        for (has_session_id, picker, first_target, first_prompt) in [
            (false, PickerMode::EfficientFirst, "weak", "EF efficient"),
            (true, PickerMode::EfficientFirst, "weak", "EF efficient"),
            (true, PickerMode::CapableFirst, "strong", "EF capable"),
        ] {
            let mut efficient = StageRouterConfig::new(picker, 0.5);
            efficient.hold_turns = 2;
            efficient.capable_system_prompt = Some("EF capable".into());
            efficient.efficient_system_prompt = Some("EF efficient".into());
            let mut capable = StageRouterConfig::new(PickerMode::CapableFirst, 0.0);
            capable.hold_turns = 0;
            capable.capable_system_prompt = Some("CF capable".into());
            capable.efficient_system_prompt = Some("CF efficient".into());
            for stage in [&mut efficient, &mut capable] {
                stage.llm_fallback = Some(crate::algorithms::stage::LlmFallback {
                    target: None,
                    config: Default::default(),
                });
            }
            let router = Arc::new(CompositeRouter::new(
                CompositeJudgeConfig::Capability(TaskClassifierConfig {
                    judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                        base_threshold: 0.5,
                        ..Default::default()
                    }),
                    classify_trigger: ClassifyTrigger::UserTurn,
                    ..Default::default()
                }),
                efficient,
                capable,
            )?);
            let recorder = Arc::new(Recorder::default());
            let mut write = turn_request(false);
            if let switchyard_protocol::ContentBlock::ToolCall(call) =
                &mut write.llm_request.messages[1].content[0]
            {
                call.name = "Write".into();
            }
            let mut context_update = write.clone();
            context_update.llm_request.messages.push(Message::text(
                Role::User,
                "<environment_context><current_date>2026-10-31</current_date></environment_context>",
            ));
            let mut state = State::default();
            for (p_solve, request, target, prompt) in [
                (1.0, user_turn_request(), first_target, first_prompt),
                (1.0, turn_request(true), "strong", "EF capable"),
                (0.0, user_turn_request(), "strong", "CF capable"),
                (0.0, write, "weak", "CF efficient"),
                (1.0, context_update, "weak", "CF efficient"),
                (1.0, user_turn_request(), first_target, first_prompt),
                (0.0, user_turn_request(), "strong", "CF capable"),
            ] {
                *recorder.judge_p_solve.lock() = p_solve;
                let request = if has_session_id {
                    request
                } else {
                    unkeyed(request)
                };
                let outcome = crate::core::testing::test_drive_with_state(
                    router.clone(),
                    request,
                    runtime_models(),
                    state,
                    recorder.serve(),
                )
                .await?;
                assert_eq!(outcome.selected_model_id()?.as_str(), target);
                assert_eq!(outcome.request.llm_request.instructions.len(), 1);
                assert_eq!(
                    outcome.request.llm_request.instructions[0].content,
                    vec![switchyard_protocol::ContentBlock::Text {
                        text: prompt.into()
                    }]
                );
                state = outcome.state;
            }
            assert_eq!(recorder.judge_calls(), 4);
        }
        Ok(())
    }

    #[test]
    fn rejects_every_request_as_a_trigger() {
        for judge in [
            CompositeJudgeConfig::Capability(TaskClassifierConfig::default()),
            CompositeJudgeConfig::Custom(CustomClassifierConfig::new(
                "Choose a tier",
                serde_json::json!({"type": "object"}),
                crate::CustomClassifierPolicy::target_selector("/decision/target"),
            )),
        ] {
            let error = router_with_judge(judge)
                .err()
                .expect("every_request must be rejected for both classifier modes");
            assert!(matches!(error, LibsyError::AlgorithmError { message }
                if message == "composite: classify_trigger must be user_turn or new_session"));
        }
    }

    fn custom_judge(trigger: ClassifyTrigger) -> CompositeJudgeConfig {
        let mut config = CustomClassifierConfig::new(
            "Select a tier",
            serde_json::json!({"type": "object"}),
            crate::CustomClassifierPolicy::target_selector("/decision/target"),
        );
        config.classify_trigger = trigger;
        CompositeJudgeConfig::Custom(config)
    }

    #[tokio::test]
    async fn a_failed_session_judgment_retains_the_configured_stage_default() -> Result<()> {
        for custom in [false, true] {
            for (mode, expected) in [
                (PickerMode::EfficientFirst, "weak"),
                (PickerMode::CapableFirst, "strong"),
            ] {
                let judge = if custom {
                    custom_judge(ClassifyTrigger::NewSession)
                } else {
                    CompositeJudgeConfig::Capability(TaskClassifierConfig {
                        classify_trigger: ClassifyTrigger::NewSession,
                        ..Default::default()
                    })
                };
                let router = Arc::new(CompositeRouter::new(
                    judge,
                    StageRouterConfig::new(mode, 0.5),
                    StageRouterConfig::new(PickerMode::CapableFirst, 0.0),
                )?);
                let calls = Arc::new(Mutex::new(0));
                let serve = {
                    let calls = calls.clone();
                    move |target: ModelId, _request: Request| {
                        let completion = if target.as_str() == JUDGE {
                            *calls.lock() += 1;
                            "not JSON".to_string()
                        } else {
                            target.to_string()
                        };
                        async move { Ok(crate::core::testing::reply(completion)) }
                    }
                };
                for request in [
                    user_turn_request(),
                    turn_request(false),
                    user_turn_request(),
                ] {
                    let (selected, _) = test_drive_with_models(
                        router.clone(),
                        request,
                        runtime_models(),
                        serve.clone(),
                    )
                    .await?;
                    assert_eq!(selected.as_str(), expected);
                }
                assert_eq!(
                    *calls.lock(),
                    1,
                    "new_session must retain a failed judgment"
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_custom_judge_sets_the_tier_and_retains_it_on_failure() -> Result<()> {
        let router = router_with_judge(custom_judge(ClassifyTrigger::UserTurn))?;
        let replies = Arc::new(Mutex::new(
            [
                Some(r#"{"decision":{"target":"capable"}}"#),
                None,
                Some("not JSON"),
                Some(r#"{"decision":{"target":"efficient"}}"#),
            ]
            .into_iter(),
        ));
        let serve = {
            let replies = replies.clone();
            move |target: ModelId, _request: Request| {
                let completion = if target.as_str() == JUDGE {
                    replies
                        .lock()
                        .next()
                        .expect("unexpected judge call")
                        .map(str::to_string)
                } else {
                    Some(target.to_string())
                };
                async move {
                    completion
                        .map(crate::core::testing::reply)
                        .ok_or_else(|| LlmClientError::General("judge unavailable".into()))
                }
            }
        };
        for (request, expected) in [
            (user_turn_request(), "strong"),
            (turn_request(false), "strong"),
            (user_turn_request(), "strong"),
            (user_turn_request(), "strong"),
            (user_turn_request(), "weak"),
        ] {
            let (selected, _) =
                test_drive_with_models(router.clone(), request, runtime_models(), serve.clone())
                    .await?;
            assert_eq!(selected.as_str(), expected);
        }
        assert!(replies.lock().next().is_none());
        Ok(())
    }

    /// A route may point its judge at the same target it serves capable turns on.
    /// The tier then cannot be recovered by looking the served model up in the
    /// runtime groups — one id, two categories — so it comes off the verdict itself.
    #[tokio::test]
    async fn a_judge_sharing_the_capable_model_still_latches_the_tier() -> Result<()> {
        let models: HashMap<Category, Vec<ModelId>> = [
            (Category::Judge, vec![ModelId::from("strong")]),
            (Category::Capable, vec![ModelId::from("strong")]),
            (Category::Efficient, vec![ModelId::from("weak")]),
            (
                Category::Any,
                vec![ModelId::from("strong"), ModelId::from("weak")],
            ),
        ]
        .into();
        // The judge runs first as a request-side processor, so the opening call is its own.
        let calls = Arc::new(Mutex::new(0u32));
        let serve = {
            let calls = Arc::clone(&calls);
            move |target: ModelId, _request: Request| {
                let calls = Arc::clone(&calls);
                async move {
                    let mut calls = calls.lock();
                    *calls += 1;
                    let completion = if *calls == 1 {
                        // p_solve below the threshold: the judge does not trust the
                        // efficient tier, so the verdict is capable.
                        r#"{"crux":"bounded task","primary_rule":"SUP-1","capability_boundary":"supported","p_solve":0.1}"#.to_string()
                    } else {
                        target.to_string()
                    };
                    Ok(crate::core::testing::reply(completion))
                }
            }
        };
        let router = router()?;

        test_drive_with_models(
            router.clone(),
            user_turn_request(),
            models.clone(),
            serve.clone(),
        )
        .await?;
        // A tool step is not a user turn, so nothing re-judges and the latched tier decides.
        let (selected, _) =
            test_drive_with_models(router, turn_request(false), models, serve).await?;

        assert_eq!(selected, ModelId::from("strong"));
        Ok(())
    }

    #[tokio::test]
    async fn a_session_without_an_id_keys_on_the_message_hash() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        *recorder.judge_p_solve.lock() = 0.1;
        let router = hash_keyed_router()?;

        test_drive_with_models(
            router.clone(),
            unkeyed(user_turn_request()),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        test_drive_with_models(
            router.clone(),
            unkeyed(turn_request(false)),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        assert_eq!(
            recorder.judge_calls(),
            1,
            "a tool step is not a user turn, session id or not"
        );
        assert_eq!(
            recorder.routed()[1].target,
            "strong",
            "and the tier survives the tool step"
        );
        Ok(())
    }

    #[tokio::test]
    async fn the_judge_sets_the_tier_once_a_turn_and_the_signals_run_within_it() -> Result<()> {
        let recorder = Arc::new(Recorder::default());
        *recorder.judge_p_solve.lock() = 0.1;
        let router = router()?;

        test_drive_with_models(
            router.clone(),
            user_turn_request(),
            runtime_models(),
            recorder.serve(),
        )
        .await?;
        test_drive_with_models(
            router.clone(),
            turn_request(false),
            runtime_models(),
            recorder.serve(),
        )
        .await?;

        let routed = recorder.routed();
        assert_eq!(
            routed[0].target, "strong",
            "a quiet turn falls open to the verdict"
        );
        assert_eq!(
            routed[1].target, "strong",
            "which holds across the tool steps after it"
        );
        assert_eq!(
            recorder.judge_calls(),
            1,
            "a tool step is not a new user turn"
        );
        Ok(())
    }

    #[tokio::test]
    async fn caller_state_carries_the_judged_tier_without_a_session_id() -> Result<()> {
        for trigger in [ClassifyTrigger::UserTurn, ClassifyTrigger::NewSession] {
            let recorder = Arc::new(Recorder::default());
            *recorder.judge_p_solve.lock() = 0.1;
            let router = router_with_trigger(trigger)?;
            let run = |request, state| {
                crate::core::testing::test_drive_with_state(
                    router.clone(),
                    request,
                    runtime_models(),
                    state,
                    recorder.serve(),
                )
            };

            let first = run(unkeyed(user_turn_request()), State::default()).await?;
            assert_eq!(first.selected_model_id()?, &ModelId::from("strong"));

            let continued = run(unkeyed(turn_request(false)), first.state).await?;
            assert_eq!(continued.selected_model_id()?, &ModelId::from("strong"));
            assert_eq!(
                continued.metadata.and_then(|m| m.evidence),
                Some(serde_json::json!({"source": "retained"}))
            );
            assert_eq!(recorder.judge_calls(), 1, "{trigger:?}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn composite_with_three_target_pool_routes_neutral_signals_to_middle() -> Result<()> {
        let pool = crate::TargetPool::new(
            vec![
                ModelId::from("weak"),
                ModelId::from("middle"),
                ModelId::from("strong"),
            ],
            vec![],
        )?;
        let mut ef = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        ef.pool = Some(pool.clone());
        let mut cf = StageRouterConfig::new(PickerMode::CapableFirst, 0.5);
        cf.pool = Some(pool);
        let router = Arc::new(CompositeRouter::new(
            CompositeJudgeConfig::Capability(TaskClassifierConfig {
                classify_trigger: ClassifyTrigger::UserTurn,
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig::default()),
                ..TaskClassifierConfig::default()
            }),
            ef,
            cf,
        )?);
        let mut models = runtime_models();
        models.insert(
            Category::Any,
            vec![
                ModelId::from("weak"),
                ModelId::from("middle"),
                ModelId::from("strong"),
            ],
        );
        let recorder = Arc::new(Recorder::default());
        *recorder.judge_p_solve.lock() = 0.9;

        // First request is a user turn -> outer judge picks EF profile, resets signals -> fall open to weak.
        let (first, _) = test_drive_with_models(
            router.clone(),
            user_turn_request(),
            models.clone(),
            recorder.serve(),
        )
        .await?;
        assert_eq!(first.as_str(), "weak");

        // Second request is a neutral tool step -> pool resolves 0.5 to middle.
        let (second, _) =
            test_drive_with_models(router, turn_request(false), models, recorder.serve()).await?;
        assert_eq!(second.as_str(), "middle");
        assert_eq!(recorder.judge_calls(), 1);
        Ok(())
    }

    #[test]
    fn composite_rejects_three_target_pool_with_binary_profile_fallback_at_construction() {
        let pool = crate::TargetPool::new(
            vec![
                ModelId::from("weak"),
                ModelId::from("middle"),
                ModelId::from("strong"),
            ],
            vec![],
        )
        .unwrap();
        let mut ef = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        ef.pool = Some(pool.clone());
        let mut cf = StageRouterConfig::new(PickerMode::CapableFirst, 0.5);
        cf.pool = Some(pool);
        cf.llm_fallback = Some(crate::LlmFallback {
            target: None,
            config: TaskClassifierConfig::default(),
        });
        assert!(
            CompositeRouter::new(
                CompositeJudgeConfig::Capability(TaskClassifierConfig {
                    classify_trigger: ClassifyTrigger::UserTurn,
                    judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig::default()),
                    ..TaskClassifierConfig::default()
                }),
                ef,
                cf,
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn composite_with_four_target_pool_applies_adjacent_fallback_per_profile() -> Result<()> {
        let pool = crate::TargetPool::new(
            vec![
                ModelId::from("luna"),
                ModelId::from("terra"),
                ModelId::from("sol"),
                ModelId::from("astra"),
            ],
            vec![],
        )?;
        let mut ef = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        ef.pool = Some(pool.clone());
        let mut cf = StageRouterConfig::new(PickerMode::CapableFirst, 0.5);
        cf.pool = Some(pool);
        let router = Arc::new(CompositeRouter::new(
            CompositeJudgeConfig::Capability(TaskClassifierConfig {
                classify_trigger: ClassifyTrigger::UserTurn,
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.5,
                    ..LlmCapabilityConfig::default()
                }),
                ..TaskClassifierConfig::default()
            }),
            ef,
            cf,
        )?);
        let models: HashMap<Category, Vec<ModelId>> = [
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
        ]
        .into();
        let recorder = Arc::new(Recorder::default());

        for (p_solve, opening_expected, tool_expected) in
            [(0.9, "luna", "terra"), (0.1, "astra", "sol")]
        {
            *recorder.judge_p_solve.lock() = p_solve;
            let (opening, _) = test_drive_with_models(
                router.clone(),
                user_turn_request(),
                models.clone(),
                recorder.serve(),
            )
            .await?;
            assert_eq!(opening.as_str(), opening_expected);

            let (tool_turn, _) = test_drive_with_models(
                router.clone(),
                turn_request(false),
                models.clone(),
                recorder.serve(),
            )
            .await?;
            assert_eq!(tool_turn.as_str(), tool_expected);
        }
        assert_eq!(recorder.judge_calls(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn caller_state_shares_tier_across_instances_even_with_session_id() -> Result<()> {
        for trigger in [ClassifyTrigger::UserTurn, ClassifyTrigger::NewSession] {
            let recorder = Arc::new(Recorder::default());
            *recorder.judge_p_solve.lock() = 0.1;
            let pod_a = router_with_trigger(trigger)?;
            let pod_b = router_with_trigger(trigger)?;

            let first = crate::core::testing::test_drive_with_host_state(
                pod_a,
                user_turn_request(),
                runtime_models(),
                State::default(),
                recorder.serve(),
            )
            .await?;
            assert_eq!(first.selected_model_id()?, &ModelId::from("strong"));

            let continued = crate::core::testing::test_drive_with_host_state(
                pod_b,
                turn_request(false),
                runtime_models(),
                first.state,
                recorder.serve(),
            )
            .await?;
            assert_eq!(continued.selected_model_id()?, &ModelId::from("strong"));
            assert_eq!(recorder.judge_calls(), 1, "{trigger:?}");
        }

        let pod_a = router_with_trigger(ClassifyTrigger::NewSession)?;
        let pod_b = router_with_trigger(ClassifyTrigger::NewSession)?;
        let bad_judge_calls = Arc::new(Mutex::new(0));
        let bad_serve = {
            let calls = bad_judge_calls.clone();
            move |target: ModelId, _request: Request| {
                let completion = if target.as_str() == JUDGE {
                    *calls.lock() += 1;
                    "not JSON".to_string()
                } else {
                    target.to_string()
                };
                async move { Ok(crate::core::testing::reply(completion)) }
            }
        };
        let first = crate::core::testing::test_drive_with_host_state(
            pod_a,
            user_turn_request(),
            runtime_models(),
            State::default(),
            bad_serve,
        )
        .await?;
        assert_eq!(first.selected_model_id()?, &ModelId::from("weak"));
        let recorder = Arc::new(Recorder::default());
        *recorder.judge_p_solve.lock() = 0.1;
        let second = crate::core::testing::test_drive_with_host_state(
            pod_b,
            user_turn_request(),
            runtime_models(),
            first.state,
            recorder.serve(),
        )
        .await?;
        assert_eq!(second.selected_model_id()?, &ModelId::from("weak"));
        assert_eq!(*bad_judge_calls.lock(), 1);
        assert_eq!(recorder.judge_calls(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn caller_state_isolates_tier_and_profile_holds_across_bindings() -> Result<()> {
        let mut efficient = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        efficient.hold_turns = 2;
        let mut capable = StageRouterConfig::new(PickerMode::CapableFirst, 0.0);
        capable.hold_turns = 2;
        let router = Arc::new(CompositeRouter::new(
            CompositeJudgeConfig::Capability(TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.5,
                    ..LlmCapabilityConfig::default()
                }),
                classify_trigger: ClassifyTrigger::NewSession,
                ..Default::default()
            }),
            efficient,
            capable,
        )?);
        let recorder = Arc::new(Recorder::default());
        *recorder.judge_p_solve.lock() = 0.9;
        let opening = crate::core::testing::test_drive_with_host_state(
            router.clone(),
            user_turn_request(),
            runtime_models(),
            State::default(),
            recorder.serve(),
        )
        .await?;
        assert_eq!(opening.selected_model_id()?, &ModelId::from("weak"));
        let first = crate::core::testing::test_drive_with_host_state(
            router.clone(),
            turn_request(true),
            runtime_models(),
            opening.state.clone(),
            recorder.serve(),
        )
        .await?;
        assert_eq!(first.selected_model_id()?, &ModelId::from("strong"));

        let alt_models: HashMap<Category, Vec<ModelId>> = [
            (Category::Judge, vec![ModelId::from(JUDGE)]),
            (Category::Efficient, vec![ModelId::from("alt-weak")]),
            (Category::Capable, vec![ModelId::from("alt-strong")]),
            (
                Category::Any,
                vec![ModelId::from("alt-strong"), ModelId::from("alt-weak")],
            ),
        ]
        .into();
        let switched = crate::core::testing::test_drive_with_host_state(
            router,
            user_turn_request(),
            alt_models,
            first.state.clone(),
            recorder.serve(),
        )
        .await?;
        assert_eq!(switched.selected_model_id()?, &ModelId::from("alt-weak"));
        assert_eq!(recorder.judge_calls(), 2);

        let mut no_hold_eff = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        no_hold_eff.hold_turns = 0;
        no_hold_eff.capable_sticky = false;
        let mut no_hold_cap = StageRouterConfig::new(PickerMode::CapableFirst, 0.0);
        no_hold_cap.hold_turns = 0;
        no_hold_cap.capable_sticky = false;
        let reconfigured = Arc::new(CompositeRouter::new(
            CompositeJudgeConfig::Capability(TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.5,
                    ..LlmCapabilityConfig::default()
                }),
                classify_trigger: ClassifyTrigger::NewSession,
                ..Default::default()
            }),
            no_hold_eff,
            no_hold_cap,
        )?);
        let reset = crate::core::testing::test_drive_with_host_state(
            reconfigured,
            turn_request(false),
            runtime_models(),
            first.state.clone(),
            recorder.serve(),
        )
        .await?;
        assert_eq!(reset.selected_model_id()?, &ModelId::from("weak"));

        let mut no_compaction_eff = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        no_compaction_eff.hold_turns = 2;
        no_compaction_eff.compaction_override = false;
        let mut same_cap = StageRouterConfig::new(PickerMode::CapableFirst, 0.0);
        same_cap.hold_turns = 2;
        let compaction_changed = Arc::new(CompositeRouter::new(
            CompositeJudgeConfig::Capability(TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.5,
                    ..LlmCapabilityConfig::default()
                }),
                classify_trigger: ClassifyTrigger::NewSession,
                ..Default::default()
            }),
            no_compaction_eff,
            same_cap,
        )?);
        let isolated = crate::core::testing::test_drive_with_host_state(
            compaction_changed,
            turn_request(false),
            runtime_models(),
            first.state.clone(),
            recorder.serve(),
        )
        .await?;
        assert_eq!(isolated.selected_model_id()?, &ModelId::from("weak"));

        let mut same_eff = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
        same_eff.hold_turns = 2;
        let mut same_cap2 = StageRouterConfig::new(PickerMode::CapableFirst, 0.0);
        same_cap2.hold_turns = 2;
        let stricter_judge = Arc::new(CompositeRouter::new(
            CompositeJudgeConfig::Capability(TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Llm(LlmCapabilityConfig {
                    base_threshold: 0.99,
                    ..LlmCapabilityConfig::default()
                }),
                classify_trigger: ClassifyTrigger::NewSession,
                ..Default::default()
            }),
            same_eff,
            same_cap2,
        )?);
        *recorder.judge_p_solve.lock() = 0.7;
        let rejudged = crate::core::testing::test_drive_with_host_state(
            stricter_judge,
            user_turn_request(),
            runtime_models(),
            opening.state,
            recorder.serve(),
        )
        .await?;
        assert_eq!(rejudged.selected_model_id()?, &ModelId::from("strong"));
        Ok(())
    }
}
