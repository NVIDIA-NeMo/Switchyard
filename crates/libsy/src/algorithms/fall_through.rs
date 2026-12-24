// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fall-through classifier routing: a composable [`Algorithm`] that routes each turn
//! through a processor chain and a classifier cascade.
//!
//! Each turn: request-side [`Processor`]s fold facts into the composition's state; the
//! first [`Classifier`] to score picks a target (its `argmax`). Processors can revise an
//! unserved, unlocked pick. All processors receive the same final [`Event::Decision`]
//! so they can bind state such as affinity.
//!
//! The default `FallThrough` carries no session registry. Stateful compositions share one
//! private [`State`] across turns with the same [`SessionKey`] (session ID and optional agent ID).
//! Requests without a session key run against the caller state on the [`Driver`].
//!
//! The selected target is offered first, then the rest of the category it was drawn from, then
//! every other runtime target. The consumer may fall through that ordered candidate list when a
//! model call fails.

use std::{
    collections::HashMap,
    sync::{Arc, Once, Weak},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use parking_lot::Mutex;
use tokio::sync::Mutex as AsyncMutex;

use crate::algorithms::util::prompts::{append_note, prepend_system_prompt};
use crate::core::algorithm::{self, Algorithm, AnswerSummary, Driver, SessionGuard};
use crate::core::classifier::{Classifier, Score};
use crate::core::processor::{Event, Processor};
use crate::core::state::State;
use crate::{LibsyError, Result, RoutingOutcome};
use switchyard_protocol::{Category, Metadata, ModelId, Request, Response, SessionKey};

struct SessionState {
    state: Arc<AsyncMutex<State>>,
    last_accessed: Instant,
}

type SessionStates = Mutex<HashMap<SessionKey, SessionState>>;

/// Upper bound on retained per-session states between periodic cleanup sweeps.
const MAX_SESSION_STATES: usize = 8192;

/// Delete sessions that have been inactive this long. Catches sessions that did not terminate
/// cleanly.
/// A user resuming a deleted session is not fatal. Algorithms will be missing some context
/// so may route less well for the first turn or two.
const SESSION_STATE_TTL: Duration = Duration::from_secs(60 * 60);

/// Run the expired session cleanup code this often.
const SESSION_CLEANUP_INTERVAL: Duration = Duration::from_secs(60 * 60);

/// Routes each request through its processors and classifiers. See the module docs.
pub struct FallThrough {
    name: String,
    processors: Vec<Arc<dyn Processor>>,
    classifiers: Vec<Arc<dyn Classifier>>,
    session_states: Option<Arc<SessionStates>>,
    cleanup_started: Once,
}

impl FallThrough {
    /// Creates an empty stateless router.
    pub fn new() -> Self {
        Self {
            name: "fall_through".to_string(),
            processors: Vec::new(),
            classifiers: Vec::new(),
            session_states: None,
            cleanup_started: Once::new(),
        }
    }

    /// Creates a router that retains one private [`State`] per session.
    pub fn new_with_state() -> Self {
        Self {
            name: "fall_through".to_string(),
            processors: Vec::new(),
            classifiers: Vec::new(),
            session_states: Some(Arc::new(Mutex::new(HashMap::new()))),
            cleanup_started: Once::new(),
        }
    }

    /// Sets the stable, low-cardinality telemetry name for this composition.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Appends a processor. Each hook runs in registration order.
    pub fn with_processor(mut self, processor: Arc<dyn Processor>) -> Self {
        self.processors.push(processor);
        self
    }

    /// Appends a classifier to the cascade.
    pub fn with_classifier(mut self, classifier: Arc<dyn Classifier>) -> Self {
        self.classifiers.push(classifier);
        self
    }

    /// Executes the processor and classifier sequence for wrappers and the trait entrypoint.
    pub(crate) async fn execute(&self, driver: Driver, request: Request) -> Result<RoutingOutcome> {
        let host_managed = driver.is_host_managed();
        let session_key = (!host_managed && self.session_states.is_some())
            .then(|| request.metadata.as_ref().and_then(Metadata::session_key))
            .flatten();
        if session_key.is_some() {
            self.start_cleanup_task();
        }
        let final_session_id = (!host_managed && self.session_states.is_some())
            .then(|| {
                request
                    .metadata
                    .as_ref()
                    .filter(|metadata| metadata.session_final == Some(true))
                    .and_then(|metadata| metadata.session_id.as_deref())
                    .filter(|id| !id.is_empty())
                    .map(str::to_string)
            })
            .flatten();
        let mut result = self.execute_session(driver, request, session_key).await;
        if let Some(session_id) = final_session_id.as_deref() {
            self.remove_session(session_id);
            if let Ok(outcome) = &mut result {
                outcome.take_session_guard();
            }
        }
        result
    }

    /// Starts one cleanup task on the first request handled by a stateful router.
    fn start_cleanup_task(&self) {
        let Some(states) = &self.session_states else {
            return;
        };
        let states = Arc::downgrade(states);
        self.cleanup_started.call_once(move || {
            drop(tokio::spawn(cleanup_inactive_sessions(states)));
        });
    }

    async fn execute_session(
        &self,
        driver: Driver,
        request: Request,
        session_key: Option<SessionKey>,
    ) -> Result<RoutingOutcome> {
        // The request is threaded mutably through the whole fold: any component may rewrite
        // it, later components see the rewrite, and the final value reaches the model.
        let mut request = request;
        let unkeyed_subagent = request.metadata.as_ref().is_some_and(|metadata| {
            metadata.is_subagent && metadata.agent_id.as_deref().is_none_or(str::is_empty)
        });
        let session_state = session_key.and_then(|key| self.session_state(key));
        let (score, served, prompts) = if driver.is_host_managed() && unkeyed_subagent {
            let mut ephemeral = State::default();
            let (score, served) = self.route(&mut ephemeral, &driver, &mut request).await?;
            (score, served, std::mem::take(&mut ephemeral.target_prompts))
        } else {
            match &session_state {
                Some(state) => {
                    let mut state = state.lock().await;
                    let (score, served) = self.route(&mut state, &driver, &mut request).await?;
                    (score, served, std::mem::take(&mut state.target_prompts))
                }
                None => {
                    let mut state = driver.take_state();
                    let (score, served) = self.route(&mut state, &driver, &mut request).await?;
                    let prompts = std::mem::take(&mut state.target_prompts);
                    driver.set_state(state);
                    (score, served, prompts)
                }
            }
        };

        tracing::info!(algorithm=self.name, target=%score.target, confidence=score.confidence, "Model selected");

        // A classifier that already called a model — because deciding required one, and that
        // call also answers the turn — hands its response back here, so the turn is not paid
        // for twice.
        // Nothing reads it on the way out: streamed or buffered, it reaches the caller
        // untouched.
        let target = score.target;
        let mut outcome = match served {
            Some(response) => RoutingOutcome::answered(target, request, response),
            None => {
                // The rest of the category the decision came from leads: those are the
                // alternatives to the model the classifier picked, in the order it ranked
                // them. Every other runtime target follows as a last resort, so a route
                // whose category holds one model still fails over to the other tier.
                let chosen = driver.models_for(score.category.as_ref().unwrap_or(&Category::Any));
                let mut fallback_models: Vec<ModelId> = Vec::new();
                for candidate in chosen.iter().chain(driver.models_for(&Category::Any)) {
                    if *candidate != target && !fallback_models.contains(candidate) {
                        fallback_models.push(candidate.clone());
                    }
                }
                let mut outcome = RoutingOutcome::route_to(target, fallback_models, request);
                if !prompts.is_empty() {
                    for target in outcome.selected_model_ids.iter().skip(1) {
                        let mut request = outcome.request.clone();
                        request.llm_request.model = Some(target.to_string());
                        if let Some(prompt) = prompts.get(target) {
                            prepend_system_prompt(&mut request.llm_request, prompt);
                        }
                        outcome.candidate_requests.insert(target.clone(), request);
                    }
                    if let Some(prompt) = prompts.get(&outcome.selected_model_ids[0]) {
                        prepend_system_prompt(&mut outcome.request.llm_request, prompt);
                    }
                }
                outcome
            }
        };
        if let Some(state) = session_state {
            outcome = outcome.with_session_guard(SessionGuard::new(state));
        }
        Ok(outcome)
    }

    /// Drops retained routing state for `session_id`, including any sub-agents under it.
    ///
    /// The host protocol defines `session_final` as a session-wide completion signal, so
    /// any request in the session carrying `session_final = true` clears the whole session.
    fn remove_session(&self, session_id: &str) {
        if let Some(states) = &self.session_states {
            states.lock().retain(|key, _| key.session_id != session_id);
        }
    }

    /// Looks up live state for feedback, renewing its idle TTL, without creating
    /// a missing session.
    fn existing_session(&self, session_key: &SessionKey) -> Option<Arc<AsyncMutex<State>>> {
        let mut states = self.session_states.as_ref()?.lock();
        let entry = states.get_mut(session_key)?;
        entry.last_accessed = Instant::now();
        Some(Arc::clone(&entry.state))
    }

    /// Returns this session key's retained state without holding the registry lock.
    fn session_state(&self, session_key: SessionKey) -> Option<Arc<AsyncMutex<State>>> {
        let states = self.session_states.as_ref()?;
        let mut states = states.lock();
        let now = Instant::now();
        if let Some(session) = states.get_mut(&session_key) {
            session.last_accessed = now;
            return Some(Arc::clone(&session.state));
        }
        if !evict_for_capacity(&mut states, now, SESSION_STATE_TTL, MAX_SESSION_STATES) {
            return None;
        }
        let state = Arc::new(AsyncMutex::new(State::default()));
        states.insert(
            session_key,
            SessionState {
                state: Arc::clone(&state),
                last_accessed: now,
            },
        );
        Some(state)
    }

    pub(crate) async fn route(
        &self,
        state: &mut State,
        driver: &Driver,
        request: &mut Request,
    ) -> Result<(Score, Option<Response>)> {
        // 1. Processor chain accumulates request-side facts into the composition's state.
        //    The driver is offered here so a processor may consult a model first.
        for processor in &self.processors {
            let event = Event::Request { request, driver };
            processor.process(state, event).await?;
        }

        // 2. Fall through the cascade: the first classifier to score decides (argmax). The
        //    per-request driver is offered to each — driver-backed classifiers use it.
        let mut routed = None;
        for classifier in &self.classifiers {
            let (scores, response) = classifier.score(state, request, driver).await?;
            if let Some(score) = scores.argmax(false)? {
                // Only the deciding classifier's response answers the turn; an abstaining
                // classifier selected nothing for it to be the answer to.
                routed = Some((score, response));
                break;
            }
        }
        let Some((mut score, served)) = routed else {
            return Err(LibsyError::AlgorithmError {
                message: "every classifier abstained".to_string(),
            });
        };

        if served.is_none() && !score.target_locked {
            for processor in &self.processors {
                processor.revise_pick(state, request, driver, &mut score);
            }
        }
        // Discard the classifier's handoff note if its target no longer answers this turn.
        let note = state.pick_note.take();
        if served.is_none()
            && let Some((target, note)) = note
            && target == score.target
        {
            append_note(&mut request.llm_request, &note);
        }

        algorithm::ensure_model_is_target(driver.models_for(&Category::Any), &score.target)?;

        // Bind affinity, holds, and prompts only after the final target is known.
        for processor in &self.processors {
            let event = Event::Decision {
                request,
                selected_model_id: &score.target,
                category: score.category.clone(),
                driver,
            };
            processor.process(state, event).await?;
        }

        Ok((score, served))
    }
}

async fn cleanup_inactive_sessions(states: Weak<SessionStates>) {
    let start = tokio::time::Instant::now() + SESSION_CLEANUP_INTERVAL;
    let mut interval = tokio::time::interval_at(start, SESSION_CLEANUP_INTERVAL);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        interval.tick().await;
        let Some(states) = states.upgrade() else {
            break;
        };
        remove_inactive_sessions(&states, Instant::now(), SESSION_STATE_TTL);
    }
}

fn is_live_session(session: &SessionState, now: Instant, ttl: Duration) -> bool {
    // The registry owns one strong reference. Any others belong to active requests,
    // which keep this state pinned until their reply is recorded or the request is cancelled.
    Arc::strong_count(&session.state) > 1
        || now.saturating_duration_since(session.last_accessed) < ttl
}

fn remove_inactive_sessions(states: &SessionStates, now: Instant, ttl: Duration) {
    states
        .lock()
        .retain(|_, session| is_live_session(session, now, ttl));
}

/// Ensures room for one new entry without evicting sessions that have requests in flight.
/// Returns `false` when every slot is held by an active request.
fn evict_for_capacity(
    states: &mut HashMap<SessionKey, SessionState>,
    now: Instant,
    ttl: Duration,
    max_sessions: usize,
) -> bool {
    if states.len() < max_sessions {
        return true;
    }
    states.retain(|_, session| is_live_session(session, now, ttl));
    if states.len() < max_sessions {
        return true;
    }
    let victim = states
        .iter()
        .filter(|(_, session)| Arc::strong_count(&session.state) == 1)
        .min_by_key(|(_, session)| session.last_accessed)
        .map(|(key, _)| key.clone());
    if let Some(victim) = victim {
        tracing::debug!(
            session_id = victim.session_id.as_str(),
            agent_id = victim.agent_id.as_deref(),
            max_sessions,
            "evicted least-recently-accessed session state at capacity"
        );
        states.remove(&victim);
        true
    } else {
        tracing::warn!(
            max_sessions,
            "session state registry is full of active requests; routing request without retained state"
        );
        false
    }
}

#[async_trait]
impl Algorithm for FallThrough {
    fn name(&self) -> &str {
        &self.name
    }

    async fn route(self: Arc<Self>, driver: Driver, request: Request) -> Result<RoutingOutcome> {
        self.execute(driver, request).await
    }

    fn tracks_answers(&self) -> bool {
        self.session_states.is_some()
            && self
                .classifiers
                .iter()
                .any(|classifier| classifier.tracks_answers())
    }

    fn supports_host_state(&self) -> bool {
        !self.tracks_answers()
            && !(self.session_states.is_some()
                && self
                    .processors
                    .iter()
                    .any(|processor| processor.tracks_calls()))
    }

    /// Collects calls only for stateful routes with a processor that uses the history.
    fn tracks_calls(&self, _request: &Request) -> bool {
        self.session_states.is_some()
            && self
                .processors
                .iter()
                .any(|processor| processor.tracks_calls())
    }

    /// Appends a completed call to its session's history. Late reports cannot
    /// recreate an expired session.
    async fn observe_call(
        &self,
        session_key: &SessionKey,
        mut call: switchyard_costs::session::SessionCall,
    ) {
        let Some(state) = self.existing_session(session_key) else {
            return;
        };
        call.strip_payload();
        let session_id = session_key.session_id.as_str();
        let mut state = state.lock().await;
        let session = state.session.get_or_insert_with(|| {
            switchyard_costs::session::SessionState::new_without_trajectory(
                session_key.session_id.clone(),
                Vec::new(),
            )
        });
        if let Err(error) = session.append_call(call) {
            tracing::warn!(session_id, %error, "dropped a completed call");
        }
    }

    async fn observe_answer(&self, session_key: &SessionKey, answer: AnswerSummary) {
        let Some(state) = self.existing_session(session_key) else {
            return;
        };
        let mut state = state.lock().await;
        for classifier in &self.classifiers {
            classifier.observe_answer(&mut state, answer);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::llm_class::DefaultCategoryClassifier;
    use crate::algorithms::util::prompts;
    use crate::core::testing::{Serve, category_models, echo, reply, test_drive_with_models};
    use crate::{Classification, StateValue};
    use switchyard_protocol::{LlmRequest, Message, Metadata, Role, completion_text, text_request};

    #[derive(Debug, thiserror::Error)]
    #[error("{0}")]
    struct TestError(&'static str);

    fn test_error(message: &'static str) -> LibsyError {
        LibsyError::external("test", TestError(message))
    }

    // --- fixtures ----------------------------------------------------------------------

    /// Echoes the routed model name, capturing the request it was handed so a test can
    /// assert on what actually reached the model.
    fn capturing(into: Arc<Mutex<Option<Request>>>) -> impl Serve {
        move |target: ModelId, request: Request| {
            let into = Arc::clone(&into);
            async move {
                *into.lock() = Some(request);
                Ok(reply(target))
            }
        }
    }

    const NOTE: &str = "the previous model was stalling";

    fn target_set(names: &[&str]) -> Vec<ModelId> {
        names.iter().map(|name| ModelId::from(*name)).collect()
    }

    /// A classifier that emits fixed scores (empty = abstain).
    struct FixedClassifier(Vec<Score>);

    #[async_trait]
    impl Classifier for FixedClassifier {
        async fn score(
            &self,
            _state: &mut State,
            _request: &mut Request,
            _driver: &Driver,
        ) -> Result<(Classification, Option<Response>)> {
            Ok((
                Classification::Scores(
                    self.0
                        .iter()
                        .map(|s| Score {
                            confidence: s.confidence,
                            target: s.target.clone(),
                            category: None,
                            target_locked: false,
                        })
                        .collect(),
                ),
                None,
            ))
        }
    }

    fn score(target: &str, confidence: f64) -> Score {
        Score {
            confidence,
            target: ModelId::from(target),
            category: None,
            target_locked: false,
        }
    }

    fn fixed(scores: Vec<Score>) -> Arc<dyn Classifier> {
        Arc::new(FixedClassifier(scores))
    }

    fn request() -> Request {
        Request {
            llm_request: LlmRequest {
                model: Some("auto".to_string()),
                messages: vec![Message::text(Role::User, "hi")],
                ..LlmRequest::default()
            },
            raw_request: None,
            metadata: Some(Metadata {
                session_id: Some("session-1".to_string()),
                ..Metadata::default()
            }),
        }
    }

    /// Drives a shared router with one request, returning the completion text and selection.
    async fn run_request(
        router: &Arc<FallThrough>,
        request: Request,
        serve: impl Serve,
    ) -> Result<(String, ModelId)> {
        let (selected_model, response) = test_drive_with_models(
            router.clone(),
            request,
            category_models(Category::Any, &["strong", "weak"]),
            serve,
        )
        .await?;
        let text = response
            .llm_response
            .into_agg()
            .await
            .map(|agg| completion_text(&agg))
            .map_err(|error| LibsyError::external("aggregating fall-through response", error))?;
        Ok((text, selected_model))
    }

    /// Drives a shared router through one turn in the default test session.
    async fn run_turn(router: &Arc<FallThrough>, serve: impl Serve) -> Result<(String, ModelId)> {
        run_request(router, request(), serve).await
    }

    /// Drives a fresh router through one turn with a specific `serve`.
    async fn run_with(router: FallThrough, serve: impl Serve) -> Result<(String, ModelId)> {
        run_turn(&Arc::new(router), serve).await
    }

    #[tokio::test]
    async fn a_served_answer_reaches_only_its_existing_session() -> Result<()> {
        struct AnswerAware;
        #[async_trait]
        impl Classifier for AnswerAware {
            async fn score(
                &self,
                state: &mut State,
                _request: &mut Request,
                _driver: &Driver,
            ) -> Result<(Classification, Option<Response>)> {
                let target = if state.extra.get("answered") == Some(&StateValue::Bool(true)) {
                    "strong"
                } else {
                    "weak"
                };
                Ok((Classification::Scores(vec![score(target, 1.0)]), None))
            }
            fn tracks_answers(&self) -> bool {
                true
            }

            fn observe_answer(&self, state: &mut State, answer: AnswerSummary) {
                state
                    .extra
                    .insert("answered".into(), StateValue::Bool(answer.final_reply));
            }
        }
        assert!(!FallThrough::new_with_state().tracks_answers());
        assert!(
            !FallThrough::new()
                .with_classifier(Arc::new(AnswerAware))
                .tracks_answers()
        );
        let router = Arc::new(FallThrough::new_with_state().with_classifier(Arc::new(AnswerAware)));
        assert!(router.tracks_answers());
        let (before, _) = run_turn(&router, echo()).await?;
        router
            .observe_answer(
                &SessionKey::new("unknown", None),
                AnswerSummary { final_reply: true },
            )
            .await;
        let (unknown, _) = run_turn(&router, echo()).await?;
        router
            .observe_answer(
                &SessionKey::new("session-1", None),
                AnswerSummary { final_reply: true },
            )
            .await;
        let (after, _) = run_turn(&router, echo()).await?;
        assert_eq!(
            (before.as_str(), unknown.as_str(), after.as_str()),
            ("weak", "weak", "strong")
        );
        assert_eq!(router.session_states.as_ref().unwrap().lock().len(), 1);
        Ok(())
    }

    // --- tests -------------------------------------------------------------------------

    #[tokio::test]
    async fn a_note_reaches_the_model_in_the_conversation() -> Result<()> {
        // Appends a note to every outbound request, the way a router would on a turn it
        // wants to explain.
        struct Noting;

        #[async_trait]
        impl Processor for Noting {
            async fn process(&self, _state: &mut State, event: Event<'_>) -> Result<()> {
                if let Event::Decision { request, .. } = event {
                    prompts::append_note(&mut request.llm_request, NOTE);
                }
                Ok(())
            }
        }

        let captured = Arc::new(Mutex::new(None));
        let router = FallThrough::new()
            .with_processor(Arc::new(Noting))
            .with_classifier(Arc::new(DefaultCategoryClassifier(Category::Any)));

        test_drive_with_models(
            Arc::new(router),
            Request {
                llm_request: text_request(Some("auto".to_string()), "fix the build"),
                raw_request: None,
                metadata: None,
            },
            category_models(Category::Any, &["capable", "efficient"]),
            capturing(Arc::clone(&captured)),
        )
        .await?;
        let request = captured
            .lock()
            .take()
            .ok_or_else(|| LibsyError::external("test", TestError("the model was never called")))?;
        let messages: Vec<String> = request
            .llm_request
            .messages
            .iter()
            .filter_map(|message| message.text_content("|"))
            .collect();

        assert_eq!(
            messages,
            vec!["fix the build".to_string(), NOTE.to_string()]
        );
        assert!(
            request.llm_request.instructions.is_empty(),
            "a note is not an instruction"
        );
        Ok(())
    }

    #[tokio::test]
    async fn the_selected_category_leads_the_candidate_list() -> Result<()> {
        use futures::StreamExt;

        // The decision came from `capable`, so the rest of that category is tried before
        // the models it does not contain.
        let router = Arc::new(
            FallThrough::new()
                .with_classifier(Arc::new(DefaultCategoryClassifier(Category::Capable))),
        );
        let models = crate::RuntimeModels::new(
            [
                (Category::Capable, target_set(&["premium", "reasoning"])),
                (Category::Any, target_set(&["fast", "premium", "reasoning"])),
            ]
            .into(),
        );

        let stream = router.run_stream(request(), Arc::new(models), State::default());
        tokio::pin!(stream);
        while let Some(step) = stream.next().await {
            if let crate::Step::Done(outcome) = step? {
                assert_eq!(
                    outcome.selected_model_ids,
                    target_set(&["premium", "reasoning", "fast"])
                );
                return Ok(());
            }
        }
        Err(test_error("expected a Done step"))
    }

    #[tokio::test]
    async fn selected_target_leads_the_ordered_candidate_list() -> Result<()> {
        use futures::StreamExt;

        let router = Arc::new(FallThrough::new().with_classifier(fixed(vec![score("mid", 0.9)])));

        let models = category_models(Category::Any, &["weak", "mid", "strong"]);
        let stream = router.run_stream(request(), Arc::new(models.into()), State::default());
        tokio::pin!(stream);
        while let Some(step) = stream.next().await {
            if let crate::Step::Done(outcome) = step? {
                assert_eq!(
                    outcome.selected_model_ids,
                    target_set(&["mid", "weak", "strong"])
                );
                assert_eq!(outcome.request.llm_request.model.as_deref(), Some("mid"));
                assert!(outcome.response.is_none());
                return Ok(());
            }
        }
        Err(test_error("expected a Done step"))
    }

    #[tokio::test]
    async fn argmax_picks_the_highest_confidence_target() -> Result<()> {
        let router = FallThrough::new()
            .with_classifier(fixed(vec![score("weak", 0.2), score("strong", 0.9)]));
        let (model, selected_model) = run_with(router, echo()).await?;
        assert_eq!(model, "strong");
        assert_eq!(selected_model, "strong");
        Ok(())
    }

    #[tokio::test]
    async fn falls_through_the_first_abstaining_classifier() -> Result<()> {
        // First classifier abstains (empty); the second decides.
        let router = FallThrough::new()
            .with_classifier(fixed(vec![]))
            .with_classifier(fixed(vec![score("weak", 1.0)]));
        let (model, _) = run_with(router, echo()).await?;
        assert_eq!(model, "weak");
        Ok(())
    }

    #[tokio::test]
    async fn first_deciding_classifier_wins_the_cascade() -> Result<()> {
        // The first classifier decides; the second is never consulted.
        let router = FallThrough::new()
            .with_classifier(fixed(vec![score("strong", 0.6)]))
            .with_classifier(fixed(vec![score("weak", 1.0)]));
        let (model, _) = run_with(router, echo()).await?;
        assert_eq!(model, "strong");
        Ok(())
    }

    #[tokio::test]
    async fn all_abstaining_is_an_error() -> Result<()> {
        let router = FallThrough::new().with_classifier(fixed(vec![]));
        let error = run_with(router, echo())
            .await
            .err()
            .ok_or_else(|| test_error("expected classifiers to abstain"))?;
        assert!(matches!(
            error,
            LibsyError::AlgorithmError { message } if message == "every classifier abstained"
        ));
        Ok(())
    }

    #[tokio::test]
    async fn processor_observes_request_then_decision() -> Result<()> {
        use parking_lot::Mutex;

        // Records which event kinds it saw, proving the replay order: the inbound
        // request, then the routing decision (which carries the request to the model).
        struct RecordingProcessor(Arc<Mutex<Vec<&'static str>>>);

        #[async_trait]
        impl Processor for RecordingProcessor {
            async fn process(&self, _state: &mut State, event: Event<'_>) -> Result<()> {
                let kind = match event {
                    Event::Request { .. } => "request",
                    Event::Decision { .. } => "decision",
                    _ => "other",
                };
                self.0.lock().push(kind);
                Ok(())
            }
        }

        let seen = Arc::new(Mutex::new(Vec::new()));
        let router = FallThrough::new()
            .with_processor(Arc::new(RecordingProcessor(seen.clone())))
            .with_classifier(fixed(vec![score("strong", 1.0)]));
        run_with(router, echo()).await?;

        assert_eq!(*seen.lock(), vec!["request", "decision"]);
        Ok(())
    }

    #[tokio::test]
    async fn a_rewrite_propagates_down_the_chain_and_into_the_model_call() -> Result<()> {
        use parking_lot::Mutex;

        /// Appends a marker message to the request it observes.
        struct Appender(&'static str);

        #[async_trait]
        impl Processor for Appender {
            async fn process(&self, _state: &mut State, event: Event<'_>) -> Result<()> {
                if let Event::Request { request, .. } = event {
                    request
                        .llm_request
                        .messages
                        .push(Message::text(Role::User, self.0));
                }
                Ok(())
            }
        }

        /// Records the marker trail it was handed, then appends its own — proving the
        /// classifier scored the processors' rewrite rather than the original request.
        struct TrailClassifier(Arc<Mutex<Vec<String>>>);

        #[async_trait]
        impl Classifier for TrailClassifier {
            async fn score(
                &self,
                _state: &mut State,
                request: &mut Request,
                _driver: &Driver,
            ) -> Result<(Classification, Option<Response>)> {
                *self.0.lock() = request
                    .llm_request
                    .messages
                    .iter()
                    .filter_map(|message| message.text_content(""))
                    .collect();
                request
                    .llm_request
                    .messages
                    .push(Message::text(Role::User, "classifier"));
                Ok((Classification::Scores(vec![score("strong", 1.0)]), None))
            }
        }

        let seen_by_classifier = Arc::new(Mutex::new(Vec::new()));
        let seen_by_model = Arc::new(Mutex::new(None));
        let router = FallThrough::new()
            .with_processor(Arc::new(Appender("first")))
            .with_processor(Arc::new(Appender("second")))
            .with_classifier(Arc::new(TrailClassifier(seen_by_classifier.clone())));

        run_turn(&Arc::new(router), capturing(seen_by_model.clone())).await?;

        // The classifier saw both processors' edits, in chain order, on top of the original.
        assert_eq!(*seen_by_classifier.lock(), vec!["hi", "first", "second"]);

        // ...and the request that reached the model carries the classifier's edit too.
        let routed = seen_by_model
            .lock()
            .take()
            .ok_or_else(|| test_error("the model was never called"))?;
        let trail: Vec<String> = routed
            .llm_request
            .messages
            .iter()
            .filter_map(|message| message.text_content(""))
            .collect();
        assert_eq!(trail, vec!["hi", "first", "second", "classifier"]);
        Ok(())
    }

    #[tokio::test]
    async fn state_is_shared_within_a_session_and_isolated_between_sessions() -> Result<()> {
        fn count(state: &State) -> u32 {
            match state.extra.get("count") {
                Some(StateValue::Count(n)) => *n,
                _ => 0,
            }
        }

        // Increments the session turn count on every request.
        struct CountingProcessor;

        #[async_trait]
        impl Processor for CountingProcessor {
            async fn process(&self, state: &mut State, event: Event<'_>) -> Result<()> {
                if let Event::Request { .. } = event {
                    let next = count(state) + 1;
                    state
                        .extra
                        .insert("count".to_string(), StateValue::Count(next));
                }
                Ok(())
            }
        }

        // Routes weak on a session's first turn and strong on later turns.
        struct ThresholdClassifier;

        #[async_trait]
        impl Classifier for ThresholdClassifier {
            async fn score(
                &self,
                state: &mut State,
                _request: &mut Request,
                _driver: &Driver,
            ) -> Result<(Classification, Option<Response>)> {
                let target = if count(state) >= 2 { "strong" } else { "weak" };
                Ok((Classification::Scores(vec![score(target, 1.0)]), None))
            }
        }

        let router = Arc::new(
            FallThrough::new_with_state()
                .with_processor(Arc::new(CountingProcessor))
                .with_classifier(Arc::new(ThresholdClassifier)),
        );

        let (turn1, _) = run_turn(&router, echo()).await?;
        let (subagent_turn1, _) = run_request(
            &router,
            Request {
                metadata: Some(Metadata {
                    session_id: Some("session-1".to_string()),
                    agent_id: Some("child-1".to_string()),
                    is_subagent: true,
                    ..Metadata::default()
                }),
                ..request()
            },
            echo(),
        )
        .await?;
        let (turn2, _) = run_turn(&router, echo()).await?;
        let final_request = Request {
            metadata: Some(Metadata {
                session_id: Some("session-1".to_string()),
                session_final: Some(true),
                ..Metadata::default()
            }),
            ..request()
        };
        let (final_turn, _) = run_request(&router, final_request, echo()).await?;
        let (restarted_session, _) = run_turn(&router, echo()).await?;
        let (second_session, _) = run_request(
            &router,
            Request {
                metadata: Some(Metadata {
                    session_id: Some("session-2".to_string()),
                    ..Metadata::default()
                }),
                ..request()
            },
            echo(),
        )
        .await?;
        let anonymous = Request {
            metadata: None,
            ..request()
        };
        let (anonymous1, _) = run_request(&router, anonymous.clone(), echo()).await?;
        let (anonymous2, _) = run_request(&router, anonymous, echo()).await?;

        assert_eq!(turn1, "weak");
        assert_eq!(subagent_turn1, "weak");
        assert_eq!(turn2, "strong");
        assert_eq!(final_turn, "strong");
        assert_eq!(restarted_session, "weak");
        assert_eq!(second_session, "weak");
        assert_eq!(anonymous1, "weak");
        assert_eq!(anonymous2, "weak");
        Ok(())
    }

    #[tokio::test]
    async fn final_session_is_removed_when_routing_fails() {
        let router = Arc::new(FallThrough::new_with_state());
        let final_request = Request {
            metadata: Some(Metadata {
                session_id: Some("session-1".to_string()),
                session_final: Some(true),
                ..Metadata::default()
            }),
            ..request()
        };

        let result = test_drive_with_models(
            router.clone(),
            final_request,
            category_models(Category::Any, &["strong"]),
            echo(),
        )
        .await;

        assert!(matches!(result, Err(LibsyError::AlgorithmError { .. })));
        let states = router
            .session_states
            .as_ref()
            .expect("stateful router has a session registry")
            .lock();
        assert!(!states.contains_key(&SessionKey::new("session-1", None)));
    }

    #[test]
    fn cleanup_removes_only_inactive_idle_sessions() {
        let router = FallThrough::new_with_state();
        let _active_state = router
            .session_state(SessionKey::new("session-1", None))
            .expect("session state was inserted");
        drop(router.session_state(SessionKey::new("session-2", None)));

        let states = router
            .session_states
            .as_ref()
            .expect("stateful router has a session registry");
        let now = Instant::now() + SESSION_STATE_TTL + Duration::from_secs(1);

        remove_inactive_sessions(states, now, SESSION_STATE_TTL);

        let states = states.lock();
        assert!(states.contains_key(&SessionKey::new("session-1", None)));
        assert!(!states.contains_key(&SessionKey::new("session-2", None)));
    }

    #[test]
    fn session_registry_is_bounded_by_max_session_states() {
        let router = FallThrough::new_with_state();
        for index in 0..=MAX_SESSION_STATES {
            drop(router.session_state(SessionKey::new(format!("session-{index}"), None)));
        }
        assert_eq!(
            router.session_states.as_ref().unwrap().lock().len(),
            MAX_SESSION_STATES
        );
    }

    #[tokio::test]
    async fn observe_call_strips_prompts_answers_and_headers() {
        let router = Arc::new(FallThrough::new_with_state());
        let session_key = SessionKey::new("session-1", None);
        let session_state = router
            .session_state(session_key.clone())
            .expect("session state was inserted");

        let mut llm_request = text_request(Some("strong".to_string()), "private user prompt");
        prepend_system_prompt(&mut llm_request, "system secret");
        let mut call =
            switchyard_costs::session::SessionCall::new(switchyard_observability::ObservedCall {
                outcome: switchyard_observability::ModelCallObservation {
                    selected_model: "provider-strong".into(),
                    is_success: true,
                    duration: Duration::from_millis(25),
                    usage: Some(switchyard_protocol::Usage {
                        input_tokens: Some(120),
                        output_tokens: Some(40),
                        ..Default::default()
                    }),
                },
                request: Arc::new(llm_request),
                response: Some(Arc::new(switchyard_protocol::text_response(
                    None,
                    "private assistant answer",
                ))),
            });
        call.request_metadata = Some(Metadata {
            session_id: Some("session-1".into()),
            agent_id: Some("agent-1".into()),
            turn_id: Some("turn-1".into()),
            http_headers: Some(
                [(
                    http::header::AUTHORIZATION,
                    http::HeaderValue::from_static("Bearer secret"),
                )]
                .into_iter()
                .collect(),
            ),
            ..Default::default()
        });
        call.response_metadata = Some(Metadata {
            served_model: Some("strong".into()),
            ..Default::default()
        });
        call.record_sent_request(512);

        router.observe_call(&session_key, call).await;

        let state = session_state.lock().await;
        let session = state.session.as_ref().expect("session history created");
        assert_eq!(session.calls().len(), 1);
        let stored = &session.calls()[0];
        assert_eq!(*stored.observed.request, LlmRequest::default());
        assert!(stored.observed.response.is_none());
        assert!(stored.annotations().events.is_empty());
        assert!(stored.annotations().states.is_empty());
        assert_eq!(stored.served_model().as_str(), "strong");
        assert_eq!(stored.sent_prompt_bytes(), Some(512));
        assert_eq!(stored.turn_id(), Some("turn-1"));
        let req_meta = stored
            .request_metadata
            .as_ref()
            .expect("request metadata retained");
        assert_eq!(req_meta.session_id.as_deref(), Some("session-1"));
        assert_eq!(req_meta.agent_id.as_deref(), Some("agent-1"));
        assert!(req_meta.http_headers.is_none());
    }

    #[tokio::test]
    async fn session_is_not_evicted_before_reply_is_observed() -> Result<()> {
        struct AnswerAware;
        #[async_trait]
        impl Classifier for AnswerAware {
            async fn score(
                &self,
                state: &mut State,
                _request: &mut Request,
                _driver: &Driver,
            ) -> Result<(Classification, Option<Response>)> {
                let target = if state.extra.get("answered") == Some(&StateValue::Bool(true)) {
                    "strong"
                } else {
                    "weak"
                };
                Ok((Classification::Scores(vec![score(target, 1.0)]), None))
            }

            fn tracks_answers(&self) -> bool {
                true
            }

            fn observe_answer(&self, state: &mut State, answer: AnswerSummary) {
                state
                    .extra
                    .insert("answered".into(), StateValue::Bool(answer.final_reply));
            }
        }

        let router = Arc::new(FallThrough::new_with_state().with_classifier(Arc::new(AnswerAware)));
        let models = Arc::new(crate::RuntimeModels::new(category_models(
            Category::Any,
            &["strong", "weak"],
        )));
        let session_key = SessionKey::new("session-1", None);

        // Turn 1 finishes routing; the host holds `outcome` while waiting for the model's reply.
        let outcome = crate::drive(router.clone(), request(), models.clone(), |_| async {
            Ok(())
        })
        .await?;
        assert_eq!(outcome.selected_model_id()?, &ModelId::from("weak"));
        assert_eq!(
            Arc::strong_count(
                &router
                    .session_states
                    .as_ref()
                    .unwrap()
                    .lock()
                    .get(&session_key)
                    .expect("session should be retained")
                    .state
            ),
            2
        );

        // 8,192 other sessions arrive before the reply comes back.
        for index in 0..MAX_SESSION_STATES {
            drop(router.session_state(SessionKey::new(format!("other-{index}"), None)));
        }
        assert!(
            router
                .session_states
                .as_ref()
                .unwrap()
                .lock()
                .contains_key(&session_key)
        );

        // The reply arrives and is recorded while `outcome` is still live.
        router
            .observe_answer(&session_key, AnswerSummary { final_reply: true })
            .await;
        drop(outcome);
        assert_eq!(
            Arc::strong_count(
                &router
                    .session_states
                    .as_ref()
                    .unwrap()
                    .lock()
                    .get(&session_key)
                    .expect("session should still be present")
                    .state
            ),
            1
        );

        // A new session after the reply should evict an older idle session, not `session-1`.
        drop(router.session_state(SessionKey::new("other-after-reply", None)));

        // Turn 2 must still see the recorded reply and select "strong".
        let next = crate::drive(router.clone(), request(), models, |_| async { Ok(()) }).await?;
        assert_eq!(next.selected_model_id()?, &ModelId::from("strong"));
        Ok(())
    }

    #[tokio::test]
    async fn dropping_outcome_releases_session_for_eviction() -> Result<()> {
        let router = Arc::new(
            FallThrough::new_with_state().with_classifier(fixed(vec![score("weak", 1.0)])),
        );
        let models = Arc::new(crate::RuntimeModels::new(category_models(
            Category::Any,
            &["strong", "weak"],
        )));
        let session_key = SessionKey::new("session-1", None);

        let outcome = crate::drive(router.clone(), request(), models, |_| async { Ok(()) }).await?;
        assert_eq!(
            Arc::strong_count(
                &router
                    .session_states
                    .as_ref()
                    .unwrap()
                    .lock()
                    .get(&session_key)
                    .unwrap()
                    .state
            ),
            2
        );
        drop(outcome);
        assert_eq!(
            Arc::strong_count(
                &router
                    .session_states
                    .as_ref()
                    .unwrap()
                    .lock()
                    .get(&session_key)
                    .unwrap()
                    .state
            ),
            1
        );

        for index in 0..MAX_SESSION_STATES {
            drop(router.session_state(SessionKey::new(format!("other-{index}"), None)));
        }
        assert!(
            !router
                .session_states
                .as_ref()
                .unwrap()
                .lock()
                .contains_key(&session_key)
        );
        Ok(())
    }

    #[tokio::test]
    async fn final_session_clears_session_guard() -> Result<()> {
        let router = Arc::new(
            FallThrough::new_with_state().with_classifier(fixed(vec![score("weak", 1.0)])),
        );
        let models = Arc::new(crate::RuntimeModels::new(category_models(
            Category::Any,
            &["strong", "weak"],
        )));
        let final_request = Request {
            metadata: Some(Metadata {
                session_id: Some("session-1".to_string()),
                session_final: Some(true),
                ..Metadata::default()
            }),
            ..request()
        };

        let mut outcome =
            crate::drive(router.clone(), final_request, models, |_| async { Ok(()) }).await?;
        assert!(outcome.take_session_guard().is_none());
        assert!(
            !router
                .session_states
                .as_ref()
                .unwrap()
                .lock()
                .contains_key(&SessionKey::new("session-1", None))
        );
        Ok(())
    }

    #[tokio::test]
    async fn caller_managed_state_overrides_in_memory_sessions_and_clears_on_final() -> Result<()> {
        use crate::core::state::StateValue;
        use crate::core::testing::{test_drive_with_host_state, test_drive_with_state};

        struct CountingProcessor;

        #[async_trait]
        impl Processor for CountingProcessor {
            async fn process(&self, state: &mut State, event: Event<'_>) -> Result<()> {
                if let Event::Request { .. } = event {
                    let next = match state.extra.get("count") {
                        Some(StateValue::Count(n)) => *n + 1,
                        _ => 1,
                    };
                    state
                        .extra
                        .insert("count".to_string(), StateValue::Count(next));
                }
                Ok(())
            }
        }

        struct ThresholdClassifier;

        #[async_trait]
        impl Classifier for ThresholdClassifier {
            async fn score(
                &self,
                state: &mut State,
                _request: &mut Request,
                _driver: &Driver,
            ) -> Result<(Classification, Option<Response>)> {
                let count = match state.extra.get("count") {
                    Some(StateValue::Count(n)) => *n,
                    _ => 0,
                };
                let target = if count >= 2 { "strong" } else { "weak" };
                Ok((Classification::Scores(vec![score(target, 1.0)]), None))
            }
        }

        let make_router = || {
            Arc::new(
                FallThrough::new_with_state()
                    .with_processor(Arc::new(CountingProcessor))
                    .with_classifier(Arc::new(ThresholdClassifier)),
            )
        };
        let pod_a = make_router();
        let pod_b = make_router();
        let models = category_models(Category::Any, &["weak", "strong"]);

        let first = test_drive_with_host_state(
            pod_a.clone(),
            request(),
            models.clone(),
            State::default(),
            echo(),
        )
        .await?;
        assert_eq!(first.selected_model_id()?, &ModelId::from("weak"));
        assert!(pod_a.session_states.as_ref().unwrap().lock().is_empty());

        let second = test_drive_with_host_state(
            pod_b.clone(),
            request(),
            models.clone(),
            first.state,
            echo(),
        )
        .await?;
        assert_eq!(second.selected_model_id()?, &ModelId::from("strong"));
        assert!(pod_b.session_states.as_ref().unwrap().lock().is_empty());

        let final_req = Request {
            metadata: Some(Metadata {
                session_id: Some("session-1".to_string()),
                session_final: Some(true),
                ..Metadata::default()
            }),
            ..request()
        };
        let ended = test_drive_with_host_state(
            pod_a,
            final_req.clone(),
            models.clone(),
            second.state,
            echo(),
        )
        .await?;
        assert!(ended.state.extra.is_empty());

        let stateless = Arc::new(
            FallThrough::new()
                .with_processor(Arc::new(CountingProcessor))
                .with_classifier(Arc::new(ThresholdClassifier)),
        );
        let ordinary_final =
            test_drive_with_state(stateless, final_req, models, State::default(), echo()).await?;
        assert_eq!(
            ordinary_final.state.extra.get("count"),
            Some(&StateValue::Count(1))
        );
        Ok(())
    }
}
