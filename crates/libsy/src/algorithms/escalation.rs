// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Escalation routing that judges an efficient model's answer before selecting a serving tier.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use switchyard_protocol::{
    AggLlmResponse, Category, LlmClientError, Message, ModelId, Request, Response, Role,
};

use super::util::buffered_response::buffer_response;
use super::util::classifier_contract::ClassifierContractConfig;
use super::util::decisive;
use super::util::escalation::{
    self, DeescalationConfig, EscalationCategory, EscalationJudge, EscalationJudgeConfig,
    EscalationPolicy, EvaluationPhase,
};
use super::util::llm_judge::JudgeClassifier;
use crate::core::algorithm::Driver;
use crate::core::classifier::{Classification, Classifier};
use crate::core::state::{State, StateValue};
use crate::{LibsyError, Result};

const STREAK_KEY: &str = "escalation_streak";
/// Session-state key holding the category currently being confirmed.
const CATEGORY_KEY: &str = "escalation_category";
const STRONG_CALLS_KEY: &str = "escalation_strong_calls";
const RELEASE_STREAK_KEY: &str = "escalation_release_streak";
const WEAK_COOLDOWN_KEY: &str = "escalation_weak_cooldown";

fn count(state: &State, key: &str) -> u32 {
    match state.extra.get(key) {
        Some(StateValue::Count(n)) => *n,
        _ => 0,
    }
}

fn set_count(state: &mut State, key: &str, value: u32) {
    state
        .extra
        .insert(key.to_string(), StateValue::Count(value));
}

/// Reads the failure category whose confirmation streak is in progress, if any.
fn category(state: &State) -> Option<&str> {
    match state.extra.get(CATEGORY_KEY) {
        Some(StateValue::String(category)) => Some(category),
        _ => None,
    }
}

/// Clears the confirmation streak together with the category it was confirming.
fn clear_streak(state: &mut State) {
    set_count(state, STREAK_KEY, 0);
    state.extra.remove(CATEGORY_KEY);
}

fn assistant_message(response: &AggLlmResponse) -> Message {
    Message::new(
        Role::Assistant,
        response
            .first_output()
            .map(|output| output.content.clone())
            .unwrap_or_default(),
    )
}

/// Calls the efficient model, judges its response, and latches to capable once the streak
/// confirms. Returns the efficient response directly when not escalating so the caller does
/// not pay for a second model call.
struct EscalationClassifier {
    escalation_judge: JudgeClassifier<EscalationJudge, EscalationPolicy>,
    /// Consecutive escalate verdicts required to latch.
    confirmations: u32,
    deescalation: Option<DeescalationPolicy>,
    missing_session_warning_emitted: AtomicBool,
}

struct DeescalationPolicy {
    config: DeescalationConfig,
    judge: JudgeClassifier<EscalationJudge, EscalationPolicy>,
}

/// Builds the escalation classifier used by the shared LLM classifier route shell.
pub(super) fn build_classifier(
    contract_config: ClassifierContractConfig,
    config: EscalationJudgeConfig,
    max_output_tokens: u64,
    judge_deadline_ms: Option<u64>,
) -> Result<Arc<dyn Classifier>> {
    let confirmations = config.confirmations;
    let deescalation = match config.deescalation {
        Some(deescalation) => Some(DeescalationPolicy {
            config: deescalation,
            judge: escalation::build_judge(
                &contract_config,
                config.clone(),
                Some(EvaluationPhase::Strong),
                max_output_tokens,
                judge_deadline_ms,
            )?,
        }),
        None => None,
    };
    let is_phase_aware = deescalation.is_some();
    let classifier: Arc<dyn Classifier> = Arc::new(EscalationClassifier {
        escalation_judge: escalation::build_judge(
            &contract_config,
            config,
            is_phase_aware.then_some(EvaluationPhase::Efficient),
            max_output_tokens,
            judge_deadline_ms,
        )?,
        confirmations,
        deescalation,
        missing_session_warning_emitted: AtomicBool::new(false),
    });
    Ok(classifier)
}

/// The two tiers an escalation route moves between.
struct Tiers<'a> {
    capable: &'a ModelId,
    efficient: &'a ModelId,
}

impl EscalationClassifier {
    async fn review_capable(
        &self,
        deescalation: &DeescalationPolicy,
        state: &mut State,
        request: &Request,
        driver: &Driver,
        tiers: Tiers<'_>,
        strong_calls: u32,
    ) -> Result<(Classification, Option<Response>)> {
        let Tiers { capable, efficient } = tiers;
        let next_strong_call = strong_calls.saturating_add(1);

        // The call that confirms escalation is the first capable call.
        if next_strong_call < deescalation.config.strong_min_calls {
            set_count(state, STRONG_CALLS_KEY, next_strong_call);
            driver.set_evidence(serde_json::json!({"source": "escalation", "verdict": "latched"}));
            return Ok((decisive(capable), None));
        }

        let capable_response = match driver
            .call_model_with_error_recovery(
                request.clone(),
                vec![capable.clone(), efficient.clone()],
                true,
            )
            .await
        {
            Ok(response) => response,
            Err(LibsyError::ClientCall {
                source: LlmClientError::Transport { .. },
                ..
            }) => {
                set_count(state, RELEASE_STREAK_KEY, 0);
                driver.set_evidence(
                    serde_json::json!({"source": "fallback", "reason_code": "transport"}),
                );
                return Ok((decisive(efficient), None));
            }
            Err(error) => return Err(error),
        };
        if capable_response.served_model() == Some(efficient) {
            set_count(state, RELEASE_STREAK_KEY, 0);
            driver.set_evidence(serde_json::json!({"source": "fallback"}));
            return Ok((decisive(efficient), Some(capable_response)));
        }
        let capable_response = match buffer_response(capable.as_str(), capable_response).await {
            Ok(response) => response,
            Err(LibsyError::ClientCall {
                source: LlmClientError::Transport { .. },
                ..
            }) => {
                set_count(state, RELEASE_STREAK_KEY, 0);
                driver.set_evidence(
                    serde_json::json!({"source": "fallback", "reason_code": "transport"}),
                );
                return Ok((decisive(efficient), None));
            }
            Err(error) => return Err(error),
        };
        let mut judge_request = request.clone();
        judge_request
            .llm_request
            .messages
            .push(assistant_message(&capable_response.agg));

        let (classification, _) = deescalation
            .judge
            .score(state, &mut judge_request, driver)
            .await?;
        let best = classification.argmax(false)?;
        let release_streak = match &best {
            Some(score) if score.target == *efficient => {
                count(state, RELEASE_STREAK_KEY).saturating_add(1)
            }
            _ => 0,
        };
        set_count(state, STRONG_CALLS_KEY, next_strong_call);
        set_count(state, RELEASE_STREAK_KEY, release_streak);

        if release_streak >= deescalation.config.confirmations {
            clear_streak(state);
            set_count(state, STRONG_CALLS_KEY, 0);
            set_count(state, RELEASE_STREAK_KEY, 0);
            tracing::debug!(
                target = %efficient,
                "de-escalation policy released session to efficient tier"
            );
        } else if release_streak > 0 {
            driver.set_evidence(serde_json::json!({"source": "escalation", "verdict": "pending"}));
        }

        // A confirmed release applies on the next request; this turn is already complete.
        Ok((decisive(capable), Some(capable_response.into_response())))
    }
}

#[async_trait]
impl Classifier for EscalationClassifier {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let capable = driver.first_model_for(&Category::Capable)?.clone();
        let efficient = driver.first_model_for(&Category::Efficient)?.clone();

        let has_session_id = request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.session_id.as_deref())
            .is_some_and(|session_id| !session_id.is_empty());
        if (self.deescalation.is_some() || self.confirmations > 1)
            && !driver.is_host_managed()
            && !has_session_id
            && !self
                .missing_session_warning_emitted
                .swap(true, Ordering::Relaxed)
        {
            tracing::warn!(
                target: "libsy",
                confirmations = self.confirmations,
                deescalation = self.deescalation.is_some(),
                required_header = "x-switchyard-session-id",
                "stateful escalation has no session ID; routing state will not persist"
            );
        }

        let mut strong_calls = count(state, STRONG_CALLS_KEY);
        if let Some(deescalation) = &self.deescalation
            && deescalation
                .config
                .strong_max_calls
                .is_some_and(|strong_max_calls| strong_calls >= strong_max_calls)
        {
            clear_streak(state);
            set_count(state, STRONG_CALLS_KEY, 0);
            set_count(state, RELEASE_STREAK_KEY, 0);
            set_count(
                state,
                WEAK_COOLDOWN_KEY,
                deescalation.config.weak_cooldown_calls,
            );
            strong_calls = 0;
            tracing::debug!(
                target = %efficient,
                "de-escalation policy reached its hard limit and returned to efficient tier"
            );
        }
        if let Some(deescalation) = &self.deescalation
            && strong_calls > 0
        {
            return self
                .review_capable(
                    deescalation,
                    state,
                    request,
                    driver,
                    Tiers {
                        capable: &capable,
                        efficient: &efficient,
                    },
                    strong_calls,
                )
                .await;
        }

        // A confirmed permanent escalation stays capable without a judge call.
        if self.deescalation.is_none() && count(state, STREAK_KEY) >= self.confirmations {
            driver.set_evidence(serde_json::json!({
                "source": "escalation",
                "verdict": "latched",
            }));
            return Ok((decisive(&capable), None));
        }

        // Call efficient model and buffer the response so the judge can read it.
        //
        // If the efficient model exceeds its context window, fall through to capable. This call
        // deliberately has one candidate so the classifier sees the efficient model's error.
        // The call resolves when its stream handle arrives; context and transport failures can
        // still occur while buffering.
        tracing::debug!(
            target = %efficient,
            "escalation classifier selected efficient tier"
        );
        let maybe_efficient_response = async {
            let efficient_response = driver
                .call_model_with_error_recovery(request.clone(), vec![efficient.clone()], true)
                .await?;
            buffer_response(efficient.as_str(), efficient_response).await
        }
        .await;
        let efficient_response = match maybe_efficient_response {
            Ok(r) => r,
            Err(LibsyError::ClientCall {
                source: LlmClientError::ContextWindowExceeded { .. },
                ..
            }) => {
                driver.set_evidence(serde_json::json!({
                    "source": "fallback",
                    "reason_code": "context_window",
                }));
                return Ok((decisive(&capable), None));
            }
            Err(LibsyError::ClientCall {
                source: LlmClientError::Transport { .. },
                ..
            }) => {
                driver.set_evidence(serde_json::json!({
                    "source": "fallback",
                    "reason_code": "transport",
                }));
                return Ok((decisive(&capable), None));
            }
            Err(e) => return Err(e),
        };

        // Append the efficient reply so the judge reads this turn's completed trajectory.
        let mut judge_request = request.clone();
        judge_request
            .llm_request
            .messages
            .push(assistant_message(&efficient_response.agg));

        let weak_cooldown = count(state, WEAK_COOLDOWN_KEY);
        if weak_cooldown > 0 {
            set_count(state, WEAK_COOLDOWN_KEY, weak_cooldown - 1);
            driver
                .set_evidence(serde_json::json!({"source": "deescalation", "verdict": "cooldown"}));
            return Ok((
                decisive(&efficient),
                Some(efficient_response.into_response()),
            ));
        }

        let judge_models = driver.models_for(&Category::Judge);
        if judge_models.is_empty() {
            return Err(LibsyError::AlgorithmError {
                message: "no models available for category Judge".to_string(),
            });
        }
        let verdict = self
            .escalation_judge
            .verdict(state, &judge_request, driver, judge_models)
            .await?;
        self.escalation_judge.classify_verdict(&verdict, driver)?;
        let verdict = verdict.ok();

        let held = count(state, STREAK_KEY);
        let held_category = category(state).map(str::to_string);
        let (escalate, pending, pending_category) = match verdict.as_ref() {
            Some(verdict) => {
                let category = verdict.category.label();
                tracing::info!(
                    escalate = verdict.escalate,
                    category,
                    new_evidence = verdict.new_evidence,
                    "escalation judge verdict"
                );
                if verdict.escalate
                    && verdict.new_evidence
                    && verdict.category != EscalationCategory::None
                {
                    let next = if held_category.as_deref() == Some(category) {
                        held.saturating_add(1)
                    } else {
                        1
                    };
                    (true, next, Some(category.to_string()))
                } else {
                    (false, 0, None)
                }
            }
            None => (false, held, held_category),
        };
        set_count(state, STREAK_KEY, pending);
        if let Some(category) = pending_category {
            state
                .extra
                .insert(CATEGORY_KEY.to_string(), StateValue::String(category));
        } else {
            state.extra.remove(CATEGORY_KEY);
        }

        if escalate && pending >= self.confirmations {
            driver.set_evidence(serde_json::json!({
                "source": "escalation",
                "verdict": "escalate",
            }));
            if self.deescalation.is_some() {
                set_count(state, STRONG_CALLS_KEY, 1);
                set_count(state, RELEASE_STREAK_KEY, 0);
            }
            return Ok((decisive(&capable), None));
        }

        if escalate {
            driver.set_evidence(serde_json::json!({
                "source": "escalation",
                "verdict": "pending",
            }));
        } else if verdict.is_some() {
            driver.set_evidence(serde_json::json!({
                "source": "escalation",
                "verdict": "continue",
            }));
        }

        Ok((
            decisive(&efficient),
            Some(efficient_response.into_response()),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, VecDeque};
    use std::sync::Arc;

    use parking_lot::Mutex;
    use switchyard_protocol::{
        ContentBlock, LlmClientError, LlmResponse, LlmResponseChunk, Metadata, ModelId, Request,
        Response, completion_text, text_request, text_response,
    };

    use super::*;
    use crate::algorithms::llm_class::{LlmClassifierConfig, LlmTaskClassifier};
    use crate::algorithms::util::DEFAULT_JUDGE_MAX_OUTPUT_TOKENS;
    use crate::core::testing::{Serve, reply, serve_decision, test_drive_with_models};

    /// A queue of replies, drained in order.
    struct Queue(Mutex<VecDeque<String>>);

    impl Queue {
        fn new(replies: impl IntoIterator<Item = &'static str>) -> Arc<Self> {
            Arc::new(Self(Mutex::new(
                replies.into_iter().map(String::from).collect(),
            )))
        }

        fn take(&self) -> String {
            self.0
                .lock()
                .pop_front()
                .unwrap_or_else(|| "unexpected call".to_string())
        }
    }

    /// Serves the judge and model targets from separate reply queues.
    fn queued(model: Arc<Queue>, judge: Arc<Queue>) -> impl Serve {
        move |target: ModelId, request: Request| {
            let queue = if target == "judge" {
                Arc::clone(&judge)
            } else {
                Arc::clone(&model)
            };
            async move {
                Ok(Response {
                    llm_response: LlmResponse::Agg(text_response(None, queue.take())),
                    metadata: request.metadata,
                    upstream_headers: http::HeaderMap::new(),
                })
            }
        }
    }

    fn classify_request() -> Request {
        Request {
            llm_request: text_request(Some("auto".to_string()), "classify this task"),
            raw_request: None,
            metadata: None,
        }
    }

    fn classify_session_request() -> Request {
        Request {
            metadata: Some(Metadata {
                session_id: Some("session-1".to_string()),
                ..Metadata::default()
            }),
            ..classify_request()
        }
    }

    fn runtime_models() -> HashMap<Category, Vec<ModelId>> {
        [
            (Category::Judge, vec![ModelId::from("judge")]),
            (Category::Efficient, vec![ModelId::from("efficient")]),
            (Category::Capable, vec![ModelId::from("capable")]),
            (
                Category::Any,
                vec![ModelId::from("capable"), ModelId::from("efficient")],
            ),
        ]
        .into()
    }

    /// Returns a stream that emits partial content before failing during aggregation.
    fn streamed_then_error(error: LlmClientError) -> Response {
        Response {
            llm_response: LlmResponse::Stream(Box::pin(futures::stream::iter([
                Ok(LlmResponseChunk::TextDelta {
                    index: 0,
                    text: "partial".to_string(),
                }
                .into()),
                Err(error),
            ]))),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        }
    }

    /// Builds a router with escalation enabled.
    fn escalation_router_with_confirmations(confirmations: u32) -> Result<Arc<LlmTaskClassifier>> {
        Ok(Arc::new(LlmTaskClassifier::new(
            LlmClassifierConfig::Escalation {
                contract: ClassifierContractConfig::default(),
                config: EscalationJudgeConfig {
                    confirmations,
                    ..EscalationJudgeConfig::default()
                },
                max_output_tokens: DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
                judge_deadline_ms: None,
            },
        )?))
    }

    fn deescalation_router(config: DeescalationConfig) -> Result<Arc<LlmTaskClassifier>> {
        Ok(Arc::new(LlmTaskClassifier::new(
            LlmClassifierConfig::Escalation {
                contract: ClassifierContractConfig::default(),
                config: EscalationJudgeConfig {
                    confirmations: 1,
                    deescalation: Some(config),
                    ..EscalationJudgeConfig::default()
                },
                max_output_tokens: DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
                judge_deadline_ms: None,
            },
        )?))
    }

    async fn selected_over(
        router: Arc<LlmTaskClassifier>,
        turns: usize,
        model: Arc<Queue>,
        judge: Arc<Queue>,
    ) -> Result<Vec<ModelId>> {
        let request = classify_session_request();
        let mut selected = Vec::with_capacity(turns);
        for _ in 0..turns {
            selected.push(
                test_drive_with_models(
                    router.clone(),
                    request.clone(),
                    runtime_models(),
                    queued(Arc::clone(&model), Arc::clone(&judge)),
                )
                .await?
                .0,
            );
        }
        Ok(selected)
    }

    /// Builds a router that latches on its first supported escalation verdict.
    fn escalation_router() -> Result<Arc<LlmTaskClassifier>> {
        escalation_router_with_confirmations(1)
    }

    #[tokio::test]
    async fn serves_efficient_when_judge_declines() -> Result<()> {
        let judge = Queue::new([
            r#"{"escalate":false,"category":"none","new_evidence":false,"reason":"progressing"}"#,
        ]);
        let model = Queue::new(["efficient answer"]);

        let (selected_model, response) = test_drive_with_models(
            escalation_router()?,
            classify_request(),
            runtime_models(),
            queued(model, judge),
        )
        .await?;

        assert_eq!(selected_model, "efficient");
        assert_eq!(
            response.llm_response.as_agg().map(completion_text),
            Some("efficient answer".to_string())
        );
        Ok(())
    }

    /// A parsed decline records continue evidence on the routing outcome.
    #[tokio::test]
    async fn records_continue_evidence_when_judge_declines() -> Result<()> {
        let judge = Queue::new([
            r#"{"escalate":false,"category":"none","new_evidence":false,"reason":"progressing"}"#,
        ]);
        let model = Queue::new(["efficient answer"]);
        let serve = Arc::new(queued(model, judge));
        let routing_serve = Arc::clone(&serve);
        let outcome = crate::drive(
            escalation_router()?,
            classify_request(),
            Arc::new(crate::core::algorithm::RuntimeModels::new(runtime_models())),
            move |call| {
                let serve = Arc::clone(&routing_serve);
                async move {
                    let call = match call {
                        crate::Call::Model(call) => *call,
                        crate::Call::Decision(call) => return serve_decision(*call).await,
                    };
                    let target = call.models.first().cloned().ok_or(LibsyError::NoTargets)?;
                    let request = call.request.clone();
                    let response = serve
                        .serve(target.clone(), request)
                        .await
                        .map_err(|source| LibsyError::client_call(target, source));
                    call.respond(std::future::ready(response)).await
                }
            },
        )
        .await?;

        let metadata = outcome.metadata.expect("routing outcome metadata");
        assert_eq!(metadata.judgments.len(), 1);
        assert_eq!(metadata.judgments[0].target, Some("efficient".into()));
        assert_eq!(metadata.judgments[0].category.as_deref(), Some("efficient"));
        assert_eq!(metadata.judgments[0].evidence, metadata.evidence);
        assert_eq!(
            metadata.evidence,
            Some(serde_json::json!({
                "source": "escalation",
                "verdict": "continue",
            }))
        );
        Ok(())
    }

    #[tokio::test]
    async fn config_overrides_the_packaged_prompt() -> Result<()> {
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&prompts);
        let serve = move |target: ModelId, request: Request| {
            if target == "judge" {
                let prompt = request
                    .llm_request
                    .instructions
                    .first()
                    .and_then(|instruction| {
                        instruction.content.iter().find_map(|block| match block {
                            ContentBlock::Text { text } => Some(text.clone()),
                            _ => None,
                        })
                    });
                recorded.lock().extend(prompt);
                std::future::ready(Ok(reply(
                    r#"{"escalate":false,"category":"none","new_evidence":false,"reason":"progressing"}"#,
                )))
            } else {
                std::future::ready(Ok(reply("efficient answer")))
            }
        };
        let router = Arc::new(LlmTaskClassifier::new(LlmClassifierConfig::Escalation {
            contract: ClassifierContractConfig::default().with_prompt("Custom trajectory rubric."),
            config: EscalationJudgeConfig {
                confirmations: 1,
                ..EscalationJudgeConfig::default()
            },
            max_output_tokens: DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
            judge_deadline_ms: None,
        })?);

        test_drive_with_models(router, classify_request(), runtime_models(), serve).await?;

        assert_eq!(&*prompts.lock(), &["Custom trajectory rubric."]);
        Ok(())
    }

    #[tokio::test]
    async fn upgrades_to_capable_when_judge_escalates() -> Result<()> {
        let judge = Queue::new([
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"stuck in a loop"}"#,
        ]);
        let model = Queue::new(["efficient draft", "capable answer"]);

        let (selected_model, response) = test_drive_with_models(
            escalation_router()?,
            classify_request(),
            runtime_models(),
            queued(model, judge),
        )
        .await?;

        assert_eq!(selected_model, "capable");
        assert_eq!(
            response.llm_response.as_agg().map(completion_text),
            Some("capable answer".to_string())
        );
        Ok(())
    }

    /// A verdict in a different category restarts the confirmation streak at one.
    #[tokio::test]
    async fn confirmation_streak_requires_the_same_category() -> Result<()> {
        let judge = Queue::new([
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"repeated command"}"#,
            r#"{"escalate":true,"category":"drift","new_evidence":true,"reason":"off task"}"#,
            r#"{"escalate":true,"category":"drift","new_evidence":true,"reason":"still off task"}"#,
        ]);
        let model = Queue::new(["efficient t1", "efficient t2", "efficient t3", "capable t3"]);
        let router = escalation_router_with_confirmations(2)?;
        let request = classify_session_request();

        let (first, _) = test_drive_with_models(
            router.clone(),
            request.clone(),
            runtime_models(),
            queued(Arc::clone(&model), Arc::clone(&judge)),
        )
        .await?;
        let (second, _) = test_drive_with_models(
            router.clone(),
            request.clone(),
            runtime_models(),
            queued(Arc::clone(&model), Arc::clone(&judge)),
        )
        .await?;
        let (third, _) =
            test_drive_with_models(router, request, runtime_models(), queued(model, judge)).await?;

        assert_eq!(first, "efficient");
        assert_eq!(second, "efficient");
        assert_eq!(third, "capable");
        Ok(())
    }

    /// An escalate verdict without fresh evidence resets the streak instead of extending it.
    #[tokio::test]
    async fn verdict_without_new_evidence_resets_the_streak() -> Result<()> {
        let judge = Queue::new([
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"repeated command"}"#,
            r#"{"escalate":true,"category":"repetition","new_evidence":false,"reason":"only old evidence remains"}"#,
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"new repeated command"}"#,
        ]);
        let model = Queue::new(["efficient t1", "efficient t2", "efficient t3"]);
        let router = escalation_router_with_confirmations(2)?;
        let request = classify_session_request();

        for _ in 0..3 {
            let (selected, _) = test_drive_with_models(
                router.clone(),
                request.clone(),
                runtime_models(),
                queued(Arc::clone(&model), Arc::clone(&judge)),
            )
            .await?;
            assert_eq!(selected, "efficient");
        }
        Ok(())
    }

    /// An unparseable verdict keeps the streak and its category for the next turn.
    #[tokio::test]
    async fn unavailable_judge_preserves_the_category_streak() -> Result<()> {
        let judge = Queue::new([
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"repeated command"}"#,
            "not json",
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"another repeated command"}"#,
        ]);
        let model = Queue::new(["efficient t1", "efficient t2", "efficient t3", "capable t3"]);
        let router = escalation_router_with_confirmations(2)?;
        let request = classify_session_request();

        let (first, _) = test_drive_with_models(
            router.clone(),
            request.clone(),
            runtime_models(),
            queued(Arc::clone(&model), Arc::clone(&judge)),
        )
        .await?;
        let (second, _) = test_drive_with_models(
            router.clone(),
            request.clone(),
            runtime_models(),
            queued(Arc::clone(&model), Arc::clone(&judge)),
        )
        .await?;
        let (third, _) =
            test_drive_with_models(router, request, runtime_models(), queued(model, judge)).await?;

        assert_eq!(first, "efficient");
        assert_eq!(second, "efficient");
        assert_eq!(third, "capable");
        Ok(())
    }

    #[tokio::test]
    async fn stays_capable_after_latch() -> Result<()> {
        let judge = Queue::new([
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"stuck"}"#,
        ]);
        let model = Queue::new(["efficient draft", "capable t1", "capable t2"]);
        let router = escalation_router()?;
        let request = classify_session_request();

        test_drive_with_models(
            router.clone(),
            request.clone(),
            runtime_models(),
            queued(Arc::clone(&model), Arc::clone(&judge)),
        )
        .await?;
        let (selected_model, _) =
            test_drive_with_models(router, request, runtime_models(), queued(model, judge)).await?;

        assert_eq!(selected_model, "capable");
        Ok(())
    }

    #[tokio::test]
    async fn deescalation_holds_then_returns_to_efficient() -> Result<()> {
        let judge = Queue::new([
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"stuck"}"#,
            r#"{"escalate":false,"category":"none","new_evidence":false,"reason":"recovered"}"#,
            r#"{"escalate":false,"category":"none","new_evidence":false,"reason":"routine"}"#,
            r#"{"escalate":false,"category":"none","new_evidence":false,"reason":"progressing"}"#,
        ]);
        let model = Queue::new([
            "efficient draft",
            "capable t1",
            "capable t2",
            "capable t3",
            "capable t4",
            "efficient resumed",
        ]);
        let router = deescalation_router(DeescalationConfig {
            strong_min_calls: 3,
            strong_max_calls: None,
            confirmations: 2,
            weak_cooldown_calls: 0,
        })?;
        assert_eq!(
            selected_over(router, 5, model, judge).await?,
            ["capable", "capable", "capable", "capable", "efficient"].map(ModelId::from)
        );
        Ok(())
    }

    #[tokio::test]
    async fn deescalation_hard_limit_forces_a_weak_cooldown() -> Result<()> {
        let judge = Queue::new([
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"stuck"}"#,
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"still hard"}"#,
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"still hard"}"#,
            r#"{"escalate":false,"category":"none","new_evidence":false,"reason":"progressing"}"#,
        ]);
        let model = Queue::new([
            "efficient draft",
            "capable t1",
            "capable t2",
            "capable t3",
            "efficient cooldown t1",
            "efficient cooldown t2",
            "efficient judged",
        ]);
        let router = deescalation_router(DeescalationConfig {
            strong_min_calls: 2,
            strong_max_calls: Some(3),
            confirmations: 2,
            weak_cooldown_calls: 2,
        })?;
        assert_eq!(
            selected_over(router, 6, model, judge).await?,
            [
                "capable",
                "capable",
                "capable",
                "efficient",
                "efficient",
                "efficient",
            ]
            .map(ModelId::from)
        );
        Ok(())
    }

    #[tokio::test]
    async fn strong_review_returns_an_efficient_fallback_without_judging_it() -> Result<()> {
        let judge = Queue::new([
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"stuck"}"#,
        ]);
        let model = Queue::new(["efficient draft", "capable t1", "efficient fallback"]);
        let router = deescalation_router(DeescalationConfig {
            strong_min_calls: 1,
            strong_max_calls: None,
            confirmations: 1,
            weak_cooldown_calls: 0,
        })?;
        let request = classify_session_request();

        test_drive_with_models(
            router.clone(),
            request.clone(),
            runtime_models(),
            queued(Arc::clone(&model), Arc::clone(&judge)),
        )
        .await?;
        let serve = move |target: ModelId, _request: Request| {
            let model = Arc::clone(&model);
            async move {
                assert_ne!(target, "judge", "fallback answer must not be judged");
                let mut response = reply(model.take());
                response.set_served_model(&ModelId::from("efficient"));
                Ok(response)
            }
        };

        let (selected_model, response) =
            test_drive_with_models(router, request, runtime_models(), serve).await?;

        assert_eq!(selected_model, "efficient");
        assert_eq!(
            response.llm_response.as_agg().map(completion_text),
            Some("efficient fallback".to_string())
        );
        Ok(())
    }

    #[tokio::test]
    async fn falls_back_to_capable_when_efficient_overflows() -> Result<()> {
        for streamed in [false, true] {
            let serve = move |target: ModelId, _request: Request| async move {
                match target.as_str() {
                    "efficient" if streamed => {
                        Ok(streamed_then_error(LlmClientError::ContextWindowExceeded {
                            model: target,
                            message: "prompt is too long".to_string(),
                        }))
                    }
                    "efficient" => Err(LlmClientError::ContextWindowExceeded {
                        model: target,
                        message: "prompt is too long".to_string(),
                    }),
                    "judge" => {
                        panic!("the judge must not be consulted when efficient overflows")
                    }
                    _ => Ok(reply("capable answer")),
                }
            };
            let mut request = classify_request();
            request.llm_request.stream = streamed;

            let (selected_model, response) =
                test_drive_with_models(escalation_router()?, request, runtime_models(), serve)
                    .await?;

            assert_eq!(selected_model, "capable");
            assert_eq!(
                response.llm_response.as_agg().map(completion_text),
                Some("capable answer".to_string())
            );
        }
        Ok(())
    }

    /// A transport failure on efficient must bypass the judge and serve capable.
    #[tokio::test]
    async fn falls_back_when_efficient_stream_transport_fails() -> Result<()> {
        for streamed in [false, true] {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let serve = {
                let calls = Arc::clone(&calls);
                move |model: ModelId, _request: Request| {
                    let calls = Arc::clone(&calls);
                    async move {
                        let model = model.to_string();
                        calls.lock().push(model.clone());
                        match model.as_str() {
                            "efficient" if streamed => {
                                Ok(streamed_then_error(LlmClientError::Transport {
                                    source: Box::new(std::io::Error::other("stream disconnected")),
                                }))
                            }
                            "efficient" => Err(LlmClientError::Transport {
                                source: Box::new(std::io::Error::other("connection failed")),
                            }),
                            "judge" => {
                                panic!("the judge must not be consulted after a transport failure")
                            }
                            _ => Ok(reply("capable answer")),
                        }
                    }
                }
            };
            let mut request = classify_request();
            request.llm_request.stream = streamed;

            let result =
                test_drive_with_models(escalation_router()?, request, runtime_models(), serve)
                    .await;

            assert_eq!(&*calls.lock(), &["efficient", "capable"]);
            let (selected_model, response) = result?;
            assert_eq!(selected_model, "capable");
            assert_eq!(
                response.llm_response.as_agg().map(completion_text),
                Some("capable answer".to_string())
            );
        }
        Ok(())
    }

    /// A transport failure during capable review must bypass the judge and serve efficient.
    #[tokio::test]
    async fn falls_back_when_capable_review_transport_fails() -> Result<()> {
        for streamed in [false, true] {
            let judge = Queue::new([
                r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"stuck"}"#,
            ]);
            let model = Queue::new(["efficient draft", "capable t1"]);
            let router = deescalation_router(DeescalationConfig {
                strong_min_calls: 1,
                strong_max_calls: None,
                confirmations: 1,
                weak_cooldown_calls: 0,
            })?;
            let mut request = classify_session_request();

            test_drive_with_models(
                router.clone(),
                request.clone(),
                runtime_models(),
                queued(model, judge),
            )
            .await?;

            let calls = Arc::new(Mutex::new(Vec::new()));
            let serve = {
                let calls = Arc::clone(&calls);
                move |model: ModelId, _request: Request| {
                    let calls = Arc::clone(&calls);
                    async move {
                        let model = model.to_string();
                        calls.lock().push(model.clone());
                        match model.as_str() {
                            "capable" if streamed => {
                                Ok(streamed_then_error(LlmClientError::Transport {
                                    source: Box::new(std::io::Error::other("stream disconnected")),
                                }))
                            }
                            "capable" => Err(LlmClientError::Transport {
                                source: Box::new(std::io::Error::other("connection failed")),
                            }),
                            "judge" => {
                                panic!("the judge must not be consulted after a transport failure")
                            }
                            _ => Ok(reply("efficient fallback")),
                        }
                    }
                }
            };
            request.llm_request.stream = streamed;

            let (selected_model, response) =
                test_drive_with_models(router, request, runtime_models(), serve).await?;

            assert_eq!(&*calls.lock(), &["capable", "efficient"]);
            assert_eq!(selected_model, "efficient");
            assert_eq!(
                response.llm_response.as_agg().map(completion_text),
                Some("efficient fallback".to_string())
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn caller_state_carries_escalation_and_deescalation_across_pods() -> Result<()> {
        use crate::core::testing::test_drive_with_host_state;

        let make_pod = || {
            Ok::<_, LibsyError>(Arc::new(LlmTaskClassifier::new(
                LlmClassifierConfig::Escalation {
                    contract: ClassifierContractConfig::default(),
                    config: EscalationJudgeConfig {
                        confirmations: 2,
                        deescalation: Some(DeescalationConfig {
                            strong_min_calls: 2,
                            confirmations: 1,
                            strong_max_calls: None,
                            weak_cooldown_calls: 0,
                        }),
                        ..EscalationJudgeConfig::default()
                    },
                    max_output_tokens: DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
                    judge_deadline_ms: None,
                },
            )?))
        };
        let pod_a = make_pod()?;
        let pod_b = make_pod()?;
        let models = crate::core::algorithm::RuntimeModels::new(runtime_models());
        let judge = Queue::new([
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"r1"}"#,
            r#"{"escalate":true,"category":"repetition","new_evidence":true,"reason":"r2"}"#,
            r#"{"escalate":false,"category":"none","new_evidence":false,"reason":"recovered"}"#,
            r#"{"escalate":false,"category":"none","new_evidence":false,"reason":"steady"}"#,
        ]);
        let model = Queue::new(["eff t1", "eff t2", "cap t3", "eff t4"]);

        let t1 = test_drive_with_host_state(
            pod_a.clone(),
            classify_request(),
            models.clone(),
            State::default(),
            queued(Arc::clone(&model), Arc::clone(&judge)),
        )
        .await?;
        assert_eq!(t1.selected_model_id()?, &ModelId::from("efficient"));
        assert!(t1.response.is_some());
        assert_eq!(count(&t1.state, STREAK_KEY), 1);

        let t2 = test_drive_with_host_state(
            pod_b.clone(),
            classify_session_request(),
            models.clone(),
            t1.state,
            queued(Arc::clone(&model), Arc::clone(&judge)),
        )
        .await?;
        assert_eq!(t2.selected_model_id()?, &ModelId::from("capable"));
        assert_eq!(count(&t2.state, STRONG_CALLS_KEY), 1);

        let t3 = test_drive_with_host_state(
            pod_a,
            classify_session_request(),
            models.clone(),
            t2.state,
            queued(Arc::clone(&model), Arc::clone(&judge)),
        )
        .await?;
        assert_eq!(t3.selected_model_id()?, &ModelId::from("capable"));
        assert!(t3.response.is_some());
        assert_eq!(count(&t3.state, STRONG_CALLS_KEY), 0);

        let final_req = Request {
            metadata: Some(Metadata {
                session_id: Some("session-1".to_string()),
                session_final: Some(true),
                ..Metadata::default()
            }),
            ..classify_request()
        };
        let t4 =
            test_drive_with_host_state(pod_b, final_req, models, t3.state, queued(model, judge))
                .await?;
        assert_eq!(t4.selected_model_id()?, &ModelId::from("efficient"));
        assert!(t4.state.extra.is_empty());
        Ok(())
    }

    /// Non-transport aggregation failures remain typed and do not silently change targets.
    #[tokio::test]
    async fn preserves_non_transport_stream_errors() -> Result<()> {
        let serve = |target: ModelId, _request: Request| async move {
            match target.as_str() {
                "efficient" => Ok(streamed_then_error(LlmClientError::InvalidResponse {
                    source: Box::new(std::io::Error::other("invalid stream event")),
                })),
                other => panic!("unexpected call to {other}"),
            }
        };
        let mut request = classify_request();
        request.llm_request.stream = true;

        match test_drive_with_models(escalation_router()?, request, runtime_models(), serve).await {
            Err(LibsyError::ClientCall {
                target,
                source: LlmClientError::InvalidResponse { .. },
            }) => {
                assert_eq!(target, "efficient");
                Ok(())
            }
            Err(other) => panic!("expected InvalidResponse client error, got {other:?}"),
            Ok(_) => panic!("expected stream aggregation to fail"),
        }
    }
}
