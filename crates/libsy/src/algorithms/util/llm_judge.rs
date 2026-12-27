// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared LLM judge primitives.
//!
//! [`Judge`] owns algorithm-specific request construction and verdict parsing.
//! [`JudgeClassifier`] owns the judge model call and hands its verdict to a policy that chooses
//! the route.

use std::marker::PhantomData;
use std::time::Duration;

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde_json::Value;
use switchyard_protocol::{
    AggLlmResponse, CallPurpose, Category, InstructionBlock, LlmRequest, Message, ModelId,
    OutputParams, Role, completion_text,
};

use super::robustness::{safe_client_error, safe_error_summary};

use super::classifier_contract::ClassifierContract;
use crate::core::algorithm::Driver;
use crate::core::classifier::{Classification, Classifier};
use crate::core::state::State;
use crate::{LibsyError, Result};
use switchyard_protocol::{LlmClientError, Request, Response};

/// Builds the classifier-specific message view presented to a structured judge.
pub(crate) trait ClassifierInput: Send + Sync {
    // Input limits must fail before judge execution so fail-open cannot bypass them.
    fn validate_request(&self, _request: &Request) -> Result<()> {
        Ok(())
    }

    fn build_messages(&self, state: &State, request: &Request) -> Vec<Message>;
}

/// Converts one structured model response into the verdict type consumed by a policy.
pub(crate) trait VerdictDecoder: Send + Sync {
    type Verdict: DeserializeOwned + Send + Sync;

    fn decode(
        &self,
        response: &AggLlmResponse,
        contract: &ClassifierContract,
    ) -> Result<Self::Verdict>;
}

/// Deserializes a structured response directly into a typed verdict.
pub(crate) struct SerdeDecoder<V> {
    verdict: PhantomData<fn() -> V>,
}

impl<V> SerdeDecoder<V> {
    pub(crate) const fn new() -> Self {
        Self {
            verdict: PhantomData,
        }
    }
}

impl<V> VerdictDecoder for SerdeDecoder<V>
where
    V: DeserializeOwned + Send + Sync,
{
    type Verdict = V;

    fn decode(
        &self,
        response: &AggLlmResponse,
        contract: &ClassifierContract,
    ) -> Result<Self::Verdict> {
        if !contract.validates_locally() {
            return parse_json_verdict(response);
        }
        let verdict = parse_json_verdict::<Value>(response)?;
        contract.validate_verdict(&verdict)?;
        serde_json::from_value(verdict).map_err(|error| LibsyError::AlgorithmError {
            message: format!(
                "judge reply did not parse as {}: {error}",
                std::any::type_name::<Self::Verdict>()
            ),
        })
    }
}

/// Parses a JSON value and enforces the custom contract's compiled response schema.
pub(crate) struct JsonSchemaDecoder;

impl JsonSchemaDecoder {
    pub(crate) const fn new() -> Self {
        Self
    }
}

impl VerdictDecoder for JsonSchemaDecoder {
    type Verdict = Value;

    fn decode(
        &self,
        response: &AggLlmResponse,
        contract: &ClassifierContract,
    ) -> Result<Self::Verdict> {
        let verdict = parse_json_verdict(response)?;
        contract.validate_verdict(&verdict)?;
        Ok(verdict)
    }
}

/// Runtime limits shared by structured classifier judges.
pub(crate) struct JudgeRuntimeConfig {
    max_output_tokens: u64,
    /// Whole-consultation bound the route places on its judge.
    deadline_ms: Option<u64>,
}

impl JudgeRuntimeConfig {
    pub(crate) fn new(max_output_tokens: u64) -> Result<Self> {
        if max_output_tokens == 0 {
            return Err(LibsyError::AlgorithmError {
                message: "max_output_tokens must be at least 1".to_string(),
            });
        }
        Ok(Self {
            max_output_tokens,
            deadline_ms: None,
        })
    }

    /// Bounds the whole judge consultation — the model call and the response drain — not
    /// only the HTTP call. A `0` deadline is a configuration error, not "unbounded".
    pub(crate) fn with_deadline_ms(mut self, deadline_ms: Option<u64>) -> Result<Self> {
        match deadline_ms {
            None => {}
            Some(0) => {
                return Err(LibsyError::AlgorithmError {
                    message: "judge_deadline_ms must be at least 1".to_string(),
                });
            }
            Some(deadline_ms) => self.deadline_ms = Some(deadline_ms),
        }
        Ok(self)
    }
}

/// Reusable structured judge assembled from an input view, contract, and verdict decoder.
pub(crate) struct StructuredJudge<I, D> {
    input: I,
    contract: ClassifierContract,
    decoder: D,
    runtime: JudgeRuntimeConfig,
}

impl<I, D> StructuredJudge<I, D> {
    pub(crate) fn new(
        input: I,
        contract: ClassifierContract,
        decoder: D,
        runtime: JudgeRuntimeConfig,
    ) -> Self {
        Self {
            input,
            contract,
            decoder,
            runtime,
        }
    }

    #[cfg(test)]
    pub(crate) fn contract(&self) -> &ClassifierContract {
        &self.contract
    }
}

impl<I, D> Judge for StructuredJudge<I, D>
where
    I: ClassifierInput,
    D: VerdictDecoder,
{
    type Verdict = D::Verdict;

    fn validate_request(&self, request: &Request) -> Result<()> {
        self.input.validate_request(request)
    }

    fn build_request(&self, state: &State, request: &Request) -> Request {
        let messages = self.input.build_messages(state, request);
        Request {
            llm_request: LlmRequest {
                model: request.llm_request.model.clone(),
                instructions: vec![InstructionBlock {
                    role: Role::System,
                    content: Message::text(Role::System, self.contract.system_prompt().to_string())
                        .content,
                }],
                messages,
                output: OutputParams {
                    max_output_tokens: Some(self.runtime.max_output_tokens),
                    response_format: Some(self.contract.response_format().clone()),
                    ..OutputParams::default()
                },
                ..LlmRequest::default()
            },
            raw_request: None,
            metadata: request.metadata.clone(),
        }
    }

    fn deadline_ms(&self) -> Option<u64> {
        self.runtime.deadline_ms
    }

    fn parse(&self, response: &AggLlmResponse) -> Result<Self::Verdict> {
        self.decoder.decode(response, &self.contract)
    }
}

/// Builds and parses requests for one algorithm-specific LLM judge.
pub trait Judge: Send + Sync {
    type Verdict: DeserializeOwned + Send + Sync;

    /// Reject invalid input before calling the judge or applying verdict fallback.
    fn validate_request(&self, _request: &Request) -> Result<()> {
        Ok(())
    }

    fn build_request(&self, state: &State, request: &Request) -> Request;

    /// Whole-consultation bound in milliseconds the classifier enforces around the judge
    /// call and its response drain. `None` leaves the consultation unbounded.
    fn deadline_ms(&self) -> Option<u64> {
        None
    }

    fn parse(&self, response: &AggLlmResponse) -> Result<Self::Verdict> {
        parse_json_verdict(response)
    }
}

/// Converts a parsed verdict, or an unavailable verdict, into a routing classification.
/// Consider this as a deterministic policy which can act on the signals predicted from the classifier
/// and choose the route based on the verdict.
pub trait JudgePolicy: Send + Sync {
    type Verdict: Send + Sync;

    fn to_classification(
        &self,
        verdict: Option<&Self::Verdict>,
        driver: &Driver,
    ) -> Result<Classification>;
}

type EvidenceFn<V, P> = fn(&P, Option<&V>) -> Option<Value>;

/// A classifier that calls the runtime judge models and routes through its verdict policy.
pub struct JudgeClassifier<J, P>
where
    J: Judge,
    P: JudgePolicy<Verdict = J::Verdict>,
{
    judge: J,
    policy: P,
    recover_errors: bool,
    strict_verdicts: bool,
    evidence: Option<EvidenceFn<J::Verdict, P>>,
}

impl<J, P> JudgeClassifier<J, P>
where
    J: Judge,
    P: JudgePolicy<Verdict = J::Verdict>,
{
    /// Combines a judge with a verdict policy.
    pub fn new(judge: J, policy: P) -> Self {
        Self {
            judge,
            policy,
            recover_errors: false,
            strict_verdicts: false,
            evidence: None,
        }
    }

    /// Lets the judge policy recover from client failures, including deadlines.
    pub(crate) fn with_error_recovery(mut self, enabled: bool) -> Self {
        self.recover_errors = enabled;
        self
    }

    /// Rejects invalid or unreadable judge replies instead of falling back to the policy default.
    pub(crate) fn with_strict_verdicts(mut self, enabled: bool) -> Self {
        self.strict_verdicts = enabled;
        self
    }

    /// Enables bounded evidence for built-in judges without widening the public policy trait.
    pub(crate) fn with_evidence(mut self, evidence: EvidenceFn<J::Verdict, P>) -> Self {
        self.evidence = Some(evidence);
        self
    }

    /// Adds fail-open evidence only for evidence-enabled judges and preserves an earlier decision.
    fn report_fail_open(
        &self,
        driver: &Driver,
        error: String,
        reason: &'static str,
    ) -> &'static str {
        let judge_target = driver
            .first_model_for(&Category::Judge)
            .map(|c| driver.provider_model(c).as_str())
            .unwrap_or("missing");
        report_fail_open(judge_target, error, reason);
        if self.evidence.is_some() {
            driver.set_evidence_if_empty(serde_json::json!({
                "source": "fail_open",
                "reason_code": reason,
            }));
        }
        reason
    }

    /// Consults the judge, retaining a bounded reason when a consultation fails open.
    /// The deadline covers both the model call and response drain. Deadline errors
    /// stop the run when recovery is disabled.
    pub(crate) async fn verdict(
        &self,
        state: &mut State,
        request: &Request,
        driver: &Driver,
        judge_models: &[ModelId],
    ) -> Result<std::result::Result<J::Verdict, &'static str>> {
        let judge_model = judge_models.first().ok_or(LibsyError::NoTargets)?.as_str();

        tracing::info!(target = judge_model, "consulting llm judge");
        let judge_request = self.judge.build_request(state, request);
        let consult = async {
            let response = match driver
                .call_model_with_purpose(
                    judge_request,
                    judge_models.to_vec(),
                    self.recover_errors,
                    CallPurpose::Routing,
                )
                .await
            {
                Ok(response) => response,
                Err(error) if !self.recover_errors => return Err(error),
                Err(error) => {
                    return Ok(Err(self.report_fail_open(
                        driver,
                        safe_error_summary(&error),
                        libsy_error_reason(&error),
                    )));
                }
            };
            let verdict = match response.llm_response.into_agg().await {
                Ok(aggregate) => match self.judge.parse(&aggregate) {
                    Ok(verdict) => Ok(verdict),
                    Err(_) if self.strict_verdicts => {
                        return Err(LibsyError::invalid_decision(
                            judge_models[0].clone(),
                            "classifier verdict did not match the expected schema",
                        ));
                    }
                    Err(error) => Err(self.report_fail_open(
                        driver,
                        safe_error_summary(&error),
                        "parse_error",
                    )),
                },
                Err(error) if self.strict_verdicts => {
                    return Err(LibsyError::invalid_decision(
                        judge_models[0].clone(),
                        safe_client_error(&error),
                    ));
                }
                Err(error) => Err(self.report_fail_open(
                    driver,
                    safe_client_error(&error),
                    client_error_reason(&error),
                )),
            };
            Ok(verdict)
        };
        let verdict = match self.judge.deadline_ms() {
            None => consult.await?,
            Some(deadline_ms) => {
                match tokio::time::timeout(Duration::from_millis(deadline_ms), consult).await {
                    Ok(verdict) => verdict?,
                    Err(_) => {
                        let error = format!(
                            "judge consultation exceeded judge_deadline_ms of {deadline_ms}ms"
                        );
                        self.report_fail_open(driver, error.clone(), "deadline");
                        if !self.recover_errors {
                            return Err(LibsyError::client_call(
                                ModelId::from(judge_model),
                                LlmClientError::Timeout {
                                    source: Box::new(std::io::Error::other(error)),
                                },
                            ));
                        }
                        Err("deadline")
                    }
                }
            }
        };
        Ok(verdict)
    }

    /// Classifies and records one judge consultation.
    pub(crate) fn classify_verdict(
        &self,
        verdict: &std::result::Result<J::Verdict, &'static str>,
        driver: &Driver,
    ) -> Result<Classification> {
        let classification = self
            .policy
            .to_classification(verdict.as_ref().ok(), driver)?;
        let evidence = self.evidence.and_then(|evidence| match verdict.as_ref() {
            Ok(verdict) => evidence(&self.policy, Some(verdict)),
            Err(reason) => Some(serde_json::json!({"source": "fail_open", "reason_code": reason})),
        });
        driver.record_judgment(classification.argmax(false)?, evidence.clone());
        if let Some(evidence) = evidence {
            match &classification {
                Classification::Scores(scores) if !scores.is_empty() => {
                    driver.set_evidence(evidence);
                }
                _ => driver.set_evidence_if_empty(evidence),
            }
        }
        Ok(classification)
    }
}

/// Logs and counts a judge failure with a bounded label that excludes message content.
/// `error` must already be redacted: `LlmClientError::UpstreamHttp`'s `Display` interpolates the
/// raw upstream body, which can quote the conversation back. Callers pass a
/// `robustness::safe_*` summary rather than the error itself.
pub(crate) fn report_fail_open(judge_model: &str, error: String, reason: &'static str) {
    tracing::warn!(
        target: "libsy",
        judge_model,
        reason,
        error = %error,
        "judge verdict unavailable; routing without one"
    );
    crate::observability::record_classifier_fail_open(judge_model, reason);
}

/// Returns a bounded reason for a judge call that failed at the libsy layer.
pub(crate) fn libsy_error_reason(error: &LibsyError) -> &'static str {
    match error {
        LibsyError::ClientCall { source, .. } => client_error_reason(source),
        LibsyError::InvalidDecision { .. } => "invalid_verdict",
        _ => "call_error",
    }
}

/// Returns a bounded reason from the error kind and HTTP status only.
fn client_error_reason(error: &LlmClientError) -> &'static str {
    match error {
        LlmClientError::Timeout { .. } => "timeout",
        LlmClientError::Transport { .. } => "transport",
        LlmClientError::UpstreamHttp { status, .. } if status.is_server_error() => "upstream_5xx",
        LlmClientError::UpstreamHttp { .. } => "upstream_non_5xx",
        LlmClientError::InvalidResponse { .. } | LlmClientError::ResponseTranslation(_) => {
            "invalid_response"
        }
        _ => "client_error",
    }
}

#[async_trait]
impl<J, P> Classifier for JudgeClassifier<J, P>
where
    J: Judge,
    P: JudgePolicy<Verdict = J::Verdict>,
{
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let judge_models = driver.models_for(&Category::Judge);
        if judge_models.is_empty() {
            return Err(LibsyError::AlgorithmError {
                message: "no models available for category Judge".to_string(),
            });
        }
        self.judge.validate_request(request)?;
        let verdict = self.verdict(state, request, driver, judge_models).await?;
        let classification = self.classify_verdict(&verdict, driver)?;
        // A judge consultation is a side call, never the turn's answer.
        Ok((classification, None))
    }
}

fn parse_json_verdict<T: DeserializeOwned>(response: &AggLlmResponse) -> Result<T> {
    // Providers sometimes wrap otherwise valid JSON in a Markdown fence.
    let reply = completion_text(response);
    serde_json::from_str(strip_json_fence(reply.trim())).map_err(|err| LibsyError::AlgorithmError {
        message: format!(
            "judge reply did not parse as {}: {err}",
            std::any::type_name::<T>()
        ),
    })
}

fn strip_json_fence(text: &str) -> &str {
    let Some(rest) = text.strip_prefix("```") else {
        return text;
    };
    let rest = rest.strip_prefix("json").unwrap_or(rest);
    let rest = rest.trim_start_matches(['\n', '\r']);
    rest.strip_suffix("```").map(str::trim).unwrap_or(rest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::algorithm::RuntimeModels;
    use std::sync::Arc;

    use futures::StreamExt;
    use http::StatusCode;
    use serde::Deserialize;
    use switchyard_protocol::{ContentBlock, LlmClientError, text_request, text_response};

    use crate::core::algorithm::Step;
    use crate::core::classifier::Score;
    use switchyard_protocol::{LlmResponse, LlmResponseChunk, Response};

    const VERDICT: &str = r#"{"ok":true}"#;

    #[derive(Debug, Deserialize, PartialEq)]
    struct TestVerdict {
        ok: bool,
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct ScoreVerdict {
        score: f64,
    }

    struct TestJudge;

    impl Judge for TestJudge {
        type Verdict = TestVerdict;

        fn build_request(&self, _state: &State, request: &Request) -> Request {
            request.clone()
        }
    }

    /// Reports only whether a verdict arrived.
    struct TestPolicy;

    impl JudgePolicy for TestPolicy {
        type Verdict = TestVerdict;

        fn to_classification(
            &self,
            verdict: Option<&Self::Verdict>,
            _driver: &Driver,
        ) -> Result<Classification> {
            let target = if verdict.is_some() {
                "verdict"
            } else {
                "no-verdict"
            };
            Ok(Classification::Scores(vec![Score {
                target: ModelId::from(target),
                confidence: 1.0,
                category: None,
                target_locked: false,
            }]))
        }
    }

    fn classifier() -> JudgeClassifier<TestJudge, TestPolicy> {
        JudgeClassifier::new(TestJudge, TestPolicy)
    }

    fn request() -> Request {
        Request {
            llm_request: text_request(Some("auto".to_string()), "judge this"),
            raw_request: None,
            metadata: None,
        }
    }

    #[test]
    fn the_verdict_is_read_from_the_completion() -> Result<()> {
        // A judge's reasoning is not its answer: only `content` carries the verdict, so a
        // reply that never reached one — a run truncated mid-thought — is an error rather
        // than a guess.
        let mut response = text_response(None, VERDICT);
        if let Some(output) = response.outputs.first_mut() {
            output.content.insert(
                0,
                ContentBlock::Reasoning {
                    text: r#"{"ok":false}"#.to_string(),
                    signature: None,
                    details: Vec::new(),
                },
            );
        }
        let parsed: TestVerdict = parse_json_verdict(&response)?;
        assert_eq!(parsed, TestVerdict { ok: true });

        assert!(parse_json_verdict::<TestVerdict>(&text_response(None, "still thinking")).is_err());
        Ok(())
    }

    #[test]
    fn typed_decoder_enforces_a_json_object_contract_locally() -> Result<()> {
        use super::super::classifier_contract::{
            ClassifierContractConfig, ClassifierResponseFormat,
        };

        let config = ClassifierContractConfig::default()
            .with_response_format_type(ClassifierResponseFormat::JsonObject);
        let contract = ClassifierContract::from_config(
            &config,
            "Return one JSON score.",
            r#"{
                "type": "json_schema",
                "json_schema": {
                    "name": "ScoreVerdict",
                    "schema": {
                        "type": "object",
                        "properties": {"score": {"type": "number"}},
                        "required": ["score"],
                        "additionalProperties": false
                    }
                }
            }"#,
        )?;
        let decoder = SerdeDecoder::<ScoreVerdict>::new();

        let error = decoder
            .decode(
                &text_response(None, r#"{"score":0.5,"unexpected":true}"#),
                &contract,
            )
            .expect_err("an extra property should fail the local schema");

        assert!(error.to_string().contains("did not match response_schema"));
        assert_eq!(
            decoder.decode(&text_response(None, r#"{"score":0.5}"#), &contract)?,
            ScoreVerdict { score: 0.5 }
        );
        Ok(())
    }

    fn buffered(completion: &str) -> Response {
        Response {
            llm_response: LlmResponse::Agg(text_response(None, completion)),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        }
    }

    fn streamed(chunks: Vec<LlmResponseChunk>) -> Response {
        Response {
            llm_response: LlmResponse::Stream(
                futures::stream::iter(chunks.into_iter().map(|chunk| Ok(chunk.into()))).boxed(),
            ),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        }
    }

    fn streamed_then_failing(chunk: LlmResponseChunk) -> Response {
        let items = futures::stream::iter([
            Ok(chunk.into()),
            Err(LlmClientError::Timeout {
                source: Box::new(std::io::Error::other("stream died")),
            }),
        ]);
        Response {
            llm_response: LlmResponse::Stream(items.boxed()),
            metadata: None,
            upstream_headers: http::HeaderMap::new(),
        }
    }

    fn selected(classification: Classification) -> Result<ModelId> {
        classification
            .argmax(false)?
            .map(|score| score.target)
            .ok_or_else(|| LibsyError::AlgorithmError {
                message: "policy abstained".to_string(),
            })
    }

    /// Serves the single offloaded judge call with `reply` through a standalone step receiver.
    async fn score_served_with(reply: Result<Response>) -> Result<ModelId> {
        let models = RuntimeModels::new([(Category::Judge, vec![ModelId::from("judge")])].into());
        let (driver, step_rx) = Driver::new("test", Arc::new(models));
        let mut steps = tokio_stream::wrappers::ReceiverStream::new(step_rx);
        let classifier = classifier()
            .with_error_recovery(true)
            .with_evidence(|_, _| None);
        driver.set_evidence(serde_json::json!({"reason_code": "earlier"}));
        let mut state = State::default();
        let mut request = request();

        let serve = async {
            if let Some(Ok(Step::CallModel(call))) = steps.next().await {
                let _ = call.respond(std::future::ready(reply)).await;
            }
        };
        let (classification, ()) =
            tokio::join!(classifier.score(&mut state, &mut request, &driver), serve);
        let (classification, _) = classification?;
        let target = selected(classification)?;
        driver
            .finish(Ok(crate::RoutingOutcome::route_to(
                target.clone(),
                vec![],
                request,
            )))
            .await?;
        let Some(Ok(Step::Done(outcome))) = steps.next().await else {
            panic!("missing outcome");
        };
        let judgments = outcome.metadata.expect("metadata").judgments;
        assert_eq!(judgments.len(), 1);
        if target == "no-verdict" {
            let reason = judgments[0].evidence.as_ref().expect("failure reason")["reason_code"]
                .as_str()
                .expect("reason code");
            assert_ne!(reason, "earlier");
        }
        Ok(target)
    }

    #[tokio::test]
    async fn a_buffered_verdict_reaches_the_policy() -> Result<()> {
        assert_eq!(score_served_with(Ok(buffered(VERDICT))).await?, "verdict");
        Ok(())
    }

    #[tokio::test]
    async fn a_streamed_verdict_is_drained_before_parsing() -> Result<()> {
        let chunks = VERDICT
            .chars()
            .map(|character| LlmResponseChunk::TextDelta {
                index: 0,
                text: character.to_string(),
            })
            .collect();
        assert_eq!(score_served_with(Ok(streamed(chunks))).await?, "verdict");
        Ok(())
    }

    #[tokio::test]
    async fn an_in_band_stream_error_falls_back_to_the_policy() -> Result<()> {
        let chunks = vec![
            LlmResponseChunk::TextDelta {
                index: 0,
                text: "{\"ok\":".to_string(),
            },
            LlmResponseChunk::StreamError {
                message: "upstream exploded".to_string(),
            },
        ];
        assert_eq!(score_served_with(Ok(streamed(chunks))).await?, "no-verdict");
        Ok(())
    }

    #[tokio::test]
    async fn a_transport_failure_mid_stream_falls_back_to_the_policy() -> Result<()> {
        let partial = LlmResponseChunk::TextDelta {
            index: 0,
            text: "{\"ok\":".to_string(),
        };
        assert_eq!(
            score_served_with(Ok(streamed_then_failing(partial))).await?,
            "no-verdict"
        );
        Ok(())
    }

    #[tokio::test]
    async fn an_unparseable_reply_falls_back_to_the_policy() -> Result<()> {
        assert_eq!(
            score_served_with(Ok(buffered("sorry, I can't help with that"))).await?,
            "no-verdict"
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_failed_judge_call_falls_back_to_the_policy() -> Result<()> {
        let error = LibsyError::client_call(
            "judge",
            LlmClientError::Timeout {
                source: Box::new(std::io::Error::other("judge unreachable")),
            },
        );
        assert_eq!(score_served_with(Err(error)).await?, "no-verdict");
        Ok(())
    }

    #[test]
    fn client_errors_map_to_bounded_fail_open_reasons() {
        let cases = vec![
            (
                LlmClientError::Timeout {
                    source: "deadline exceeded".into(),
                },
                "timeout",
            ),
            (
                LlmClientError::Transport {
                    source: "connection refused".into(),
                },
                "transport",
            ),
            (
                LlmClientError::UpstreamHttp {
                    status: StatusCode::INTERNAL_SERVER_ERROR,
                    body: "server error".to_string(),
                    headers: Box::default(),
                },
                "upstream_5xx",
            ),
            (
                LlmClientError::UpstreamHttp {
                    status: StatusCode::FOUND,
                    body: "redirect".to_string(),
                    headers: Box::default(),
                },
                "upstream_non_5xx",
            ),
            (
                LlmClientError::InvalidResponse {
                    source: "invalid JSON".into(),
                },
                "invalid_response",
            ),
            (
                LlmClientError::General("unexpected client failure".to_string()),
                "client_error",
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(client_error_reason(&error), expected);
        }

        let error = LibsyError::AlgorithmError {
            message: "driver failed".to_string(),
        };
        assert_eq!(libsy_error_reason(&error), "call_error");
    }

    #[test]
    fn fenced_replies_parse_as_verdicts() -> Result<()> {
        let judge = TestJudge;
        for reply in ["```json\n{\"ok\":true}\n```", "```\n{\"ok\":true}\n```"] {
            assert!(judge.parse(&text_response(None, reply))?.ok);
        }
        Ok(())
    }

    #[test]
    fn a_zero_judge_deadline_is_a_configuration_error() -> Result<()> {
        assert!(
            JudgeRuntimeConfig::new(16)?
                .with_deadline_ms(Some(0))
                .is_err(),
            "judge_deadline_ms = 0 must be rejected, not read as unbounded"
        );
        assert_eq!(
            JudgeRuntimeConfig::new(16)?
                .with_deadline_ms(None)?
                .deadline_ms,
            None
        );
        assert_eq!(
            JudgeRuntimeConfig::new(16)?
                .with_deadline_ms(Some(250))?
                .deadline_ms,
            Some(250)
        );
        Ok(())
    }
}
