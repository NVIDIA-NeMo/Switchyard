// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenAI Decisions calls using the provider-neutral decision IR.

use std::collections::BTreeMap;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::{Url, header::HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};
use switchyard_protocol::{
    AttemptOutcome, BooleanEstimate, CallUsageContext, DecisionAnswer, DecisionKind,
    DecisionRequest, DecisionResponse, DecisionValue, ModelId, Probability, ProviderConfidence,
    RoutedDecisionClient, ScoreValue, Usage,
};

use crate::attempt_usage::AttemptUsageGuard;
use crate::client::convert_reqwest_error;
use crate::decision_usage::{openai_decision_usage, send_decision_request};
use crate::{LlmClientError, Result};

/// Serves typed questions through OpenAI's Decisions API.
pub struct OpenAiDecisionClient {
    usage: crate::usage_stats::UsageStats,
    client: reqwest::Client,
    endpoint: Url,
    /// Sent as a bearer token. `None` sends no `Authorization` header.
    api_key: Option<String>,
}

impl OpenAiDecisionClient {
    /// `endpoint` includes `/v1/decisions`. Each call makes one attempt, with
    /// `timeout` covering both the request and response body.
    pub fn new(endpoint: Url, api_key: Option<String>, timeout: Duration) -> Result<Self> {
        if let Some(api_key) = &api_key
            && HeaderValue::try_from(format!("Bearer {api_key}")).is_err()
        {
            return Err(LlmClientError::Configuration {
                message: "OpenAI Decisions API key cannot be encoded as an HTTP header".into(),
            });
        }
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(convert_reqwest_error)?;
        Ok(Self {
            usage: Default::default(),
            client,
            endpoint,
            api_key,
        })
    }

    /// Counts direct decisions that do not already have a host observer.
    pub fn usage_stats(&self) -> &crate::usage_stats::UsageStats {
        &self.usage
    }

    // Start observation only after encoding and building a dispatchable request.
    async fn call_inner(
        &self,
        request: DecisionRequest,
        context: Option<CallUsageContext>,
        attempt: &mut AttemptUsageGuard,
    ) -> Result<DecisionResponse> {
        let mut builder = self.client.post(self.endpoint.clone());
        if let Some(api_key) = &self.api_key {
            builder = builder.bearer_auth(api_key);
        }
        let outgoing = builder
            .json(&encode(&request)?)
            .build()
            .map_err(convert_reqwest_error)?;
        *attempt = AttemptUsageGuard::new(context.or_else(|| {
            self.usage.call(
                request.model.as_ref()?,
                switchyard_protocol::CallPurpose::Decision,
            )
        }));
        let (status, headers, body) =
            send_decision_request(&self.client, outgoing, attempt, openai_decision_usage).await?;
        if !status.is_success() {
            let body = String::from_utf8_lossy(&body);
            return Err(LlmClientError::UpstreamHttp {
                status,
                body: match &self.api_key {
                    Some(api_key) => body.replace(api_key, "[REDACTED]"),
                    None => body.into_owned(),
                },
                headers: Box::new(headers),
            });
        }
        crate::payload_capture::record("response", || String::from_utf8_lossy(&body));
        tracing::trace!(body = %String::from_utf8_lossy(&body), "OpenAI Decisions decision response");
        let response: WireResponse =
            serde_json::from_slice(&body).map_err(|source| LlmClientError::InvalidResponse {
                source: Box::new(source),
            })?;
        let mut questions = request.questions;
        let mut answers = BTreeMap::new();
        for answer in response.answers {
            let invalid = || {
                LlmClientError::ResponseTranslation(format!(
                    "OpenAI Decisions answer {:?} has an unexpected question name, kind, or value",
                    answer.name,
                ))
            };
            let question = questions.remove(&answer.name).ok_or_else(invalid)?;
            let value = match (&question.kind, answer.value) {
                (DecisionKind::Boolean { .. }, WireValue::Predicate { probability }) => {
                    DecisionValue::Boolean(BooleanEstimate::ProbabilityTrue(probability))
                }
                (
                    DecisionKind::Choice { options },
                    WireValue::Choice {
                        choice,
                        probabilities,
                    },
                ) => {
                    let count = probabilities.len();
                    let probabilities: BTreeMap<_, _> = probabilities
                        .into_iter()
                        .map(|p| (p.value, p.probability))
                        .collect();
                    if count != options.len()
                        || probabilities.len() != options.len()
                        || !options.iter().any(|option| option.id == choice)
                        || options
                            .iter()
                            .any(|option| !probabilities.contains_key(&option.id))
                    {
                        return Err(invalid());
                    }
                    DecisionValue::Choice {
                        selected: choice,
                        probabilities: Some(probabilities),
                    }
                }
                (
                    DecisionKind::Score { levels },
                    WireValue::Score {
                        score,
                        probabilities,
                    },
                ) => {
                    let mut probabilities = probabilities;
                    probabilities.sort_by_key(|p| p.value);
                    if levels.is_empty()
                        || !(0.0..=(levels.len() - 1) as f64).contains(&score.0)
                        || probabilities.len() != levels.len()
                        || probabilities
                            .iter()
                            .enumerate()
                            .any(|(index, p)| p.value != index)
                    {
                        return Err(invalid());
                    }
                    DecisionValue::Score {
                        value: score,
                        probabilities: Some(
                            probabilities.into_iter().map(|p| p.probability).collect(),
                        ),
                    }
                }
                (_, WireValue::Refusal) => DecisionValue::Refusal,
                _ => return Err(invalid()),
            };
            answers.insert(
                answer.name,
                DecisionAnswer {
                    value,
                    provider_confidence: answer.confidence,
                },
            );
        }
        if !questions.is_empty() {
            return Err(LlmClientError::ResponseTranslation(
                "OpenAI Decisions answer names do not match the requested question keys".into(),
            ));
        }
        let usage = response.usage;
        let cached = usage.input_tokens_details.cached_tokens;
        let created = usage.input_tokens_details.cache_write_tokens;
        Ok(DecisionResponse {
            id: None,
            model: Some(response.model),
            answers,
            usage: Usage {
                input_tokens: Some(
                    usage
                        .input_tokens
                        .saturating_sub(cached)
                        .saturating_sub(created),
                ),
                cache: Usage::cache_details(Some(cached), Some(created)),
                output_tokens: Some(usage.output_tokens),
                total_tokens: Some(usage.total_tokens),
                reasoning_tokens: Some(usage.output_tokens_details.reasoning_tokens),
                ..Usage::default()
            },
        })
    }
}

#[async_trait]
impl RoutedDecisionClient for OpenAiDecisionClient {
    async fn call(&self, request: DecisionRequest) -> Result<DecisionResponse> {
        self.call_with_usage_observer(request, None).await
    }

    async fn call_with_usage_observer(
        &self,
        request: DecisionRequest,
        context: Option<CallUsageContext>,
    ) -> Result<DecisionResponse> {
        let mut attempt = AttemptUsageGuard::new(None);
        let result = self.call_inner(request, context, &mut attempt).await;
        attempt.finish(if result.is_ok() {
            AttemptOutcome::Success
        } else {
            AttemptOutcome::Error
        });
        result
    }
}

fn encode(request: &DecisionRequest) -> Result<Value> {
    let model = request
        .model
        .as_ref()
        .ok_or_else(|| LlmClientError::InvalidRequest {
            message: "OpenAI Decisions requires a selected model".into(),
        })?;
    let questions: Vec<_> = request
        .questions
        .iter()
        .map(|(name, question)| {
            let mut wire = json!({"name": name, "instructions": text(&question.instructions)});
            match &question.kind {
                DecisionKind::Boolean {
                    true_description,
                    false_description,
                } => {
                    wire["type"] = json!("predicate");
                    if true_description.is_some() || false_description.is_some() {
                        wire["instructions"] = json!(
                            json!({
                                "instructions": question.instructions,
                                "true": true_description, "false": false_description,
                            })
                            .to_string()
                        );
                    }
                }
                DecisionKind::Choice { options } => {
                    wire["type"] = json!("choice");
                    wire["choices"] = Value::Array(
                        options
                            .iter()
                            .map(|option| {
                                let mut choice = json!({"value": option.id});
                                if let Some(description) = &option.description {
                                    choice["description"] = json!(text(description));
                                }
                                choice
                            })
                            .collect(),
                    );
                }
                DecisionKind::Score { levels } => {
                    wire["type"] = json!("score");
                    wire["levels"] = Value::Array(
                        levels
                            .iter()
                            .map(|level| json!({"label": text(level)}))
                            .collect(),
                    );
                }
            }
            wire
        })
        .collect();
    // OpenAI Decisions accepts a string or its own message items. Sending the
    // input as text avoids translating each message and tool block.
    Ok(json!({"model": model, "input": text(&request.input), "questions": questions}))
}

// OpenAI requires text; retain structured IR content as JSON rather than dropping it.
fn text(value: &Value) -> String {
    value
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| value.to_string())
}

#[derive(Deserialize)]
struct WireResponse {
    model: ModelId,
    answers: Vec<WireAnswer>,
    usage: WireUsage,
}

#[derive(Deserialize)]
struct WireAnswer {
    name: String,
    #[serde(flatten)]
    value: WireValue,
    confidence: Option<ProviderConfidence>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireValue {
    Predicate {
        probability: Probability,
    },
    Choice {
        choice: String,
        probabilities: Vec<WireProbability<String>>,
    },
    Score {
        score: ScoreValue,
        probabilities: Vec<WireProbability<usize>>,
    },
    Refusal,
}

#[derive(Deserialize)]
struct WireProbability<T> {
    value: T,
    probability: Probability,
}

#[derive(Deserialize)]
struct WireUsage {
    input_tokens: u64,
    output_tokens: u64,
    total_tokens: u64,
    input_tokens_details: InputTokenDetails,
    output_tokens_details: OutputTokenDetails,
}

#[derive(Deserialize)]
struct InputTokenDetails {
    cached_tokens: u64,
    cache_write_tokens: u64,
}

#[derive(Deserialize)]
struct OutputTokenDetails {
    reasoning_tokens: u64,
}
