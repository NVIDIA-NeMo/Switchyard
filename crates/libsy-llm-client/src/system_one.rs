// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Buffered System One calls using the provider-neutral decision IR.

use std::collections::BTreeMap;
use std::time::Duration;

use async_trait::async_trait;
use reqwest::Url;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};
use switchyard_protocol::{
    BooleanEstimate, DecisionAnswer, DecisionKind, DecisionRequest, DecisionResponse,
    DecisionValue, ModelId, Probability, ProviderConfidence, RoutedDecisionClient, ScoreValue,
    Usage,
};

use crate::client::convert_reqwest_error;
use crate::{LlmClientError, Result, metrics};

/// Serves decision requests through a System One endpoint, such as TypeSafe's Jev API.
pub struct SystemOneClient {
    client: reqwest::Client,
    endpoint: Url,
    /// Sent as a bearer token. `None` sends no `Authorization` header.
    api_key: Option<String>,
}

impl SystemOneClient {
    /// `endpoint` is the full URL, including `/v1/systemone`. Each call makes one
    /// attempt; `timeout` covers sending the request and reading the response body.
    pub fn new(endpoint: Url, api_key: Option<String>, timeout: Duration) -> Result<Self> {
        if let Some(api_key) = &api_key
            && HeaderValue::try_from(format!("Bearer {api_key}")).is_err()
        {
            return Err(LlmClientError::Configuration {
                message: "System One API key cannot be encoded as an HTTP header".into(),
            });
        }
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(convert_reqwest_error)?;
        Ok(Self {
            client,
            endpoint,
            api_key,
        })
    }
}

/// One raw System One post. The body stays JSON; this client does not translate it.
pub struct SystemOnePassthroughRequest {
    /// Full `/v1/systemone` URL.
    pub endpoint: Url,
    /// Request body, including the provider model id.
    pub body: Value,
    /// Configured bearer token, when the hop has one.
    pub bearer: Option<String>,
    /// Caller `Authorization` value, when this hop forwards it.
    pub authorization: Option<String>,
    /// Extra headers from the target's llm client.
    pub extra_headers: BTreeMap<String, String>,
    /// Bound for this attempt.
    pub timeout: Duration,
}

/// One raw System One reply after the credential that hop sent has been redacted.
pub struct SystemOnePassthroughResponse {
    /// Upstream HTTP status.
    pub status: u16,
    /// Upstream content type, when the reply named one.
    pub content_type: Option<String>,
    /// Upstream body with the hop credential replaced by `[REDACTED]`.
    pub body: Vec<u8>,
    /// Whether the upstream body was read in full.
    pub body_complete: bool,
}

/// Posts a raw System One body with the hop's client settings.
#[derive(Clone)]
pub struct SystemOnePassthroughClient {
    client: reqwest::Client,
}

impl Default for SystemOnePassthroughClient {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemOnePassthroughClient {
    /// Builds a client that does not follow redirects.
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { client }
    }

    /// Posts one attempt, records it, and redacts the credential that hop sent.
    pub async fn post(
        &self,
        request: SystemOnePassthroughRequest,
    ) -> Result<SystemOnePassthroughResponse> {
        let secrets = hop_secrets(
            request.bearer.as_deref(),
            request.authorization.as_deref(),
            &request.extra_headers,
        );
        let mut builder = self.client.post(request.endpoint).json(&request.body);
        builder = apply_extra_headers(builder, &request.extra_headers)?;
        if let Some(bearer) = &request.bearer {
            builder = builder.bearer_auth(bearer);
        } else if let Some(authorization) = &request.authorization {
            builder = builder.header(AUTHORIZATION, authorization);
        }
        let response = builder
            .timeout(request.timeout)
            .send()
            .await
            .inspect_err(|_| metrics::record_upstream_attempt(None))
            .map_err(convert_reqwest_error)?;
        let status = response.status();
        let content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        // A known status still classifies the hop when the body cannot be read.
        let (body, body_complete) = match response.bytes().await {
            Ok(body) => (body.to_vec(), true),
            Err(_) => (Vec::new(), false),
        };
        metrics::record_upstream_attempt(Some(status.as_u16()));
        Ok(SystemOnePassthroughResponse {
            status: status.as_u16(),
            content_type,
            body: strip_extra_header_values(
                redact_credential(body, &secrets),
                &request.extra_headers,
            ),
            body_complete,
        })
    }
}

/// Whether this extra header name carries a credential the hop will send.
pub fn extra_header_carries_credential(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "authorization"
        || lower == "x-api-key"
        || lower == "api-key"
        || lower == "proxy-authorization"
        || lower == "x-auth-token"
        || lower.contains("api-key")
        || lower.contains("api_key")
        || lower.contains("token")
        || lower.contains("secret")
        || lower.contains("authorization")
}

fn apply_extra_headers(
    builder: reqwest::RequestBuilder,
    extra_headers: &BTreeMap<String, String>,
) -> Result<reqwest::RequestBuilder> {
    let mut headers = HeaderMap::with_capacity(extra_headers.len());
    for (name, value) in extra_headers {
        if name.eq_ignore_ascii_case("accept-encoding") {
            return Err(LlmClientError::Configuration {
                message: "System One extra_headers cannot set Accept-Encoding".into(),
            });
        }
        let name =
            HeaderName::from_bytes(name.as_bytes()).map_err(|_| LlmClientError::Configuration {
                message: format!(
                    "System One extra_headers contains invalid HTTP header name {name:?}"
                ),
            })?;
        let value = HeaderValue::from_bytes(value.as_bytes()).map_err(|_| {
            LlmClientError::Configuration {
                message: format!(
                    "System One extra_headers has an invalid HTTP header value for {name:?}"
                ),
            }
        })?;
        headers.insert(name, value);
    }
    Ok(builder.headers(headers))
}

fn hop_secrets(
    bearer: Option<&str>,
    authorization: Option<&str>,
    extra_headers: &BTreeMap<String, String>,
) -> Vec<String> {
    let mut secrets = Vec::new();
    if let Some(bearer) = bearer {
        push_secret(&mut secrets, bearer);
    } else if let Some(authorization) = authorization {
        push_authorization_secret(&mut secrets, authorization);
    }
    for (name, value) in extra_headers {
        if !extra_header_carries_credential(name) {
            continue;
        }
        if name.eq_ignore_ascii_case("authorization") {
            push_authorization_secret(&mut secrets, value);
        } else {
            push_secret(&mut secrets, value);
        }
    }
    secrets
}

fn push_secret(secrets: &mut Vec<String>, secret: &str) {
    if !secret.is_empty() && !secrets.iter().any(|existing| existing == secret) {
        secrets.push(secret.to_string());
    }
}

fn push_authorization_secret(secrets: &mut Vec<String>, authorization: &str) {
    push_secret(secrets, authorization);
    if let Some(token) = authorization
        .strip_prefix("Bearer ")
        .or_else(|| authorization.strip_prefix("bearer "))
    {
        push_secret(secrets, token);
    }
}

fn redact_credential(mut body: Vec<u8>, secrets: &[String]) -> Vec<u8> {
    for secret in secrets {
        body = redact_secret_forms(body, secret);
    }
    body
}

/// Replaces extra-header values whose names carry a credential.
fn strip_extra_header_values(
    mut body: Vec<u8>,
    extra_headers: &BTreeMap<String, String>,
) -> Vec<u8> {
    for (name, value) in extra_headers {
        if !extra_header_carries_credential(name) || value.is_empty() {
            continue;
        }
        body = redact_secret_forms(body, value);
    }
    body
}

fn redact_secret_forms(mut body: Vec<u8>, secret: &str) -> Vec<u8> {
    if secret.is_empty() {
        return body;
    }
    body = replace_bytes(&body, secret.as_bytes(), b"[REDACTED]");
    for escaped in json_escaped_forms(secret) {
        body = replace_bytes(&body, escaped.as_bytes(), b"[REDACTED]");
    }
    body
}

fn json_escaped_forms(secret: &str) -> Vec<String> {
    let mut forms = Vec::new();
    let encoded = Value::String(secret.to_string()).to_string();
    let inner = encoded[1..encoded.len() - 1].to_string();
    if inner != secret {
        forms.push(inner);
    }
    if secret.contains('/') {
        let slash_escaped = secret.replace('/', "\\/");
        if slash_escaped != secret && !forms.iter().any(|form| form == &slash_escaped) {
            forms.push(slash_escaped);
        }
    }
    forms
}

fn replace_bytes(body: &[u8], needle: &[u8], replacement: &[u8]) -> Vec<u8> {
    if needle.is_empty() {
        return body.to_vec();
    }
    let mut out = Vec::with_capacity(body.len());
    let mut index = 0;
    while index < body.len() {
        if body[index..].starts_with(needle) {
            out.extend_from_slice(replacement);
            index += needle.len();
        } else {
            out.push(body[index]);
            index += 1;
        }
    }
    out
}

#[async_trait]
impl RoutedDecisionClient for SystemOneClient {
    async fn call(&self, request: DecisionRequest) -> Result<DecisionResponse> {
        let mut builder = self.client.post(self.endpoint.clone());
        if let Some(api_key) = &self.api_key {
            builder = builder.bearer_auth(api_key);
        }
        let builder = builder.json(&encode(&request)?);
        let mut response = async {
            let request = builder.build()?;
            if let Some(body) = request.body().and_then(reqwest::Body::as_bytes) {
                crate::payload_capture::record("request", || String::from_utf8_lossy(body));
            }
            self.client.execute(request).await
        }
        .await
        .inspect_err(|_| metrics::record_upstream_attempt(None))
        .map_err(convert_reqwest_error)?;
        let status = response.status();
        let headers = std::mem::take(response.headers_mut());
        let body = response
            .bytes()
            .await
            .inspect_err(|_| metrics::record_upstream_attempt(None))
            .map_err(convert_reqwest_error)?;
        metrics::record_upstream_attempt(Some(status.as_u16()));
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
        tracing::trace!(body = %String::from_utf8_lossy(&body), "System One decision response");
        let response: WireResponse =
            serde_json::from_slice(&body).map_err(|source| LlmClientError::InvalidResponse {
                source: Box::new(source),
            })?;
        if !response.answers.keys().eq(request.questions.keys()) {
            return Err(LlmClientError::ResponseTranslation(
                "System One answer keys do not match the requested question keys".into(),
            ));
        }
        let answers = response
            .answers
            .into_iter()
            .map(|(id, answer)| {
                let value = match (request.questions.get(&id).map(|q| &q.kind), answer.value) {
                    (Some(_), WireValue::Refusal) => DecisionValue::Refusal,
                    (Some(DecisionKind::Boolean { .. }), WireValue::Noul { noul }) => {
                        DecisionValue::Boolean(BooleanEstimate::ProbabilityTrue(noul))
                    }
                    (
                        Some(DecisionKind::Choice { options }),
                        WireValue::Choice {
                            choice,
                            probabilities,
                        },
                    ) if options.iter().any(|option| option.id == choice) => {
                        DecisionValue::Choice {
                            selected: choice,
                            probabilities,
                        }
                    }
                    (
                        Some(DecisionKind::Score { levels }),
                        WireValue::Score {
                            score,
                            probabilities,
                        },
                    ) if !levels.is_empty()
                        && (0.0..=(levels.len() - 1) as f64).contains(&score.0) =>
                    {
                        let probabilities = probabilities
                            .map(|mut probabilities| {
                                let invalid_rubric = || {
                                    LlmClientError::ResponseTranslation(format!(
                                        "score probabilities for {id:?} do not match its rubric"
                                    ))
                                };
                                if probabilities.len() != levels.len() {
                                    return Err(invalid_rubric());
                                }
                                // JSON keys are strings; order probabilities by the request's rubric.
                                (0..levels.len())
                                    .map(|index| {
                                        probabilities
                                            .remove(&index.to_string())
                                            .ok_or_else(invalid_rubric)
                                    })
                                    .collect()
                            })
                            .transpose()?;
                        DecisionValue::Score {
                            value: score,
                            probabilities,
                        }
                    }
                    _ => {
                        return Err(LlmClientError::ResponseTranslation(format!(
                            "answer {id:?} has an unexpected question ID, kind, or value"
                        )));
                    }
                };
                Ok((
                    id,
                    DecisionAnswer {
                        value,
                        provider_confidence: answer.confidence,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        Ok(DecisionResponse {
            id: response.id,
            model: response.model,
            answers,
            usage: response.usage,
        })
    }
}

fn encode(request: &DecisionRequest) -> Result<Value> {
    let model = request
        .model
        .as_ref()
        .ok_or_else(|| LlmClientError::InvalidRequest {
            message: "System One requires a selected model".into(),
        })?;
    let mut questions = serde_json::Map::new();
    for (id, question) in &request.questions {
        let (kind, criteria) = match &question.kind {
            DecisionKind::Boolean {
                true_description,
                false_description,
            } => {
                let mut criteria = serde_json::Map::new();
                for (key, description) in [("true", true_description), ("false", false_description)]
                {
                    if let Some(description) = description {
                        criteria.insert(key.into(), description.clone());
                    }
                }
                ("noul", Value::Object(criteria))
            }
            DecisionKind::Choice { options } => {
                let mut criteria = serde_json::Map::new();
                for option in options {
                    let description = option.description.as_ref().unwrap_or(&Value::Null);
                    if criteria
                        .insert(option.id.clone(), description.clone())
                        .is_some()
                    {
                        return Err(LlmClientError::InvalidRequest {
                            message: format!("duplicate option {:?} in questions.{id}", option.id),
                        });
                    }
                }
                ("choice", Value::Object(criteria))
            }
            DecisionKind::Score { levels } => ("score", json!(levels)),
        };
        questions.insert(
            id.clone(),
            json!({
                "type": kind, "instructions": question.instructions, "criteria": criteria,
            }),
        );
    }
    Ok(json!({"model": model, "state": request.input, "questions": questions}))
}

#[derive(Deserialize)]
struct WireResponse {
    id: Option<String>,
    model: Option<ModelId>,
    answers: BTreeMap<String, WireAnswer>,
    #[serde(default)]
    usage: Usage,
}

#[derive(Deserialize)]
struct WireAnswer {
    #[serde(flatten)]
    value: WireValue,
    confidence: Option<ProviderConfidence>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireValue {
    Refusal,
    Noul {
        noul: Probability,
    },
    Choice {
        choice: String,
        probabilities: Option<BTreeMap<String, Probability>>,
    },
    Score {
        score: ScoreValue,
        probabilities: Option<BTreeMap<String, Probability>>,
    },
}

#[cfg(test)]
mod tests {
    use super::{
        extra_header_carries_credential, hop_secrets, redact_credential, strip_extra_header_values,
    };
    use std::collections::BTreeMap;

    #[test]
    fn hop_secrets_include_credential_extra_headers() {
        let extra_headers = BTreeMap::from([
            ("X-Api-Key".to_string(), "extra-secret".to_string()),
            ("X-Inference-Priority".to_string(), "batch".to_string()),
        ]);
        let secrets = hop_secrets(None, None, &extra_headers);
        assert_eq!(secrets, vec!["extra-secret".to_string()]);
        let redacted = redact_credential(b"saw extra-secret and batch".to_vec(), &secrets);
        assert_eq!(redacted, b"saw [REDACTED] and batch");
        let stripped = strip_extra_header_values(redacted, &extra_headers);
        assert_eq!(stripped, b"saw [REDACTED] and batch");
    }

    #[test]
    fn extra_header_strip_covers_custom_credential_names() {
        let extra_headers =
            BTreeMap::from([("x-goog-api-key".to_string(), "goog-secret".to_string())]);
        let secrets = hop_secrets(None, None, &extra_headers);
        assert_eq!(secrets, vec!["goog-secret".to_string()]);
        let stripped = strip_extra_header_values(b"echo goog-secret".to_vec(), &extra_headers);
        assert_eq!(stripped, b"echo [REDACTED]");
    }

    #[test]
    fn extra_header_strip_leaves_non_secret_success_body_bytes() {
        let extra_headers =
            BTreeMap::from([("X-Inference-Priority".to_string(), "batch".to_string())]);
        let body = br#"{"choice":"batch","model":"keep"}"#.to_vec();
        assert_eq!(
            strip_extra_header_values(body.clone(), &extra_headers),
            body
        );
    }

    #[test]
    fn extra_header_strip_skips_empty_values() {
        let extra_headers = BTreeMap::from([("X-Empty".to_string(), String::new())]);
        let body = b"unchanged".to_vec();
        assert_eq!(
            strip_extra_header_values(body.clone(), &extra_headers),
            body
        );
    }

    #[test]
    fn hop_secrets_split_a_bearer_extra_authorization() {
        let extra_headers = BTreeMap::from([(
            "Authorization".to_string(),
            "Bearer extra-token".to_string(),
        )]);
        let secrets = hop_secrets(None, None, &extra_headers);
        assert!(secrets.iter().any(|secret| secret == "Bearer extra-token"));
        assert!(secrets.iter().any(|secret| secret == "extra-token"));
    }

    #[test]
    fn credential_header_names_are_case_insensitive() {
        assert!(extra_header_carries_credential("AUTHORIZATION"));
        assert!(extra_header_carries_credential("x-api-key"));
        assert!(extra_header_carries_credential("x-goog-api-key"));
        assert!(!extra_header_carries_credential("X-Inference-Priority"));
    }

    #[test]
    fn extra_header_strip_covers_json_escaped_credentials() {
        let extra_headers =
            BTreeMap::from([("x-api-key".to_string(), r#"quote-"secret""#.to_string())]);
        let body = br#"{"detail":"quote-\"secret\""}"#.to_vec();
        let stripped = strip_extra_header_values(body, &extra_headers);
        let text = String::from_utf8(stripped).expect("utf8");
        assert!(!text.contains(r#"quote-"secret""#), "{text}");
        assert!(!text.contains(r#"quote-\"secret\""#), "{text}");
        assert!(text.contains("[REDACTED]"), "{text}");
    }
}
