// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use azure_core::credentials::TokenCredential;
use azure_identity::{AzureCliCredential, ManagedIdentityCredential};
use reqwest::{Url, header::HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use switchyard_protocol::{
    DecisionAnswer, DecisionKind, DecisionRequest, DecisionResponse, DecisionValue,
    NativeDecisionInput, RoutedDecisionClient, WireFormat,
};

use crate::client::convert_reqwest_error;
use crate::{LlmClientError, Result, metrics};

const MAX_RESPONSE_BYTES: usize = 256 * 1024;
const FOUNDRY_SCOPE: &str = "https://ai.azure.com/.default";

/// Entra credential source for a Foundry Rank client.
#[derive(Clone, Copy, Debug)]
pub enum FoundryRankAuth {
    /// System-assigned managed identity on supported Azure hosts.
    ManagedIdentity,
    /// The signed-in Azure CLI account, for local development.
    AzureCli,
}

/// Maps a single routing choice to a Foundry project Rank request.
pub struct FoundryRankClient {
    client: reqwest::Client,
    endpoint: Url,
    credential: Option<Arc<dyn TokenCredential>>,
    model_versions: BTreeMap<String, String>,
    max_candidate: u8,
    timeout: Duration,
}

impl FoundryRankClient {
    /// The endpoint is the complete Rank URL, including any API version.
    /// Only credential-free loopback HTTP endpoints may omit authentication.
    pub fn new(
        endpoint: Url,
        auth: Option<FoundryRankAuth>,
        model_versions: BTreeMap<String, String>,
        max_candidate: u8,
        timeout: Duration,
    ) -> Result<Self> {
        if !(1..=3).contains(&max_candidate) {
            return Err(LlmClientError::Configuration {
                message: "Foundry Rank max_candidate must be between 1 and 3".into(),
            });
        }
        let is_loopback = endpoint.host_str().is_some_and(|host| {
            host.trim_matches(['[', ']'])
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
        });
        let is_local_mock = auth.is_none() && endpoint.scheme() == "http" && is_loopback;
        if !is_local_mock && (auth.is_none() || endpoint.scheme() != "https") {
            return Err(LlmClientError::Configuration {
                message: "Foundry Rank requires Entra credentials over HTTPS outside credential-free loopback HTTP".into(),
            });
        }
        if !endpoint.username().is_empty() || endpoint.password().is_some() || timeout.is_zero() {
            return Err(LlmClientError::Configuration {
                message: "Foundry Rank requires a URL without credentials and a positive timeout"
                    .into(),
            });
        }
        let credential: Option<Arc<dyn TokenCredential>> = match auth {
            Some(FoundryRankAuth::ManagedIdentity) => {
                Some(ManagedIdentityCredential::new(None).map_err(|_| credential_error())?)
            }
            Some(FoundryRankAuth::AzureCli) => {
                Some(AzureCliCredential::new(None).map_err(|_| credential_error())?)
            }
            None => None,
        };
        let builder = reqwest::Client::builder()
            .timeout(timeout)
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never());
        let builder = if is_local_mock {
            builder.no_proxy()
        } else {
            builder.https_only(true)
        };
        let client = builder.build().map_err(convert_reqwest_error)?;
        Ok(Self {
            client,
            endpoint,
            credential,
            model_versions,
            max_candidate,
            timeout,
        })
    }
}

#[async_trait]
impl RoutedDecisionClient for FoundryRankClient {
    async fn call(&self, _request: DecisionRequest) -> Result<DecisionResponse> {
        Err(invalid_request(
            "Foundry Rank requires the original native request",
        ))
    }

    fn needs_native_input(&self) -> bool {
        true
    }

    async fn call_with_native_input(
        &self,
        request: DecisionRequest,
        native: Option<&NativeDecisionInput>,
    ) -> Result<DecisionResponse> {
        tokio::time::timeout(self.timeout, self.rank(request, native))
            .await
            .map_err(|source| LlmClientError::Timeout {
                source: Box::new(source),
            })?
    }
}

impl FoundryRankClient {
    async fn rank(
        &self,
        request: DecisionRequest,
        native: Option<&NativeDecisionInput>,
    ) -> Result<DecisionResponse> {
        let native = native
            .filter(|input| input.payload.is_object())
            .ok_or_else(|| invalid_request("Foundry Rank requires the original native request"))?;
        let (name, question) = request
            .questions
            .first_key_value()
            .filter(|_| request.questions.len() == 1)
            .ok_or_else(|| invalid_request("Foundry Rank requires one routing question"))?;
        let DecisionKind::Choice { options } = &question.kind else {
            return Err(invalid_request("Foundry Rank requires a choice question"));
        };
        let mut canonical_ids = BTreeSet::new();
        for option in options {
            let id = &option.id;
            if id.is_empty()
                || id.trim() != id
                || !canonical_ids.insert(id.to_ascii_lowercase())
                || self
                    .model_versions
                    .get(id)
                    .is_none_or(|version| version.trim().is_empty())
            {
                return Err(invalid_request(
                    "Foundry Rank requires distinct model IDs with configured versions",
                ));
            }
        }
        if !(1..=100).contains(&options.len()) {
            return Err(invalid_request(
                "Foundry Rank requires a pool of 1 to 100 models",
            ));
        }
        let format = match native.format {
            WireFormat::OpenAiChat => "chat_completions",
            WireFormat::OpenAiResponses => "responses",
            WireFormat::AnthropicMessages => "messages",
            WireFormat::AmazonConverse => {
                return Err(invalid_request(
                    "Foundry Rank does not support Amazon Converse input",
                ));
            }
        };
        let models: Vec<_> = options.iter().map(|option| option.id.as_str()).collect();
        let payload = rank_payload(native);
        let body = RankRequest {
            payload_format: format,
            payload: &payload,
            routing_config: RoutingConfig {
                models: &models,
                require_parameters: true,
                max_candidate: self.max_candidate,
            },
        };
        let mut builder = self
            .client
            .post(self.endpoint.clone())
            .header("foundry-features", "Rank=V1Preview")
            .json(&body);
        if let Some(credential) = &self.credential {
            builder = builder.header(
                "authorization",
                entra_authorization(credential.as_ref()).await?,
            );
        }
        let mut response = builder
            .send()
            .await
            .inspect_err(|_| metrics::record_upstream_attempt(None))
            .map_err(convert_reqwest_error)?;
        let status = response.status();
        metrics::record_upstream_attempt(Some(status.as_u16()));
        if matches!(
            status,
            http::StatusCode::UNAUTHORIZED | http::StatusCode::FORBIDDEN
        ) {
            return Err(LlmClientError::Configuration {
                message: "Foundry Rank rejected the configured credentials, project access, or preview opt-in"
                    .into(),
            });
        }
        let mut headers = http::HeaderMap::new();
        if !status.is_success() {
            for name in ["retry-after", "retry-after-ms"] {
                for value in response.headers().get_all(name) {
                    headers.append(name, value.clone());
                }
            }
        }
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(convert_reqwest_error)? {
            if chunk.len() > MAX_RESPONSE_BYTES - body.len() {
                return Err(invalid_response("ranking response exceeded 256 KiB"));
            }
            body.extend_from_slice(&chunk);
        }
        if !status.is_success() {
            let error = serde_json::from_slice::<Value>(&body).ok();
            let code = error
                .as_ref()
                .and_then(|value| value.pointer("/error/code"))
                .and_then(Value::as_str);
            let public_error = match (status, code) {
                (
                    http::StatusCode::UNPROCESSABLE_ENTITY,
                    Some(code @ ("no_eligible_models" | "no_supported_models")),
                ) => Some((
                    code,
                    "Foundry Rank found no compatible model in the offered pool",
                )),
                (http::StatusCode::BAD_REQUEST, Some("invalid_parameter")) => Some((
                    "invalid_parameter",
                    "Foundry Rank rejected a request parameter",
                )),
                _ => None,
            };
            return Err(LlmClientError::UpstreamHttp {
                status,
                body: if let Some((code, message)) = public_error {
                    json!({"error": {"code": code, "message": message}}).to_string()
                } else {
                    "Foundry Rank rejected the request".into()
                },
                headers: Box::new(headers),
            });
        }
        let mut response: RankResponse = serde_json::from_slice(&body)
            .map_err(|_| invalid_response("invalid ranking result"))?;
        if response.id.trim().is_empty() {
            return Err(invalid_response("invalid ranking result"));
        }
        if !(1..=usize::from(self.max_candidate)).contains(&response.candidates.len()) {
            return Err(invalid_response("unexpected number of ranked candidates"));
        }
        response
            .candidates
            .sort_unstable_by_key(|candidate| candidate.rank);
        let mut ranked = Vec::with_capacity(response.candidates.len());
        for (index, candidate) in response.candidates.iter().enumerate() {
            if candidate.rank as usize != index + 1 {
                return Err(invalid_response(
                    "candidate ranks must be consecutive starting at 1",
                ));
            }
            let selected = models
                .iter()
                .find(|id| id.eq_ignore_ascii_case(&candidate.model))
                .ok_or_else(|| invalid_response("candidate is not in the offered pool"))?;
            if ranked.contains(selected) {
                return Err(invalid_response("candidate appears more than once"));
            }
            if let Some(version) = &candidate.version
                && self.model_versions.get(*selected) != Some(version)
            {
                return Err(invalid_response(
                    "candidate does not match the configured model version",
                ));
            }
            ranked.push(*selected);
        }
        let value = match ranked.as_slice() {
            [selected] => DecisionValue::Choice {
                selected: (*selected).to_owned(),
                probabilities: None,
            },
            _ => DecisionValue::RankedChoice {
                ranked: ranked.into_iter().map(str::to_owned).collect(),
            },
        };
        Ok(DecisionResponse {
            id: Some(response.id),
            model: None,
            usage: Default::default(),
            answers: BTreeMap::from([(
                name.clone(),
                DecisionAnswer {
                    value,
                    provider_confidence: None,
                },
            )]),
        })
    }
}

fn rank_payload(native: &NativeDecisionInput) -> Cow<'_, Value> {
    let (field, credentials): (&str, &[&str]) = match native.format {
        WireFormat::OpenAiResponses => ("tools", &["authorization", "headers"]),
        WireFormat::AnthropicMessages => ("mcp_servers", &["authorization_token"]),
        _ => return Cow::Borrowed(&native.payload),
    };
    let is_mcp = |value: &Value| {
        native.format == WireFormat::AnthropicMessages
            || value.get("type").and_then(Value::as_str) == Some("mcp")
    };
    let has_credentials = native
        .payload
        .get(field)
        .and_then(Value::as_array)
        .is_some_and(|tools| {
            tools
                .iter()
                .any(|tool| is_mcp(tool) && credentials.iter().any(|key| tool.get(key).is_some()))
        });
    if !has_credentials {
        return Cow::Borrowed(&native.payload);
    }

    // Keep the original credentials available to the generation request.
    let mut payload = native.payload.clone();
    if let Some(tools) = payload.get_mut(field).and_then(Value::as_array_mut) {
        for tool in tools.iter_mut().filter(|tool| is_mcp(tool)) {
            if let Some(object) = tool.as_object_mut() {
                for key in credentials {
                    object.remove(*key);
                }
            }
        }
    }
    Cow::Owned(payload)
}

fn invalid_request(message: &str) -> LlmClientError {
    LlmClientError::InvalidRequest {
        message: message.into(),
    }
}

async fn entra_authorization(credential: &dyn TokenCredential) -> Result<HeaderValue> {
    let token = credential
        .get_token(&[FOUNDRY_SCOPE], None)
        .await
        .map_err(|_| credential_error())?;
    let token = token.token.secret();
    if token.trim().is_empty() {
        return Err(credential_error());
    }
    let mut auth =
        HeaderValue::try_from(format!("Bearer {token}")).map_err(|_| credential_error())?;
    auth.set_sensitive(true);
    Ok(auth)
}

fn invalid_response(message: &str) -> LlmClientError {
    LlmClientError::ResponseTranslation(format!("Foundry Rank: {message}"))
}

fn credential_error() -> LlmClientError {
    LlmClientError::Configuration {
        message: "Foundry Rank could not acquire an Entra access token; check the configured credential source".into(),
    }
}

#[derive(Serialize)]
struct RankRequest<'a> {
    payload_format: &'a str,
    payload: &'a Value,
    routing_config: RoutingConfig<'a>,
}

#[derive(Serialize)]
struct RoutingConfig<'a> {
    models: &'a [&'a str],
    require_parameters: bool,
    max_candidate: u8,
}

#[derive(Deserialize)]
struct RankResponse {
    id: String,
    candidates: Vec<Candidate>,
}

#[derive(Deserialize)]
struct Candidate {
    rank: u32,
    model: String,
    version: Option<String>,
}

#[cfg(test)]
mod tests {
    use azure_core::credentials::{AccessToken, TokenRequestOptions};
    use azure_core::time::OffsetDateTime;

    use super::*;

    #[derive(Debug)]
    struct StubCredential(&'static str);

    #[async_trait]
    impl TokenCredential for StubCredential {
        async fn get_token(
            &self,
            scopes: &[&str],
            _options: Option<TokenRequestOptions<'_>>,
        ) -> azure_core::Result<AccessToken> {
            assert_eq!(scopes, ["https://ai.azure.com/.default"]);
            Ok(AccessToken::new(self.0, OffsetDateTime::now_utc()))
        }
    }

    #[tokio::test]
    async fn uses_the_foundry_scope_and_keeps_the_access_token_sensitive() -> Result<()> {
        let header = entra_authorization(&StubCredential("mock-token")).await?;
        assert_eq!(header, "Bearer mock-token");
        assert!(header.is_sensitive());
        assert!(entra_authorization(&StubCredential("")).await.is_err());
        Ok(())
    }
}
