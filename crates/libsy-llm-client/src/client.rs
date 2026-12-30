// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`TranslatingLlmClient`]: encode a neutral
//! request, call the configured backend over HTTP, decode the neutral response.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::ready;
#[cfg(feature = "media")]
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use futures_util::{StreamExt, stream};
use http::StatusCode;
use reqwest::RequestBuilder;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, RETRY_AFTER};
use serde_json::{Map, Value, json};
use switchyard_protocol::{
    LlmRequest, LlmResponse, LlmResponseChunk, LlmResponseStream, LlmResponseStreamEvent, Metadata,
    ModelId, Request, Response, RoutedLlmClient,
};
use switchyard_translation::{TranslationError, WireFormat, decode_stream, remap_reasoning_effort};
#[cfg(feature = "media")]
use tokio::sync::Semaphore;
use tokio::time::Instant;
use tracing::Instrument;

use crate::MediaConfig;
use crate::backend::{Backend, openai_url};
use crate::error::{LlmClientError, Result};
#[cfg(feature = "media")]
use crate::media::{MediaError, MediaProcessor};
use crate::metrics;
use crate::observed_translation;

// Caller headers safe to send when caller auth forwarding is disabled.
const ALLOWED_METADATA_HEADERS: &[&str] = &["x-request-id", "x-session-id"];

// Headers tied to the inbound connection, destination, or body. The HTTP client
// must rebuild these for the upstream request, even when forwarding auth.
const NON_FORWARDABLE_HEADERS: &[&str] = &[
    "host",
    "content-length",
    "connection",
    "proxy-connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "content-type",
    "content-encoding",
    "accept-encoding",
    "expect",
];

const INITIAL_RETRY_DELAY: Duration = Duration::from_millis(250);
const MAX_RETRY_BACKOFF: Duration = Duration::from_secs(2);
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

/// A named target's provider model and backends.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    target_name: ModelId,
    provider_model: Option<ModelId>,
    default_backend: Backend,
    other_backends: Option<Vec<Backend>>,
    responses_reasoning: crate::ResponsesReasoningPolicy,
    reasoning_effort_map: BTreeMap<String, String>,
    media: Option<MediaConfig>,
}

impl ModelConfig {
    /// Configures a target. Its name is also the provider model ID unless overridden.
    pub fn new(
        target_name: impl Into<ModelId>,
        default_backend: Backend,
        other_backends: Option<Vec<Backend>>,
    ) -> Self {
        Self {
            target_name: target_name.into(),
            provider_model: None,
            default_backend,
            other_backends,
            responses_reasoning: crate::ResponsesReasoningPolicy::default(),
            reasoning_effort_map: BTreeMap::new(),
            media: None,
        }
    }

    /// Prepare outgoing media using settings specific to this model endpoint.
    /// Client construction fails unless the `media` Cargo feature is enabled.
    pub fn with_media(mut self, media: MediaConfig) -> Self {
        self.media = Some(media);
        self
    }

    /// Sets how Responses reasoning items are replayed to this target.
    #[must_use]
    pub fn with_responses_reasoning(mut self, policy: crate::ResponsesReasoningPolicy) -> Self {
        self.responses_reasoning = policy;
        self
    }

    /// Remaps matching caller efforts for this target. A backend's fixed effort takes precedence.
    #[must_use]
    pub fn with_reasoning_effort_map(mut self, effort_map: BTreeMap<String, String>) -> Self {
        self.reasoning_effort_map = effort_map;
        self
    }

    /// Sends `provider_model` upstream in place of `target_name`. The client is still
    /// called with `target_name`, so several entries can serve one provider model with
    /// different backend settings.
    pub fn with_provider_model(mut self, provider_model: impl Into<ModelId>) -> Self {
        self.provider_model = Some(provider_model.into());
        self
    }
}

/// A model-bearing provider operation outside the normal completion endpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AuxiliaryOperation {
    /// Anthropic Messages input-token counting.
    AnthropicCountTokens,
    /// OpenAI Responses input-token counting.
    ResponsesInputTokens,
    /// OpenAI Responses compaction.
    ResponsesCompact,
}

impl AuxiliaryOperation {
    const fn wire_format(self) -> WireFormat {
        match self {
            Self::AnthropicCountTokens => WireFormat::AnthropicMessages,
            Self::ResponsesInputTokens | Self::ResponsesCompact => WireFormat::OpenAiResponses,
        }
    }

    fn url(self, backend: &Backend) -> String {
        let suffix = match self {
            Self::AnthropicCountTokens => return backend.count_tokens_url(),
            Self::ResponsesInputTokens => "/responses/input_tokens",
            Self::ResponsesCompact => "/responses/compact",
        };
        let base_url = backend.url();
        openai_url(&base_url, suffix)
            .map(Into::into)
            .unwrap_or_else(|error| {
                tracing::error!(%error, "Unable to build OpenAI auxiliary endpoint URL");
                base_url
            })
    }
}

/// A client that dispatches neutral-IR requests to named targets.
///
/// Each [`ModelConfig`] defines a target's provider model and backends.
/// Each call resolves the target and wire format, encodes the request,
/// applies auth and forwarded headers, sends the HTTP request with a shared
/// [`reqwest::Client`], and decodes the response back to the neutral IR (buffered
/// or streamed).
pub struct TranslatingLlmClient {
    configs_by_target: HashMap<ModelId, ModelConfig>,
    client: reqwest::Client,
    forward_auth_client: reqwest::Client,
    is_rate_limit_cooldown_enabled: bool,
    #[cfg(feature = "media")]
    media_processors: HashMap<ModelId, MediaProcessor>,
    cooldown_epoch: Instant,
    // Milliseconds since cooldown_epoch. Each atomic is independent, so relaxed ordering suffices.
    unavailable_until: HashMap<ModelId, AtomicU64>,
}

impl TranslatingLlmClient {
    /// Builds a client over the given [`ModelConfig`]s, with a fresh shared HTTP
    /// client and the built-in translation codecs.
    pub fn new(model_configs: &[ModelConfig]) -> Result<Self> {
        let configs_by_target: HashMap<_, _> = model_configs
            .iter()
            .map(|config| (config.target_name.clone(), config.clone()))
            .collect();
        #[cfg(feature = "media")]
        let slots = Arc::new(Semaphore::new(2));
        #[cfg(feature = "media")]
        let mut media_processors = HashMap::new();
        // Pre-populate so concurrent calls update only atomics and keep map access lock-free.
        let mut unavailable_until = HashMap::new();
        for config in configs_by_target.values() {
            #[cfg(feature = "media")]
            let media_error = |error: MediaError| LlmClientError::Configuration {
                message: format!("target {}: {error}", config.target_name),
            };
            #[cfg(not(feature = "media"))]
            if config.media.is_some() {
                return Err(LlmClientError::Configuration {
                    message: format!(
                        "target {} media settings require the `media` Cargo feature",
                        config.target_name
                    ),
                });
            }
            for backend in std::iter::once(&config.default_backend)
                .chain(config.other_backends.iter().flatten())
            {
                backend.validate_configured_headers(&config.target_name)?;
                #[cfg(feature = "media")]
                if let Some(media) = &config.media {
                    crate::media::validate(media, backend.wire_format()).map_err(media_error)?;
                }
            }
            #[cfg(feature = "media")]
            if let Some(media) = &config.media {
                let processor =
                    MediaProcessor::new(media.clone(), slots.clone()).map_err(media_error)?;
                media_processors.insert(config.target_name.clone(), processor);
            }
            unavailable_until.insert(config.target_name.clone(), AtomicU64::new(0));
        }
        let build_client = |builder: reqwest::ClientBuilder| {
            builder.build().map_err(|error| LlmClientError::Transport {
                source: Box::new(error),
            })
        };
        let client = build_client(reqwest::Client::builder())?;
        // A redirect could move provider-specific headers to another origin.
        // Forwarded credentials are sent only to the configured URL.
        let forward_auth_client =
            build_client(reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()))?;

        Ok(Self {
            #[cfg(feature = "media")]
            media_processors,
            configs_by_target,
            client,
            forward_auth_client,
            is_rate_limit_cooldown_enabled: true,
            cooldown_epoch: Instant::now(),
            unavailable_until,
        })
    }

    /// Disable HTTP 429 cooldown so subsequent calls can receive the upstream error.
    pub fn without_rate_limit_cooldown(mut self) -> Self {
        self.is_rate_limit_cooldown_enabled = false;
        self
    }

    /// The target's backend for `format`, or `None` if no matching backend exists.
    pub fn backend_for(&self, target_name: &ModelId, format: WireFormat) -> Option<&Backend> {
        self.configs_by_target.get(target_name).and_then(|config| {
            if config.default_backend.wire_format() == format {
                Some(&config.default_backend)
            } else {
                config
                    .other_backends
                    .as_ref()
                    .and_then(|backends| backends.iter().find(|b| b.wire_format() == format))
            }
        })
    }

    /// The target's provider model ID, falling back to its name when none is configured.
    pub fn provider_model<'a>(&'a self, target_name: &'a ModelId) -> &'a ModelId {
        self.configs_by_target
            .get(target_name)
            .and_then(|config| config.provider_model.as_ref())
            .unwrap_or(target_name)
    }

    /// Whether the target has a backend for `operation`.
    pub fn supports_auxiliary(&self, target_name: &ModelId, operation: AuxiliaryOperation) -> bool {
        self.backend_for(target_name, operation.wire_format())
            .is_some()
    }

    /// Reads llama.cpp model properties through the backend's configured auth and headers.
    ///
    /// Redirects are disabled so credentials cannot move to another origin.
    pub async fn get_model_properties(
        &self,
        target_name: &ModelId,
        format: WireFormat,
        timeout: Duration,
    ) -> Result<Value> {
        let backend =
            self.backend_for(target_name, format)
                .ok_or_else(|| LlmClientError::Configuration {
                    message: format!("model {target_name} has no backend for {format:?}"),
                })?;
        let mut url = reqwest::Url::parse(backend.base_url()).map_err(|error| {
            LlmClientError::Configuration {
                message: format!("model {target_name} has an invalid backend URL: {error}"),
            }
        })?;
        let root = url.path().trim_end_matches('/');
        let root = root
            .strip_suffix("/chat/completions")
            .or_else(|| root.strip_suffix("/responses"))
            .unwrap_or(root);
        let path = format!(
            "{}/props",
            root.strip_suffix("/v1")
                .unwrap_or(root)
                .trim_end_matches('/')
        );
        url.set_path(&path);
        url.set_query(None);

        let builder = self.forward_auth_client.get(url).timeout(timeout);
        let builder = apply_extra_headers(builder, backend);
        let response = backend
            .apply_auth(builder)
            .send()
            .await
            .map_err(convert_reqwest_error)?
            .error_for_status()
            .map_err(convert_reqwest_error)?;
        response
            .json()
            .await
            .map_err(|source| LlmClientError::InvalidResponse {
                source: Box::new(source),
            })
    }

    /// Calls a model-bearing auxiliary provider operation.
    ///
    /// Returns an error when the model has no compatible backend or the upstream
    /// request fails or returns invalid JSON.
    pub async fn call_auxiliary(
        &self,
        target_name: &ModelId,
        request: Request,
        operation: AuxiliaryOperation,
    ) -> Result<Value> {
        let wire_format = operation.wire_format();
        let backend = self.backend_for(target_name, wire_format).ok_or_else(|| {
            LlmClientError::Configuration {
                message: format!("model {target_name} has no backend for {operation:?}"),
            }
        })?;
        let Request {
            mut llm_request,
            metadata,
            ..
        } = request;
        llm_request.model = Some(self.provider_model(target_name).to_string());
        let http_response = self
            .send_encoded(
                backend,
                wire_format,
                llm_request,
                metadata.as_ref(),
                target_name,
                UpstreamEndpoint::Auxiliary(operation),
            )
            .await?;
        let EncodedResponse::Buffered { body, .. } = http_response else {
            return Err(LlmClientError::InvalidRequest {
                message: "auxiliary endpoints do not support streaming".to_string(),
            });
        };
        serde_json::from_slice(&body).map_err(|error| LlmClientError::InvalidResponse {
            source: Box::new(error),
        })
    }

    /// Encode `llm_request` for `wire_format`, POST it to `url` with the request's
    /// forwarded headers plus the backend's static headers and auth, and return the
    /// successful upstream response. A
    /// buffered response is fully collected within the retry boundary; a streamed
    /// response has its first decoded event checked within that boundary. The backend's
    /// deadline, when set, spans every attempt, retry delay, and subsequent stream read. A
    /// non-success status maps to a typed error — a 400 is classified as a context-window
    /// overflow via the backend's provider rules. Shared by
    /// [`call_rewrite_model`](Self::call_rewrite_model) (which POSTs to the
    /// backend's completion URL and decodes a response) and
    /// the model-bearing auxiliary operations, which return raw JSON.
    async fn send_encoded(
        &self,
        backend: &Backend,
        wire_format: WireFormat,
        llm_request: LlmRequest,
        metadata: Option<&Metadata>,
        target_name: &ModelId,
        endpoint: UpstreamEndpoint,
    ) -> Result<EncodedResponse> {
        let cooldown = backend.failure_cooldown();
        let unavailable_until =
            if matches!(endpoint, UpstreamEndpoint::Completion) && !cooldown.is_zero() {
                self.unavailable_until.get(target_name)
            } else {
                None
            };
        if let Some(until) = unavailable_until
            && until.load(Ordering::Relaxed) > duration_millis(self.cooldown_epoch.elapsed())
        {
            tracing::debug!(model = %target_name, wire_format = %wire_format, "skipping backend during failure cooldown");
            return Err(LlmClientError::TemporarilyUnavailable);
        }

        let mut body = observed_translation::encode_request(&llm_request, wire_format)
            .map_err(|error| LlmClientError::RequestEncoding(error.to_string()))?;
        // `encode_request` round-trips a preserved same-format body verbatim,
        // which keeps the caller's original `model`. Set the provider model explicitly.
        let provider_model_id = self.provider_model(target_name);
        let is_converse = wire_format == WireFormat::AmazonConverse;
        if !is_converse {
            set_json_model(&mut body, provider_model_id);
        }
        if matches!(backend, Backend::OpenAiResponses(_)) {
            switchyard_translation::flatten_codex_namespaces_for_provider(&mut body);
        }
        // Strip before `merge_extra_body` so a target can reinstate either field
        // deliberately via `extra_body`.
        if matches!(backend, Backend::Anthropic(_)) {
            strip_anthropic_incompatible_fields(&mut body);
            strip_unsigned_thinking_blocks(&mut body);
        }
        omit_configured_body_fields(&mut body, backend.omit_body_fields());
        let target_config = self.configs_by_target.get(target_name);
        if matches!(endpoint, UpstreamEndpoint::Completion)
            && backend.reasoning_effort().is_none()
            && let Some(config) = target_config
        {
            remap_reasoning_effort(
                &mut body,
                wire_format.as_str(),
                &config.reasoning_effort_map,
            );
        }
        merge_extra_body(&mut body, backend.extra_body());
        if matches!(backend, Backend::OpenAiResponses(_)) {
            let outbound_model_id = body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(provider_model_id)
                .to_owned();
            let policy = target_config
                .map(|config| config.responses_reasoning)
                .unwrap_or_default();
            crate::responses_reasoning::normalize(
                policy,
                &mut body,
                backend.base_url(),
                &outbound_model_id,
            );
        }
        // After the merge on purpose: the effort override must win over both the caller's
        // value and any `reasoning` default a target set through `extra_body`. Token counting
        // does not depend on effort, and Anthropic's count endpoint may reject the field.
        if matches!(endpoint, UpstreamEndpoint::Completion) {
            apply_reasoning_effort(&mut body, backend);
        }
        if matches!(backend, Backend::OpenAiResponses(_)) {
            normalize_codex_string_input(&backend.url(), &mut body);
        }
        if matches!(backend, Backend::Anthropic(_)) {
            if nvidia_inference_api_backend(backend) {
                strip_anthropic_tool_strict(&mut body);
            }
            if !switchyard_translation::is_prompt_caching_explicit(&llm_request) {
                enable_anthropic_guidance_caching(&mut body, llm_request.temporary_note_count);
            }
        }
        if matches!(
            backend,
            Backend::OpenAiChat(_) | Backend::OpenAiResponses(_)
        ) {
            enable_openai_guidance_caching(
                &mut body,
                wire_format,
                provider_model_id,
                llm_request.temporary_note_count,
            );
        }
        if matches!(backend, Backend::OpenAiChat(_)) {
            ensure_openai_stream_usage(&mut body);
        }
        // Work on the final owned wire body: preserve native controls and prepare once
        // for all HTTP retries. The routing request remains available for other targets.
        #[cfg(feature = "media")]
        if let Some(processor) = self.media_processors.get(target_name) {
            processor
                .prepare(&mut body, wire_format)
                .await
                .map_err(|error| match error {
                    MediaError::Timeout => LlmClientError::Timeout {
                        source: Box::new(error),
                    },
                    MediaError::Fetch => LlmClientError::Transport {
                        source: Box::new(error),
                    },
                    _ => LlmClientError::InvalidRequest {
                        message: format!("media preparation: {error}"),
                    },
                })?;
        }
        let streaming = if is_converse {
            // Preserved bodies and configured defaults can contain stale transport fields.
            if let Some(body) = body.as_object_mut() {
                body.remove("model");
                body.remove("stream");
            }
            llm_request.stream
        } else {
            endpoint.allows_streaming()
                && body.get("stream").and_then(Value::as_bool).unwrap_or(false)
        };
        let url = endpoint.url(backend, provider_model_id, streaming)?;
        record_gen_ai_request(&url, provider_model_id, streaming);

        let result = self
            .send_with_retries(&url, backend, &body, metadata, target_name, streaming)
            .await;
        if let Some(until) = unavailable_until
            && let Err(error) = &result
            && is_transient_failure(error, metadata, backend.is_forwarding_auth())
            && !((backend.is_forwarding_auth() || !self.is_rate_limit_cooldown_enabled)
                && matches!(error, LlmClientError::UpstreamHttp { status, .. } if *status == StatusCode::TOO_MANY_REQUESTS))
        {
            let deadline = duration_millis(self.cooldown_epoch.elapsed().saturating_add(cooldown));
            until.fetch_max(deadline, Ordering::Relaxed);
        }
        result.map_err(|mut error| {
            scrub_client_error(&mut error, metadata, backend.is_forwarding_auth());
            error
        })
    }

    // Sends the encoded body, retrying retryable failures within the backend's retry budget.
    async fn send_with_retries(
        &self,
        url: &str,
        backend: &Backend,
        body: &Value,
        metadata: Option<&Metadata>,
        target_name: &ModelId,
        streaming: bool,
    ) -> Result<EncodedResponse> {
        let max_retries = u64::from(backend.max_retries());
        let max_attempts = max_retries
            + 1
            + u64::from(
                matches!(backend, Backend::OpenAiChat(_))
                    && body.get("chat_template_kwargs").is_some(),
            );
        let mut body = Cow::Borrowed(body);
        let mut template_retry = false;
        let expires_at = backend
            .timeout()
            .map(|timeout| (tokio::time::sleep(timeout).deadline(), timeout));
        let deadline = async {
            match expires_at {
                Some((at, timeout)) => {
                    tokio::time::sleep_until(at).await;
                    timeout
                }
                None => std::future::pending().await,
            }
        };
        tokio::pin!(deadline);
        let mut attempt = 0_u64;
        loop {
            if let Some((at, timeout)) = expires_at
                && tokio::time::Instant::now() >= at
            {
                return Err(deadline_error(timeout));
            }
            let span = tracing::debug_span!(
                target: "libsy",
                "libsy.upstream_attempt",
                model = %target_name,
                wire_format = %backend.wire_format(),
                attempt = attempt + 1 + u64::from(template_retry),
                max_attempts,
                retry = attempt > 0 || template_retry,
                openinference.span.kind = "CHAIN",
                outcome = tracing::field::Empty,
                status_code = tracing::field::Empty,
                will_retry = tracing::field::Empty,
                retry_delay_ms = tracing::field::Empty,
            );
            let mut attempt_started = false;
            let result = tokio::select! {
                biased;
                timeout = &mut deadline => {
                    if attempt_started {
                        metrics::record_upstream_attempt(None);
                    }
                    span.record("outcome", "error");
                    span.record("will_retry", false);
                    return Err(deadline_error(timeout));
                }
                result = async {
                    attempt_started = true;
                    self.send_once(url, backend, body.as_ref(), metadata, target_name, streaming).await
                }.instrument(span.clone()) => result,
            };
            // The retained handle updates this same attempt span with its outcome.
            match result {
                Ok(response) => {
                    span.record("outcome", "ok");
                    span.record("status_code", response.status());
                    span.record("will_retry", false);
                    if attempt > 0 || template_retry {
                        metrics::record_retry_recovered();
                    }
                    return Ok(match response {
                        EncodedResponse::Streaming {
                            status,
                            chunks,
                            upstream_headers,
                        } => EncodedResponse::Streaming {
                            status,
                            chunks: stream_with_deadline(chunks, expires_at),
                            upstream_headers,
                        },
                        buffered => buffered,
                    });
                }
                Err(failure) => {
                    let retry_without_template = matches!(backend, Backend::OpenAiChat(_))
                        && body.get("chat_template_kwargs")
                            == Some(&json!({"enable_thinking": false}))
                        && rejects_template_options(&failure.error);
                    let will_retry = retry_without_template
                        || (attempt < max_retries
                            && failure.is_retryable_with(metadata, backend.is_forwarding_auth()));
                    span.record("outcome", "error");
                    if let Some(status) = failure.status {
                        span.record("status_code", status.as_u16());
                    }
                    span.record("will_retry", will_retry);
                    if !will_retry {
                        return Err(failure.error);
                    }

                    if retry_without_template {
                        if let Some(object) = body.to_mut().as_object_mut() {
                            object.remove("chat_template_kwargs");
                        }
                        template_retry = true;
                        span.record("retry_delay_ms", 0_u64);
                        continue;
                    }
                    let delay = retry_delay(attempt, failure.retry_after);
                    span.record("retry_delay_ms", duration_millis(delay));
                    // Close the attempt span before sleeping so backoff is not attempt latency.
                    drop(span);
                    tokio::select! {
                        biased;
                        timeout = &mut deadline => return Err(deadline_error(timeout)),
                        _ = tokio::time::sleep(delay) => {}
                    }
                    attempt += 1;
                }
            }
        }
    }

    // Performs one HTTP attempt and retains the retry metadata alongside any error.
    async fn send_once(
        &self,
        url: &str,
        backend: &Backend,
        body: &Value,
        metadata: Option<&Metadata>,
        target_name: &ModelId,
        streaming: bool,
    ) -> std::result::Result<EncodedResponse, AttemptFailure> {
        let client = if backend.is_forwarding_auth() {
            &self.forward_auth_client
        } else {
            &self.client
        };
        let builder = client.post(url).json(body);
        let builder = forward_metadata_headers(builder, metadata, backend);
        let builder = backend.apply_forwarded_auth(builder, metadata);
        let builder = apply_extra_headers(builder, backend);
        let builder = backend.apply_auth(builder);

        let response = match async {
            let request = builder.build()?;
            if let Some(body) = request.body().and_then(reqwest::Body::as_bytes) {
                crate::payload_capture::record("request", || String::from_utf8_lossy(body));
            }
            client.execute(request).await
        }
        .await
        {
            Ok(response) => response,
            Err(error) => {
                metrics::record_upstream_attempt(None);
                return Err(AttemptFailure {
                    error: convert_reqwest_error(error),
                    status: None,
                    retry_after: None,
                });
            }
        };
        let status = response.status();
        if status.is_success() {
            if streaming {
                let upstream_headers = response.headers().clone();
                let chunks =
                    match prepare_response_stream(response, backend, target_name, metadata).await {
                        Ok(chunks) => chunks,
                        Err(error) => {
                            metrics::record_upstream_attempt(None);
                            return Err(AttemptFailure {
                                error,
                                status: Some(status),
                                retry_after: None,
                            });
                        }
                    };
                metrics::record_upstream_attempt(Some(status.as_u16()));
                return Ok(EncodedResponse::Streaming {
                    status: status.as_u16(),
                    chunks,
                    upstream_headers,
                });
            }
            let upstream_headers = response.headers().clone();
            let body = match response.bytes().await {
                Ok(body) => body,
                Err(error) => {
                    metrics::record_upstream_attempt(None);
                    return Err(AttemptFailure {
                        error: convert_reqwest_error(error),
                        status: Some(status),
                        retry_after: None,
                    });
                }
            };
            metrics::record_upstream_attempt(Some(status.as_u16()));
            crate::payload_capture::record("response", || String::from_utf8_lossy(&body));
            return Ok(EncodedResponse::Buffered {
                status: status.as_u16(),
                body: body.to_vec(),
                upstream_headers,
            });
        }

        let retry_after = retry_after_delay(response.headers());
        let headers = Box::new(response.headers().clone());
        let body = match response.text().await {
            Ok(body) => body,
            Err(error) => {
                metrics::record_upstream_attempt(None);
                return Err(AttemptFailure {
                    error: convert_reqwest_error(error),
                    status: Some(status),
                    retry_after,
                });
            }
        };
        metrics::record_upstream_attempt(Some(status.as_u16()));
        let is_overflow = status == reqwest::StatusCode::BAD_REQUEST
            && (backend.is_structured_overflow(&body)
                || backend.is_context_overflow(&redact_classification_headers(
                    body.clone(),
                    metadata,
                    backend.is_forwarding_auth(),
                )));
        let error = if is_overflow {
            LlmClientError::ContextWindowExceeded {
                model: target_name.clone(),
                message: body,
            }
        } else {
            LlmClientError::UpstreamHttp {
                status,
                body,
                headers,
            }
        };
        Err(AttemptFailure {
            error,
            status: Some(status),
            retry_after,
        })
    }

    /// Calls the selected target using its configured provider model and backend.
    /// `target_name` takes precedence over the request's model field.
    /// Request metadata selects the wire format, falling back to the target's default.
    pub async fn call_rewrite_model(
        &self,
        request: Request,
        target_name: Option<&ModelId>,
    ) -> Result<Response> {
        let Request {
            mut llm_request,
            metadata,
            ..
        } = request;

        let selected_target = target_name
            .cloned()
            .or_else(|| llm_request.model.map(ModelId::from))
            .ok_or_else(|| LlmClientError::InvalidRequest {
                message: "no model given".to_string(),
            })?;
        llm_request.model = Some(self.provider_model(&selected_target).to_string());

        let orig_format = metadata.as_ref().and_then(|m| m.wire_format);
        let wire_format = orig_format.unwrap_or(
            self.configs_by_target
                .get(&selected_target)
                .map(|config| config.default_backend.wire_format())
                .ok_or_else(|| LlmClientError::Configuration {
                    message: format!("no backend configured for model {selected_target:?}"),
                })?,
        );
        let backend = self
            .backend_for(&selected_target, wire_format)
            .ok_or_else(|| LlmClientError::Configuration {
                message: format!(
                    "model {selected_target:?} has no backend for format {wire_format}"
                ),
            })?;

        let http_response = self
            .send_encoded(
                backend,
                wire_format,
                llm_request,
                metadata.as_ref(),
                &selected_target,
                UpstreamEndpoint::Completion,
            )
            .await?;

        let is_forwarding_auth = backend.is_forwarding_auth();
        let stream_meta = metadata.clone();
        let (llm_response, upstream_headers) = match http_response {
            EncodedResponse::Streaming {
                chunks,
                upstream_headers,
                ..
            } => {
                let chunks = if is_forwarding_auth && stream_meta.is_some() {
                    Box::pin(chunks.map(move |item| match item {
                        Ok(event) => Ok(scrub_stream_error_event(event, stream_meta.as_ref())),
                        Err(mut error) => {
                            scrub_client_error(&mut error, stream_meta.as_ref(), true);
                            Err(error)
                        }
                    }))
                } else {
                    chunks
                };
                (LlmResponse::Stream(chunks), upstream_headers)
            }
            EncodedResponse::Buffered {
                body,
                upstream_headers,
                ..
            } => {
                let body = serde_json::from_slice::<Value>(&body).map_err(|error| {
                    LlmClientError::ResponseTranslation(format!("invalid upstream JSON: {error}"))
                })?;
                // Map a provider's failed generation to 502, even under HTTP 200.
                // Redact forwarded credentials before returning the provider error.
                let mut agg =
                    observed_translation::decode_response(&body, wire_format).map_err(|error| {
                        match error {
                            TranslationError::UpstreamFailure { error } => {
                                LlmClientError::UpstreamHttp {
                                    status: StatusCode::BAD_GATEWAY,
                                    body: redact_forwarded_headers(
                                        json!({ "error": error }).to_string(),
                                        metadata.as_ref(),
                                        backend.is_forwarding_auth(),
                                    ),
                                    headers: Box::new(upstream_headers.clone()),
                                }
                            }
                            error => LlmClientError::ResponseTranslation(error.to_string()),
                        }
                    })?;
                // The gateway may report a buffered charge only in its response header.
                if agg.usage.provider_cost.is_none() {
                    agg.usage.provider_cost = upstream_headers
                        .get("x-litellm-response-cost")
                        .and_then(|value| value.to_str().ok())
                        .and_then(|value| value.trim().parse::<f64>().ok())
                        .filter(|usd| usd.is_finite() && *usd >= 0.0);
                }
                (LlmResponse::Agg(agg), upstream_headers)
            }
        };

        Ok(Response {
            llm_response,
            metadata,
            upstream_headers,
        })
    }
}

#[async_trait]
impl RoutedLlmClient for TranslatingLlmClient {
    fn provider_model<'a>(&'a self, target: &'a ModelId) -> &'a ModelId {
        TranslatingLlmClient::provider_model(self, target)
    }

    async fn call(&self, request: Request) -> Result<Response> {
        self.call_rewrite_model(request, None).await
    }
}

#[derive(Clone, Copy)]
enum UpstreamEndpoint {
    Completion,
    Auxiliary(AuxiliaryOperation),
}

impl UpstreamEndpoint {
    fn url(self, backend: &Backend, model: &str, streaming: bool) -> Result<String> {
        match self {
            Self::Completion => backend.completion_url(model, streaming),
            Self::Auxiliary(operation) => Ok(operation.url(backend)),
        }
    }

    fn allows_streaming(self) -> bool {
        matches!(self, UpstreamEndpoint::Completion)
    }
}

enum EncodedResponse {
    Buffered {
        status: u16,
        body: Vec<u8>,
        upstream_headers: HeaderMap,
    },
    Streaming {
        status: u16,
        chunks: LlmResponseStream,
        upstream_headers: HeaderMap,
    },
}

impl EncodedResponse {
    fn status(&self) -> u16 {
        match self {
            EncodedResponse::Buffered { status, .. }
            | EncodedResponse::Streaming { status, .. } => *status,
        }
    }
}

// The typed error decides retry eligibility; status and Retry-After feed
// attempt telemetry and delay selection.
struct AttemptFailure {
    error: LlmClientError,
    status: Option<StatusCode>,
    retry_after: Option<Duration>,
}

fn deadline_error(timeout: Duration) -> LlmClientError {
    LlmClientError::Timeout {
        source: Box::new(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            format!(
                "response did not finish within {} ms, retries included",
                duration_millis(timeout)
            ),
        )),
    }
}

impl AttemptFailure {
    #[cfg(test)]
    fn is_retryable(&self) -> bool {
        is_transient_failure(&self.error, None, false)
    }

    fn is_retryable_with(&self, metadata: Option<&Metadata>, is_forwarding_auth: bool) -> bool {
        is_transient_failure(&self.error, metadata, is_forwarding_auth)
    }
}

fn is_transient_failure(
    error: &LlmClientError,
    metadata: Option<&Metadata>,
    is_forwarding_auth: bool,
) -> bool {
    if error.is_content_policy_violation() {
        return false;
    }
    if let LlmClientError::UpstreamHttp { status, body, .. } = error {
        let scrubbed = LlmClientError::UpstreamHttp {
            status: *status,
            body: redact_classification_headers(body.clone(), metadata, is_forwarding_auth),
            headers: Box::default(),
        };
        if scrubbed.is_attachment_rejection() {
            return false;
        }
    }
    match error {
        LlmClientError::Transport { .. } | LlmClientError::Timeout { .. } => true,
        LlmClientError::UpstreamHttp { status, .. } => {
            metrics::is_retryable_http_status(status.as_u16())
        }
        _ => false,
    }
}

fn stream_with_deadline(
    chunks: LlmResponseStream,
    deadline: Option<(tokio::time::Instant, Duration)>,
) -> LlmResponseStream {
    let Some((at, timeout)) = deadline else {
        return chunks;
    };
    stream::unfold(Some(chunks), move |chunks| async move {
        let mut chunks = chunks?;
        let chunk = tokio::select! {
            biased;
            _ = tokio::time::sleep_until(at) => return Some((Err(deadline_error(timeout)), None)),
            chunk = chunks.next() => chunk?,
        };
        let next = chunk.is_ok().then_some(chunks);
        Some((chunk, next))
    })
    .boxed()
}

async fn prepare_response_stream(
    response: reqwest::Response,
    backend: &Backend,
    target_name: &ModelId,
    metadata: Option<&Metadata>,
) -> Result<LlmResponseStream> {
    let bytes = response.bytes_stream().map(|chunk| {
        chunk
            .map(|bytes| bytes.to_vec())
            .map_err(convert_reqwest_error)
    });
    let mut chunks = decode_stream(bytes, backend.wire_format())?;
    match chunks.next().await {
        None => Ok(stream::empty().boxed()),
        // Nothing has reached the caller, so transport failures can still be retried.
        Some(Err(error @ (LlmClientError::Transport { .. } | LlmClientError::Timeout { .. }))) => {
            Err(error)
        }
        Some(first) => {
            if let Some(error) = first_event_rejection(&first, backend, target_name, metadata) {
                return Err(error);
            }
            Ok(stream::once(ready(first)).chain(chunks).boxed())
        }
    }
}

fn first_event_rejection(
    first: &Result<LlmResponseStreamEvent>,
    backend: &Backend,
    target_name: &ModelId,
    metadata: Option<&Metadata>,
) -> Option<LlmClientError> {
    let event = first.as_ref().ok()?;
    let message = event.normalized().iter().find_map(|chunk| match chunk {
        LlmResponseChunk::StreamError { message } => Some(message),
        _ => None,
    })?;
    if event.is_content_policy_violation() {
        return Some(LlmClientError::UpstreamHttp {
            status: StatusCode::BAD_REQUEST,
            body: serde_json::json!({
                "error": {
                    "code": "content_policy_violation",
                    "message": message,
                }
            })
            .to_string(),
            headers: Box::default(),
        });
    }
    let structured_sse_overflow = event
        .preservation()
        .is_some_and(|p| backend.is_structured_overflow_value(p.raw()));
    let scrubbed =
        redact_classification_headers(message.clone(), metadata, backend.is_forwarding_auth());
    if structured_sse_overflow
        || backend.is_structured_overflow(message)
        || backend.is_context_overflow(&scrubbed)
    {
        return Some(LlmClientError::ContextWindowExceeded {
            model: target_name.clone(),
            message: message.clone(),
        });
    }
    None
}

// Uses Retry-After when supplied, capped so an upstream cannot stall a request indefinitely.
fn retry_after_delay(headers: &HeaderMap) -> Option<Duration> {
    let value = headers.get(RETRY_AFTER)?.to_str().ok()?;
    let delay = if let Ok(seconds) = value.parse::<u64>() {
        Duration::from_secs(seconds)
    } else {
        let retry_at = httpdate::parse_http_date(value).ok()?;
        retry_at
            .duration_since(SystemTime::now())
            .unwrap_or(Duration::ZERO)
    };
    Some(delay.min(MAX_RETRY_AFTER))
}

fn retry_delay(retry_number: u64, retry_after: Option<Duration>) -> Duration {
    // Retry-After wins; otherwise double 250 ms up to the two-second cap.
    retry_after.unwrap_or_else(|| {
        let multiplier = 1_u32 << retry_number.min(3);
        INITIAL_RETRY_DELAY
            .saturating_mul(multiplier)
            .min(MAX_RETRY_BACKOFF)
    })
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn record_gen_ai_request(url: &str, model: &str, streaming: bool) {
    let span = tracing::Span::current();
    span.record("gen_ai.request.model", model);
    if streaming {
        span.record("gen_ai.request.stream", true);
    }
    if let Ok(url) = reqwest::Url::parse(url) {
        if let Some(host) = url.host_str() {
            span.record("server.address", host);
        }
        if let Some(port) = url.port_or_known_default() {
            span.record("server.port", i64::from(port));
        }
    }
}

pub(crate) fn convert_reqwest_error(error: reqwest::Error) -> LlmClientError {
    // Reqwest labels truncated or otherwise unreadable response bodies as decode
    // errors, so distinguish them from serde JSON failures at the call site.
    let error = error.without_url();
    // reqwest reports a connect-phase timeout as both `is_connect()` and
    // `is_timeout()`. Check connect first: no request was sent on the failed
    // connection, so it is a transport failure like a refused connection.
    if error.is_connect() {
        LlmClientError::Transport {
            source: Box::new(error),
        }
    } else if error.is_timeout() {
        LlmClientError::Timeout {
            source: Box::new(error),
        }
    } else if error.is_builder() {
        LlmClientError::Configuration {
            message: format!("failed to build upstream request: {error}"),
        }
    } else {
        LlmClientError::Transport {
            source: Box::new(error),
        }
    }
}

// Forwards safe metadata headers, or all application headers when forwarding auth.
fn forward_metadata_headers(
    builder: RequestBuilder,
    metadata: Option<&Metadata>,
    backend: &Backend,
) -> RequestBuilder {
    let Some(headers) = metadata.and_then(|metadata| metadata.http_headers.as_ref()) else {
        return builder;
    };
    let mut forwarded = HeaderMap::with_capacity(headers.len());
    for (name, value) in headers {
        let is_allowed = if backend.is_forwarding_auth() {
            !backend.is_provider_owned_header(name.as_str())
        } else {
            is_allowed_metadata_header(name.as_str())
        };
        if is_allowed && is_forwardable_header(name.as_str(), headers) {
            forwarded.append(name, value.clone());
        }
    }
    builder.headers(forwarded)
}

// Configured headers replace existing values for the same case-insensitive name.
fn apply_extra_headers(builder: RequestBuilder, backend: &Backend) -> RequestBuilder {
    let mut headers = HeaderMap::with_capacity(backend.extra_headers().len());
    // Names and values are validated by TranslatingLlmClient::new.
    for (name, value) in backend.extra_headers() {
        let name = HeaderName::from_bytes(name.as_bytes()).expect("validated header name");
        let value = HeaderValue::from_bytes(value.as_bytes()).expect("validated header value");
        headers.insert(name, value);
    }
    builder.headers(headers)
}

// Overwrites the outbound body's `model` field with the resolved model id.
fn set_json_model(body: &mut Value, model: &str) {
    if let Value::Object(object) = body {
        object.insert("model".to_string(), Value::String(model.to_string()));
    }
}

// The Codex Responses endpoint requires item-list input even on the preserved-body path.
fn normalize_codex_string_input(url: &str, body: &mut Value) {
    let codex = reqwest::Url::parse(url).ok().is_some_and(|url| {
        url.path()
            .trim_end_matches('/')
            .ends_with("/backend-api/codex/responses")
    });
    if codex && let Some(input @ Value::String(_)) = body.get_mut("input") {
        let text = input.take();
        *input = json!([{"type": "message", "role": "user", "content": text}]);
    }
}

fn rejects_template_options(error: &LlmClientError) -> bool {
    if error.is_content_policy_violation() {
        return false;
    }
    let LlmClientError::UpstreamHttp { status, body, .. } = error else {
        return false;
    };
    if !matches!(
        *status,
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
    ) {
        return false;
    }
    let parsed = serde_json::from_str::<Value>(body).ok();
    let envelope = parsed
        .as_ref()
        .filter(|value| value.is_object())
        .map(|value| {
            value
                .get("error")
                .filter(|err| err.is_object())
                .unwrap_or(value)
        });
    let message = match envelope {
        Some(error) => error
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| error.get("error").and_then(Value::as_str))
            .unwrap_or_default(),
        None => body,
    }
    .to_ascii_lowercase();
    let field = envelope
        .and_then(|error| error.get("param"))
        .and_then(Value::as_str);
    let code = envelope
        .and_then(|error| error.get("code"))
        .and_then(Value::as_str);
    (field == Some("chat_template_kwargs") || message.contains("chat_template_kwargs"))
        && (matches!(code, Some("unknown_parameter" | "unsupported_parameter"))
            || [
                "unrecognized request argument",
                "unknown parameter",
                "unsupported parameter",
                "unexpected keyword argument",
                "unknown field",
                "unsupported field",
                "extra inputs are not permitted",
            ]
            .iter()
            .any(|phrase| message.contains(phrase)))
}

// Drops fields accepted by OpenAI-like APIs but rejected by Anthropic Messages.
//
// A router can serve earlier turns of a session from an OpenAI-format target and
// later turns from an Anthropic one. Clients such as Claude Code send
// `context_management` on every turn, so the Anthropic leg must strip it or the
// upstream rejects the request (for example `clear_thinking_20251015` strategy
// requires `thinking` to be enabled or adaptive).
fn strip_anthropic_incompatible_fields(body: &mut Value) {
    if let Value::Object(object) = body {
        object.remove("reasoning_effort");
        object.remove("context_management");
        // `strict: false` is the default, and Bedrock rejects the field outright.
        if let Some(Value::Array(tools)) = object.get_mut("tools") {
            for tool in tools {
                if let Value::Object(tool) = tool
                    && tool.get("strict") == Some(&Value::Bool(false))
                {
                    tool.remove("strict");
                }
            }
        }
    }
}

// NVIDIA Inference API's Anthropic-compatible schema rejects the strict tool-use
// extension that native Anthropic accepts.
fn nvidia_inference_api_backend(backend: &Backend) -> bool {
    reqwest::Url::parse(backend.base_url())
        .ok()
        .is_some_and(|url| {
            url.host_str()
                .is_some_and(|host| host.eq_ignore_ascii_case("inference-api.nvidia.com"))
        })
}

fn strip_anthropic_tool_strict(body: &mut Value) {
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return;
    };
    for tool in tools.iter_mut().filter_map(Value::as_object_mut) {
        tool.remove("strict");
    }
}

// Removes replayed `thinking` blocks that carry no signature.
//
// Anthropic requires signed thinking blocks on replay. A router can serve earlier
// turns of a session from an OpenAI-format target whose thinking blocks are
// unsigned, so the Anthropic leg must drop them or the upstream rejects the
// request. Bedrock enforces this (surfacing as a SigV4 signature mismatch) where
// Azure-hosted Anthropic currently does not.
fn strip_unsigned_thinking_blocks(body: &mut Value) {
    let Value::Object(object) = body else {
        return;
    };
    let Some(Value::Array(messages)) = object.get_mut("messages") else {
        return;
    };
    for message in messages {
        strip_unsigned_thinking_from_message(message);
    }
}

// Drops unsigned thinking blocks from one message, collapsing content that ends
// up empty to an empty string so the message stays valid.
fn strip_unsigned_thinking_from_message(message: &mut Value) {
    let Value::Object(message) = message else {
        return;
    };
    let Some(Value::Array(blocks)) = message.get("content") else {
        return;
    };
    if !blocks.iter().any(is_unsigned_thinking_block) {
        return;
    }
    let Some(Value::Array(blocks)) = message.get_mut("content") else {
        return;
    };
    blocks.retain(|block| !is_unsigned_thinking_block(block));
    if blocks.is_empty() {
        message.insert("content".to_string(), Value::String(String::new()));
    }
}

// A thinking block is unsigned when `signature` is absent or empty.
fn is_unsigned_thinking_block(block: &Value) -> bool {
    if block.get("type").and_then(Value::as_str) != Some("thinking") {
        return false;
    }
    !matches!(
        block.get("signature").and_then(Value::as_str),
        Some(signature) if !signature.is_empty()
    )
}

// Forces the target's configured reasoning effort onto the outbound body, replacing the
// caller's value. Unlike `extra_body`, this is an override: a route that sends one model at a
// higher effort than the client asked for is the point of the setting.
fn apply_reasoning_effort(body: &mut Value, backend: &Backend) {
    let Some(effort) = backend.reasoning_effort() else {
        return;
    };
    let Value::Object(object) = body else {
        return;
    };
    match backend {
        // Responses nests effort under `reasoning`, Anthropic under `output_config`.
        Backend::OpenAiResponses(_) => set_nested_effort(object, "reasoning", effort),
        Backend::Anthropic(_) => set_nested_effort(object, "output_config", effort),
        Backend::AmazonConverse(_) => set_nested_effort(object, "outputConfig", effort),
        Backend::OpenAiChat(_) => {
            // Chat Completions takes effort as a top-level field.
            object.insert(
                "reasoning_effort".to_string(),
                Value::String(effort.to_string()),
            );
        }
    }
}

// Replaces only `effort` inside `key`, keeping fields the caller set next to it (`summary` or
// `format`, for example). A non-object value there is malformed and is replaced whole.
fn set_nested_effort(object: &mut serde_json::Map<String, Value>, key: &str, effort: &str) {
    let container = object
        .entry(key.to_string())
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    if !container.is_object() {
        *container = Value::Object(serde_json::Map::new());
    }
    if let Value::Object(container) = container {
        container.insert("effort".to_string(), Value::String(effort.to_string()));
    }
}

// Applies target defaults without overriding fields supplied by the caller.
fn merge_extra_body(body: &mut Value, extra_body: &BTreeMap<String, Value>) {
    let Value::Object(object) = body else {
        return;
    };
    for (key, value) in extra_body {
        object.entry(key.clone()).or_insert_with(|| value.clone());
    }
}

fn omit_configured_body_fields(body: &mut Value, omit_body_fields: &BTreeSet<String>) {
    let Value::Object(object) = body else {
        return;
    };
    for key in omit_body_fields {
        object.remove(key);
    }
}

// Anthropic and Bedrock both cap a request at four blocks carrying
// `cache_control`, counting tools, system blocks and message blocks together.
const MAX_CACHE_CONTROL_BLOCKS: usize = 4;

// Counts the blocks upstream will see carrying a `cache_control` marker. The
// marker's own value holds no such key, so it is never counted twice.
fn count_cache_control_blocks(value: &Value) -> usize {
    match value {
        Value::Object(map) => {
            usize::from(map.contains_key("cache_control"))
                + map.values().map(count_cache_control_blocks).sum::<usize>()
        }
        Value::Array(items) => items.iter().map(count_cache_control_blocks).sum(),
        _ => 0,
    }
}

// Marks the final caller content block before any temporary guidance notes so
// the next turn can still reuse the prefix once those notes are gone.
fn enable_anthropic_guidance_caching(body: &mut Value, temporary_note_count: usize) {
    if temporary_note_count == 0 {
        return;
    }
    // Anthropic rejects a fifth cache marker with HTTP 400.
    // This check preserves the caller's markers when the request has reached that limit.
    if count_cache_control_blocks(body) >= MAX_CACHE_CONTROL_BLOCKS {
        return;
    }
    // New block markers match the caller's top-level TTL policy when present.
    let marker = body
        .get("cache_control")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({"type":"ephemeral"}));
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    let mut remaining = temporary_note_count;
    // Temporary guidance is absent next turn, so the breakpoint must precede it.
    for message in messages.iter_mut().rev() {
        match message.get_mut("content") {
            Some(content @ Value::String(_)) if remaining == 0 => {
                let text = std::mem::take(content);
                *content = serde_json::json!([{
                    "type": "text", "text": text, "cache_control": marker
                }]);
                return;
            }
            Some(Value::String(_)) => remaining = remaining.saturating_sub(1),
            Some(Value::Array(blocks)) => {
                if remaining >= blocks.len() {
                    remaining -= blocks.len();
                    continue;
                }
                let index = blocks.len() - remaining - 1;
                if let Some(block) = blocks[index].as_object_mut() {
                    block.entry("cache_control".to_string()).or_insert(marker);
                }
                return;
            }
            _ => {}
        }
    }
}

// GPT-5.6 and GPT-6 cache writes end at selected message or content boundaries.
// A temporary suffix needs a separate cache entry before it so the next request can reuse the prefix.
fn enable_openai_guidance_caching(
    body: &mut Value,
    format: WireFormat,
    model: &ModelId,
    suffix: usize,
) {
    let name = model.as_str().rsplit('/').next().unwrap_or_default();
    let supported = name == "gpt-5.6"
        || name.starts_with("gpt-5.6-")
        || name == "gpt-6"
        || name.starts_with("gpt-6-")
        || name.starts_with("gpt-6.");
    // Explicit-only callers choose their write locations.
    // This helper adds markers only for names recognized by its model-name check.
    if suffix == 0
        || !supported
        || body
            .pointer("/prompt_cache_options/mode")
            .and_then(Value::as_str)
            == Some("explicit")
    {
        return;
    }
    let key = if format == WireFormat::OpenAiResponses {
        "input"
    } else {
        "messages"
    };
    let Some(items) = body.get_mut(key).and_then(Value::as_array_mut) else {
        return;
    };
    let marker_count = items
        .iter()
        .map(|item| {
            ["content", "output"]
                .iter()
                .filter_map(|key| item.get(key).and_then(Value::as_array))
                .flatten()
                .filter(|block| block.get("prompt_cache_breakpoint").is_some())
                .count()
        })
        .sum::<usize>();
    // Implicit mode reserves one of the four write slots for the provider's final breakpoint.
    if marker_count >= 3 {
        return;
    }
    let Some(prefix_len) = items.len().checked_sub(suffix) else {
        return;
    };
    for item in items[..prefix_len].iter_mut().rev() {
        let field = if item.get("type").and_then(Value::as_str) == Some("function_call_output") {
            "output"
        } else if matches!(
            item.get("role").and_then(Value::as_str),
            Some("user" | "tool" | "developer" | "system")
        ) {
            "content"
        } else {
            continue;
        };
        let Some(content) = item.get_mut(field) else {
            continue;
        };
        if let Value::String(text) = content {
            let text = std::mem::take(text);
            let kind = if format == WireFormat::OpenAiResponses {
                "input_text"
            } else {
                "text"
            };
            *content = serde_json::json!([{"type":kind,"text":text}]);
        }
        // Empty content arrays have no block to mark, so the search continues through earlier items.
        if let Some(block) = content
            .as_array_mut()
            .and_then(|blocks| blocks.last_mut())
            .and_then(Value::as_object_mut)
        {
            block
                .entry("prompt_cache_breakpoint".to_string())
                .or_insert_with(|| serde_json::json!({"mode":"explicit"}));
            return;
        }
    }
}

// Requests streamed Chat usage by default while preserving an explicit caller choice.
fn ensure_openai_stream_usage(body: &mut Value) {
    let Value::Object(object) = body else {
        return;
    };
    if object.get("stream").and_then(Value::as_bool) != Some(true) {
        return;
    }

    match object.get_mut("stream_options") {
        Some(Value::Object(options)) => {
            options
                .entry("include_usage".to_string())
                .or_insert(Value::Bool(true));
        }
        _ => {
            let mut options = Map::new();
            options.insert("include_usage".to_string(), Value::Bool(true));
            object.insert("stream_options".to_string(), Value::Object(options));
        }
    }
}

fn is_allowed_metadata_header(name: &str) -> bool {
    ALLOWED_METADATA_HEADERS
        .iter()
        .any(|allowed| name.eq_ignore_ascii_case(allowed))
}

fn is_forwardable_header(name: &str, headers: &HeaderMap) -> bool {
    !NON_FORWARDABLE_HEADERS
        .iter()
        .any(|blocked| name.eq_ignore_ascii_case(blocked))
        && !headers.get_all("connection").iter().any(|value| {
            value
                .as_bytes()
                .split(|byte| *byte == b',')
                .any(|option| option.trim_ascii().eq_ignore_ascii_case(name.as_bytes()))
        })
}

fn is_credential_header_name(lower: &str) -> bool {
    lower.split(['-', '_']).any(|segment| {
        matches!(
            segment,
            "authorization"
                | "cookie"
                | "key"
                | "apikey"
                | "token"
                | "secret"
                | "auth"
                | "pin"
                | "cred"
                | "credential"
                | "credentials"
                | "password"
                | "bearer"
        )
    })
}

fn push_auth_scheme_bare_token(raw: &str, out: &mut Vec<String>) {
    let trimmed = raw.trim();
    for scheme in ["bearer ", "basic ", "token "] {
        if trimmed.len() > scheme.len() && trimmed[..scheme.len()].eq_ignore_ascii_case(scheme) {
            let rest = trimmed[scheme.len()..].trim();
            if !rest.is_empty() {
                out.push(rest.to_owned());
            }
        }
    }
}

fn is_numeric_scalar_token(tok: &str) -> bool {
    !tok.is_empty()
        && tok
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.'))
}

fn collect_forwarded_secrets(headers: &HeaderMap, outward: bool) -> (Vec<String>, Vec<String>) {
    let mut long_secrets = Vec::new();
    let mut short_or_scalar = Vec::new();
    for (name, value) in headers {
        if !is_forwardable_header(name.as_str(), headers) {
            continue;
        }
        let Ok(raw) = value.to_str() else {
            continue;
        };
        if raw.is_empty() {
            continue;
        }
        let lower = name.as_str().to_ascii_lowercase();
        if [
            "x-request-id",
            "x-client-request-id",
            "x-session-id",
            "session-id",
            "thread-id",
            "x-task-id",
            "x-initiator",
            "user-agent",
            "accept",
            "anthropic-version",
            "openai-beta",
        ]
        .contains(&lower.as_str())
        {
            continue;
        }
        if is_credential_header_name(&lower) {
            let mut candidates = vec![raw.to_owned()];
            push_auth_scheme_bare_token(raw, &mut candidates);
            for tok in candidates {
                if tok.len() < 4
                    || matches!(tok.as_str(), "true" | "false" | "null")
                    || is_numeric_scalar_token(&tok)
                    || serde_json::from_str::<serde_json::Number>(&tok).is_ok()
                {
                    short_or_scalar.push(tok);
                } else {
                    long_secrets.push(tok);
                }
            }
            continue;
        }
        if [
            "x-stainless-",
            "x-switchyard-",
            "x-claude-code-",
            "x-codex-",
            "x-dynamo-",
            "x-nemo-relay-",
        ]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
        {
            continue;
        }
        if outward {
            if matches!(raw, "true" | "false" | "null") || is_numeric_scalar_token(raw) {
                continue;
            }
            if raw.len() < 4 {
                short_or_scalar.push(raw.to_owned());
            } else {
                long_secrets.push(raw.to_owned());
            }
        } else if raw.len() >= 16 && !is_numeric_scalar_token(raw) {
            long_secrets.push(raw.to_owned());
        }
    }
    short_or_scalar.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    short_or_scalar.dedup();
    (long_secrets, short_or_scalar)
}

fn replace_bounded_token(text: &str, token: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let tok = token.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    let mut changed = false;
    while let Some(rel) = text[cursor..].find(token) {
        let start = cursor + rel;
        let end = start + tok.len();
        let left_ok = start == 0 || !is_word(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_word(bytes[end]);
        if left_ok && right_ok {
            out.push_str(&text[cursor..start]);
            out.push_str("[REDACTED]");
            cursor = end;
            changed = true;
        } else {
            let step = text[start..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&text[cursor..start + step]);
            cursor = start + step;
        }
    }
    if !changed {
        return None;
    }
    out.push_str(&text[cursor..]);
    Some(out)
}

fn scrub_lexical_tokens(
    body: String,
    redactor: &switchyard_protocol::ProviderKeyRedactor,
    short_or_scalar: &[String],
) -> String {
    let valid_json = serde_json::from_str::<Value>(&body).is_ok();
    let bytes = body.as_bytes();
    let mut out = String::with_capacity(body.len());
    let mut i = 0usize;
    let mut last_key_is_code = false;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let start = i;
                i += 1;
                let mut closed = false;
                while i < bytes.len() {
                    match bytes[i] {
                        b'\\' => i = (i + 2).min(bytes.len()),
                        b'"' => {
                            closed = true;
                            i += 1;
                            break;
                        }
                        _ => i += 1,
                    }
                }
                let raw_tok = &body[start..i];
                let mut ws = i;
                while ws < bytes.len() && matches!(bytes[ws], b' ' | b'\t' | b'\r' | b'\n') {
                    ws += 1;
                }
                let is_key = bytes.get(ws) == Some(&b':');
                let decoded_tok = serde_json::from_str::<String>(raw_tok).ok();
                if is_key
                    && matches!(
                        decoded_tok.as_deref(),
                        Some(
                            "error"
                                | "code"
                                | "message"
                                | "type"
                                | "param"
                                | "response"
                                | "sequence_number"
                        )
                    )
                {
                    last_key_is_code = decoded_tok.as_deref() == Some("code");
                    out.push_str(raw_tok);
                    continue;
                }
                if !is_key
                    && last_key_is_code
                    && matches!(
                        decoded_tok.as_deref(),
                        Some("content_policy_violation" | "context_length_exceeded")
                    )
                {
                    last_key_is_code = false;
                    out.push_str(raw_tok);
                    continue;
                }
                last_key_is_code = false;
                if let Some(decoded) = decoded_tok {
                    let mut scrubbed = redactor.text(decoded.clone());
                    for short in short_or_scalar {
                        if let Some(replaced) = replace_bounded_token(&scrubbed, short) {
                            scrubbed = replaced;
                        }
                    }
                    if scrubbed != decoded {
                        out.push_str(&Value::String(scrubbed).to_string());
                    } else {
                        out.push_str(raw_tok);
                    }
                } else {
                    let scrubbed = redactor.json(raw_tok.to_owned());
                    let inner_end = if closed && scrubbed.len() >= 2 {
                        scrubbed.len() - 1
                    } else {
                        scrubbed.len()
                    };
                    let mut inner = scrubbed[1..inner_end].to_owned();
                    for short in short_or_scalar {
                        if let Some(replaced) = replace_bounded_token(&inner, short) {
                            inner = replaced;
                        }
                    }
                    out.push('"');
                    out.push_str(&inner.replace('"', "\\\""));
                    if closed {
                        out.push('"');
                    }
                }
            }
            b':' | b' ' | b'\t' | b'\r' | b'\n' => {
                out.push(bytes[i] as char);
                i += 1;
            }
            b'{' | b'}' | b'[' | b']' | b',' => {
                last_key_is_code = false;
                out.push(bytes[i] as char);
                i += 1;
            }
            _ => {
                last_key_is_code = false;
                let start = i;
                while i < bytes.len()
                    && !matches!(
                        bytes[i],
                        b'"' | b'{'
                            | b'}'
                            | b'['
                            | b']'
                            | b','
                            | b':'
                            | b' '
                            | b'\t'
                            | b'\r'
                            | b'\n'
                    )
                {
                    i += 1;
                }
                let raw_span = &body[start..i];
                if short_or_scalar.iter().any(|s| s == raw_span) {
                    out.push_str("\"[REDACTED]\"");
                } else if valid_json {
                    out.push_str(raw_span);
                } else {
                    let mut scrubbed = redactor.text(raw_span.to_owned());
                    for short in short_or_scalar {
                        if let Some(replaced) = replace_bounded_token(&scrubbed, short) {
                            scrubbed = replaced;
                        }
                    }
                    out.push_str(&scrubbed);
                }
            }
        }
    }
    out
}

fn scrub_client_error(
    error: &mut LlmClientError,
    metadata: Option<&Metadata>,
    is_forwarding_auth: bool,
) {
    match error {
        LlmClientError::UpstreamHttp { body, .. } => {
            *body = redact_forwarded_headers(std::mem::take(body), metadata, is_forwarding_auth);
        }
        LlmClientError::ContextWindowExceeded { message, .. } => {
            *message =
                redact_forwarded_headers(std::mem::take(message), metadata, is_forwarding_auth);
        }
        _ => {}
    }
}

fn scrub_stream_error_event(
    event: LlmResponseStreamEvent,
    metadata: Option<&Metadata>,
) -> LlmResponseStreamEvent {
    let is_policy = event.is_content_policy_violation();
    let has_err = event.normalized().iter().any(|c| {
        matches!(
            c,
            LlmResponseChunk::StreamError { .. } | LlmResponseChunk::DecodeError { .. }
        )
    });
    if !has_err {
        return event;
    }
    let (preservation, mut normalized) = event.into_parts();
    for chunk in &mut normalized {
        if let LlmResponseChunk::StreamError { message }
        | LlmResponseChunk::DecodeError { message } = chunk
        {
            *message = redact_forwarded_headers(std::mem::take(message), metadata, true);
        }
    }
    if let Some(pres) = preservation {
        let (source, raw_value) = pres.into_parts();
        let orig_type = raw_value
            .get("type")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let message = normalized
            .iter()
            .find_map(|chunk| match chunk {
                LlmResponseChunk::StreamError { message }
                | LlmResponseChunk::DecodeError { message } => Some(message.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "stream error".to_string());
        let scrubbed_raw = redact_forwarded_headers(raw_value.to_string(), metadata, true);
        if let Ok(mut payload) = serde_json::from_str::<Value>(&scrubbed_raw) {
            if let Some(kind) = orig_type
                && matches!(kind.as_str(), "response.failed" | "error")
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("type".to_string(), Value::String(kind));
            }
            if is_policy {
                match source.as_str() {
                    "openai_responses" => {
                        if let Some(obj) = payload.as_object_mut() {
                            obj.insert(
                                "type".to_string(),
                                Value::String("response.failed".to_string()),
                            );
                            if !obj.get("response").is_some_and(Value::is_object) {
                                obj.insert("response".to_string(), serde_json::json!({}));
                            }
                            if let Some(resp) =
                                obj.get_mut("response").and_then(Value::as_object_mut)
                            {
                                resp.insert(
                                    "error".to_string(),
                                    serde_json::json!({
                                        "code": "content_policy_violation",
                                        "message": message,
                                    }),
                                );
                            }
                        }
                    }
                    "anthropic_messages" => {
                        if let Some(obj) = payload.as_object_mut() {
                            obj.insert("type".to_string(), Value::String("error".to_string()));
                            obj.insert(
                                "error".to_string(),
                                serde_json::json!({
                                    "type": "invalid_request_error",
                                    "code": "content_policy_violation",
                                    "message": message,
                                }),
                            );
                        }
                    }
                    _ => {
                        if let Some(obj) = payload.as_object_mut() {
                            obj.insert(
                                "error".to_string(),
                                serde_json::json!({
                                    "code": "content_policy_violation",
                                    "message": message,
                                }),
                            );
                        }
                    }
                }
            }
            return LlmResponseStreamEvent::preserved(source, payload, normalized);
        }
    }
    LlmResponseStreamEvent::new(normalized)
}

fn redact_classification_headers(
    body: String,
    metadata: Option<&Metadata>,
    is_forwarding_auth: bool,
) -> String {
    redact_headers_with_scope(body, metadata, is_forwarding_auth, false)
}

fn redact_forwarded_headers(
    body: String,
    metadata: Option<&Metadata>,
    is_forwarding_auth: bool,
) -> String {
    redact_headers_with_scope(body, metadata, is_forwarding_auth, true)
}

fn redact_headers_with_scope(
    mut body: String,
    metadata: Option<&Metadata>,
    is_forwarding_auth: bool,
    outward: bool,
) -> String {
    if !is_forwarding_auth {
        return body;
    }
    let Some(headers) = metadata.and_then(|metadata| metadata.http_headers.as_ref()) else {
        return body;
    };
    let (long_secrets, short_or_scalar) = collect_forwarded_secrets(headers, outward);
    let redactor = switchyard_protocol::ProviderKeyRedactor::new(&long_secrets);
    if redactor.is_empty() && short_or_scalar.is_empty() {
        return body;
    }
    if matches!(body.trim_start().as_bytes().first(), Some(b'{' | b'[')) {
        return scrub_lexical_tokens(body, &redactor, &short_or_scalar);
    }
    body = redactor.json(body);
    body = redactor.text(body);
    for short in &short_or_scalar {
        if let Some(replaced) = replace_bounded_token(&body, short) {
            body = replaced;
        }
    }
    body
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::io::{Read, Write};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread::JoinHandle;

    use serde_json::json;
    use switchyard_protocol::{completion_text, text_request};
    #[cfg(feature = "media")]
    use switchyard_translation::{decode_request, encode_request};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    #[cfg(feature = "media")]
    use crate::VideoMode;
    use crate::backend::HttpBackendConfig;

    /// Decodes a wire body into a request, as a server endpoint does before calling the client.
    fn wire_request(
        body: Value,
        http_headers: Option<http::HeaderMap>,
        wire_format: WireFormat,
    ) -> switchyard_translation::Result<Request> {
        Ok(Request {
            llm_request: switchyard_translation::decode_request(wire_format, &body)?,
            raw_request: None,
            metadata: Some(Metadata {
                http_headers,
                ..Default::default()
            }),
        })
    }

    fn assert_tool_call_name(agg: &switchyard_protocol::AggLlmResponse, name: &str) {
        let Some(switchyard_protocol::ContentBlock::ToolCall(call)) =
            agg.outputs[0].content.first()
        else {
            panic!("expected a tool call, got {:?}", agg.outputs[0].content);
        };
        assert_eq!(call.name, name);
    }

    fn config(base_url: &str) -> HttpBackendConfig {
        HttpBackendConfig {
            base_url: base_url.to_string(),
            api_key: Some("secret".to_string()),
            forward_auth: false,
            extra_headers: BTreeMap::new(),
            extra_body: BTreeMap::new(),
            omit_body_fields: BTreeSet::new(),
            reasoning_effort: None,
            max_retries: 0,
            failure_cooldown: Duration::ZERO,
            timeout: None,
        }
    }

    #[tokio::test]
    async fn converse_uses_routed_model_and_stream_mode_in_the_url()
    -> std::result::Result<(), Box<dyn Error + Send + Sync>> {
        use aws_smithy_eventstream::frame::write_message_to;
        use aws_smithy_types::event_stream::{Header, HeaderValue, Message};
        use wiremock::matchers::{body_json, header};

        let server = MockServer::start().await;
        let model = "example/model-v1:0";
        let messages = json!([{"role":"user","content":[{"text":"Hello"}]}]);
        let body = json!({"messages":messages,"outputConfig":{"effort":"low"}});
        let response = json!({
            "output":{"message":{"role":"assistant","content":[{"text":"Hi"}]}},
            "stopReason":"end_turn",
            "usage":{"inputTokens":2,"outputTokens":1,"totalTokens":3}
        });

        let mut frames = Vec::new();
        for (kind, payload) in [
            ("messageStart", json!({"role":"assistant"})),
            (
                "contentBlockDelta",
                json!({"contentBlockIndex":0,"delta":{"text":"Hi"}}),
            ),
            ("contentBlockStop", json!({"contentBlockIndex":0})),
            ("messageStop", json!({"stopReason":"end_turn"})),
            ("metadata", json!({"usage":response["usage"]})),
        ] {
            let headers = [
                (":message-type", "event"),
                (":event-type", kind),
                (":content-type", "application/json"),
            ]
            .map(|(name, value)| Header::new(name, HeaderValue::String(value.into())));
            let message = Message::new_from_parts(headers.into(), serde_json::to_vec(&payload)?);
            write_message_to(&message, &mut frames)?;
        }

        let base_url = format!("{}/bedrock/v1", server.uri());
        let mut caller_headers = http::HeaderMap::new();
        caller_headers.insert("authorization", "Bearer caller".parse()?);
        caller_headers.insert("chatgpt-account-id", "account".parse()?);
        caller_headers.insert("x-openai-fedramp", "true".parse()?);
        for (streaming, operation, backend_config, authorization, template, mut request) in [
            (
                false,
                "converse",
                config(&base_url),
                "Bearer secret",
                ResponseTemplate::new(200).set_body_json(&response),
                wire_request(
                    json!({"messages":messages,"model":"stale","stream":true,"outputConfig":{"effort":"low"}}),
                    None,
                    WireFormat::AmazonConverse,
                )?,
            ),
            (
                true,
                "converse-stream",
                forwarding_config(&base_url),
                "Bearer caller",
                ResponseTemplate::new(200)
                    .set_body_bytes(frames)
                    .insert_header("content-type", "application/vnd.amazon.eventstream"),
                wire_request(
                    json!({"model":"route","input":"Hello","stream":true,"reasoning":{"effort":"minimal"}}),
                    Some(caller_headers),
                    WireFormat::OpenAiResponses,
                )?,
            ),
        ] {
            Mock::given(method("POST"))
                .and(path(format!(
                    "/bedrock/model/example%2Fmodel-v1:0/{operation}"
                )))
                .and(header("authorization", authorization))
                .and(|request: &wiremock::Request| {
                    !request.headers.contains_key("chatgpt-account-id")
                        && !request.headers.contains_key("x-openai-fedramp")
                })
                .and(body_json(&body))
                .respond_with(template)
                .expect(1)
                .mount(&server)
                .await;
            request.llm_request.stream = streaming;
            let client = TranslatingLlmClient::new(&[ModelConfig::new(
                "route",
                Backend::AmazonConverse(backend_config),
                None,
            )
            .with_provider_model(model)
            .with_reasoning_effort_map(BTreeMap::from([("minimal".into(), "low".into())]))])?;
            let result = client
                .call_rewrite_model(request, Some(&ModelId::from("route")))
                .await?;
            assert_eq!(
                matches!(result.llm_response, LlmResponse::Stream(_)),
                streaming
            );
            let agg = result.llm_response.into_agg().await?;
            assert_eq!(completion_text(&agg), "Hi");
            assert_eq!(agg.usage.total_tokens, Some(3));
            if !streaming {
                let encoded = observed_translation::encode_response(
                    &agg,
                    WireFormat::AmazonConverse,
                    Some(model),
                    &Default::default(),
                )?;
                assert_eq!(encoded, response);
            }
        }
        Ok(())
    }

    #[cfg(feature = "media")]
    #[tokio::test]
    async fn target_media_prepares_preserved_body_without_mutating_answer_or_controls()
    -> std::result::Result<(), Box<dyn Error + Send + Sync>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(chat_success_response())
            .expect(2)
            .mount(&server)
            .await;
        let backend = Backend::OpenAiChat(config(&format!("{}/v1", server.uri())));
        let client = TranslatingLlmClient::new(&[
            ModelConfig::new("judge", backend.clone(), None),
            ModelConfig::new("judge", backend.clone(), None)
                .with_provider_model("shared-model")
                .with_media(MediaConfig {
                    max_images: Some(0),
                    video: VideoMode::Omit,
                    ..Default::default()
                }),
            ModelConfig::new("answer", backend.clone(), None)
                .with_provider_model("shared-model")
                .with_media(MediaConfig {
                    max_images: Some(0),
                    video: VideoMode::Omit,
                    ..Default::default()
                }),
            ModelConfig::new("answer", backend, None).with_provider_model("shared-model"),
        ])?;
        let body = json!({"model":"route", "temperature":0.2, "custom_control":{"keep":true}, "messages":[{"role":"user","content":[
            {"type":"text","text":"question"},
            {"type":"image_url","image_url":{"url":"https://example.com/image.png","detail":"high"}},
            {"type":"video_url","video_url":{"url":"https://example.com/clip.mp4"}}
        ]}]});
        let request = Request {
            llm_request: decode_request(WireFormat::OpenAiChat, &body)?,
            ..Default::default()
        };
        client
            .call_rewrite_model(request.clone(), Some(&ModelId::from("judge")))
            .await?;
        client
            .call_rewrite_model(request.clone(), Some(&ModelId::from("answer")))
            .await?;
        assert_eq!(
            encode_request(&request.llm_request, WireFormat::OpenAiChat)?,
            body
        );
        let received = server.received_requests().await.unwrap();
        let judge: Value = serde_json::from_slice(&received[0].body)?;
        let answer: Value = serde_json::from_slice(&received[1].body)?;
        assert_eq!(
            judge["messages"][0]["content"][1]["text"],
            "[image omitted]"
        );
        assert_eq!(
            judge["messages"][0]["content"][2]["text"],
            "[video omitted]"
        );
        assert_eq!(
            answer["messages"][0]["content"][1],
            body["messages"][0]["content"][1]
        );
        assert_eq!(
            answer["messages"][0]["content"][2],
            body["messages"][0]["content"][2]
        );
        for prepared in [judge, answer] {
            assert_eq!(prepared["model"], "shared-model");
            assert_eq!(prepared["custom_control"], body["custom_control"]);
            assert_eq!(prepared["temperature"], body["temperature"]);
        }
        Ok(())
    }

    #[test]
    fn provider_endpoint_urls_preserve_query_and_fragment() {
        let invalid_url = "not a URL/";
        let backend = Backend::OpenAiResponses(config(invalid_url));
        assert!(openai_url(invalid_url, "/responses").is_err());
        assert_eq!(backend.url(), invalid_url);
        assert_eq!(
            AuxiliaryOperation::ResponsesCompact.url(&backend),
            invalid_url
        );

        let anthropic = Backend::Anthropic(config(invalid_url));
        assert_eq!(anthropic.url(), invalid_url);
        assert_eq!(anthropic.count_tokens_url(), invalid_url);

        for path in ["", "/v1/", "/v1/messages"] {
            for tail in [
                "",
                "?api-version=2026-09-01&value=%2F/",
                "#fragment?value=/",
            ] {
                let base_url = format!("https://example.com{path}{tail}");
                let backend = Backend::Anthropic(config(&base_url));
                assert_eq!(
                    backend.url(),
                    format!("https://example.com/v1/messages{tail}")
                );
                assert_eq!(
                    AuxiliaryOperation::AnthropicCountTokens.url(&backend),
                    format!("https://example.com/v1/messages/count_tokens{tail}")
                );
            }
        }

        for path in ["/v1", "/v1/responses/", "/v1/chat/completions"] {
            for tail in [
                "",
                "?api-version=2026-09-01&value=%2F/",
                "#fragment?value=/",
            ] {
                let base_url = format!("https://example.com{path}{tail}");
                let responses = Backend::OpenAiResponses(config(&base_url));
                let chat = Backend::OpenAiChat(config(&base_url));
                for (actual, endpoint) in [
                    (responses.url(), "/responses"),
                    (chat.url(), "/chat/completions"),
                    (
                        AuxiliaryOperation::ResponsesCompact.url(&responses),
                        "/responses/compact",
                    ),
                    (
                        AuxiliaryOperation::ResponsesInputTokens.url(&responses),
                        "/responses/input_tokens",
                    ),
                ] {
                    assert_eq!(actual, format!("https://example.com/v1{endpoint}{tail}"));
                }
            }
        }
    }

    fn config_with_retries(base_url: &str, max_retries: u32) -> HttpBackendConfig {
        HttpBackendConfig {
            max_retries,
            ..config(base_url)
        }
    }

    fn forwarding_config(base_url: &str) -> HttpBackendConfig {
        HttpBackendConfig {
            api_key: None,
            forward_auth: true,
            ..config(base_url)
        }
    }

    // A one-model config list: "gpt" served over OpenAI Chat at base_url.
    fn chat_map(base_url: &str) -> Vec<ModelConfig> {
        vec![ModelConfig::new(
            "gpt",
            Backend::OpenAiChat(config(base_url)),
            None,
        )]
    }

    fn responses_map(base_url: &str) -> Vec<ModelConfig> {
        vec![ModelConfig::new(
            "gpt",
            Backend::OpenAiResponses(config(base_url)),
            None,
        )]
    }

    fn chat_map_with_extra_body(
        base_url: &str,
        extra_body: BTreeMap<String, Value>,
    ) -> Vec<ModelConfig> {
        let mut backend = config(base_url);
        backend.extra_body = extra_body;
        vec![ModelConfig::new("gpt", Backend::OpenAiChat(backend), None)]
    }

    fn chat_map_with_omit_body_fields(
        base_url: &str,
        omit_body_fields: BTreeSet<String>,
    ) -> Vec<ModelConfig> {
        let mut backend = config(base_url);
        backend.omit_body_fields = omit_body_fields;
        vec![ModelConfig::new("gpt", Backend::OpenAiChat(backend), None)]
    }

    fn chat_map_with_effort(base_url: &str, effort: &str) -> Vec<ModelConfig> {
        let mut backend = config(base_url);
        backend.reasoning_effort = Some(effort.to_string());
        vec![ModelConfig::new("gpt", Backend::OpenAiChat(backend), None)]
    }

    fn responses_map_with_effort(base_url: &str, effort: &str) -> Vec<ModelConfig> {
        let mut backend = config(base_url);
        backend.reasoning_effort = Some(effort.to_string());
        vec![ModelConfig::new(
            "gpt",
            Backend::OpenAiResponses(backend),
            None,
        )]
    }

    fn anthropic_map(base_url: &str) -> Vec<ModelConfig> {
        vec![ModelConfig::new(
            "claude",
            Backend::Anthropic(config(base_url)),
            None,
        )]
    }

    #[tokio::test]
    async fn model_properties_uses_configured_auth_and_backend_path()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        for (base_path, props_path) in [
            ("/v1", "/props"),
            ("/v1/", "/props"),
            ("/v1/chat/completions", "/props"),
            ("/v1/responses/", "/props"),
            ("/prefix/v1", "/prefix/props"),
            ("/prefix/v1/chat/completions", "/prefix/props"),
            ("/prefix/v1/responses", "/prefix/props"),
            ("/prefix/", "/prefix/props"),
        ] {
            let server = MockServer::start().await;
            Mock::given(method("GET"))
                .and(path(props_path))
                .and(wiremock::matchers::header("authorization", "Bearer secret"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "default_generation_settings": {"n_ctx": 65_536}
                })))
                .expect(1)
                .mount(&server)
                .await;
            let client =
                TranslatingLlmClient::new(&chat_map(&format!("{}{base_path}", server.uri())))?;
            let properties = client
                .get_model_properties(
                    &ModelId::from("gpt"),
                    WireFormat::OpenAiChat,
                    Duration::from_secs(1),
                )
                .await?;
            assert_eq!(properties["default_generation_settings"]["n_ctx"], 65_536);
        }
        Ok(())
    }

    fn chat_map_with_retries(base_url: &str, max_retries: u32) -> Vec<ModelConfig> {
        vec![ModelConfig::new(
            "gpt",
            Backend::OpenAiChat(config_with_retries(base_url, max_retries)),
            None,
        )]
    }

    fn chat_success_response() -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-1",
            "model": "gpt",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "recovered"},
                "finish_reason": "stop"
            }],
            "usage": {}
        }))
    }

    fn truncated_response_server(
        content_type: &str,
        body: &str,
    ) -> std::io::Result<(String, JoinHandle<std::io::Result<()>>)> {
        response_sequence_server(vec![format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len() + 100
        )])
    }

    fn response_sequence_server(
        responses: Vec<String>,
    ) -> std::io::Result<(String, JoinHandle<std::io::Result<()>>)> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?;
        let handle = std::thread::spawn(move || {
            for response in responses {
                let (mut stream, _) = listener.accept()?;
                let mut request = [0_u8; 1024];
                if stream.read(&mut request)? == 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "client closed before sending a request",
                    ));
                }
                stream.write_all(response.as_bytes())?;
            }
            Ok(())
        });
        Ok((format!("http://{address}/v1"), handle))
    }

    fn raw_chat_success_response() -> String {
        let body = r#"{"id":"chatcmpl-1","model":"gpt","choices":[{"index":0,"message":{"role":"assistant","content":"recovered"},"finish_reason":"stop"}],"usage":{}}"#;
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn request_for(model: Option<&str>, stream: bool) -> Request {
        let mut llm_request = text_request(model.map(str::to_string), "hi");
        llm_request.stream = stream;
        Request {
            llm_request,
            raw_request: None,
            metadata: None,
        }
    }

    fn request_with_headers(model: &str, headers: HeaderMap) -> Request {
        let mut request = request_for(Some(model), false);
        request.metadata = Some(Metadata {
            http_headers: Some(headers),
            ..Default::default()
        });
        request
    }

    #[tokio::test]
    async fn transport_errors_drop_the_upstream_url() {
        let error = reqwest::Client::new()
            .post("http://127.0.0.1:1/v1?key=CANARY")
            .send()
            .await
            .expect_err("closed port");

        assert!(!convert_reqwest_error(error).to_string().contains("CANARY"));
    }

    #[tokio::test]
    async fn captured_request_build_failure_remains_a_configuration_error() {
        let client = TranslatingLlmClient::new(&chat_map("://invalid")).unwrap();
        let result =
            crate::with_payload_capture(client.call(request_for(Some("gpt"), false))).await;
        assert!(matches!(result, Err(LlmClientError::Configuration { .. })));
    }

    #[test]
    fn nvidia_anthropic_tools_drop_unsupported_strict_field() {
        let backend = Backend::Anthropic(config("https://inference-api.nvidia.com"));
        assert!(nvidia_inference_api_backend(&backend));
        assert!(!nvidia_inference_api_backend(&Backend::Anthropic(config(
            "https://inference-api.nvidia.com.example.test"
        ))));
        let mut body = json!({"tools": [{"name": "a", "input_schema": {}, "strict": true}]});
        strip_anthropic_tool_strict(&mut body);
        assert!(body["tools"][0].get("strict").is_none());
    }

    #[test]
    fn anthropic_guidance_caching_marks_block_before_temporary_notes() {
        let caller_managed = json!({
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "user", "content": "temporary guidance"}
            ]
        });
        let mut body = caller_managed.clone();
        enable_anthropic_guidance_caching(&mut body, 0);
        assert_eq!(body, caller_managed);

        enable_anthropic_guidance_caching(&mut body, 1);
        assert_eq!(body["cache_control"], caller_managed["cache_control"]);
        assert_eq!(
            body["messages"][0]["content"],
            json!([{
                "type": "text", "text": "hello",
                "cache_control": {"type": "ephemeral", "ttl": "1h"}
            }])
        );
        assert_eq!(body["messages"][1]["content"], "temporary guidance");

        let mut body = json!({
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "user", "content": "temporary guidance"}
            ]
        });

        enable_anthropic_guidance_caching(&mut body, 1);

        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
    }

    // Counts the blocks upstream will see carrying a `cache_control` marker.
    fn cache_control_blocks(value: &Value) -> usize {
        count_cache_control_blocks(value)
    }

    // A body whose four breakpoints are all spent elsewhere: the caller manages
    // its own caching and left the final block unmarked on purpose.
    fn body_at_the_cache_control_limit() -> Value {
        json!({
            "system": [
                {"type": "text", "text": "a", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}}
            ],
            "tools": [
                {"name": "t", "input_schema": {"type": "object"},
                 "cache_control": {"type": "ephemeral"}}
            ],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "old", "cache_control": {"type": "ephemeral"}}
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                {"role": "user", "content": [{"type": "text", "text": "new"}]},
                {"role": "user", "content": [{"type": "text", "text": "temporary guidance"}]}
            ]
        })
    }

    #[test]
    fn anthropic_guidance_caching_abstains_at_the_cache_control_limit() {
        let mut body = body_at_the_cache_control_limit();
        assert_eq!(cache_control_blocks(&body), 4);

        enable_anthropic_guidance_caching(&mut body, 1);

        // Anthropic and Bedrock both reject a fifth marker with HTTP 400, which
        // would fail a request that was valid before it reached us.
        assert_eq!(cache_control_blocks(&body), 4);
        assert!(
            body["messages"][2]["content"][0]
                .get("cache_control")
                .is_none()
        );
    }

    #[test]
    fn anthropic_guidance_caching_still_marks_one_below_the_limit() {
        let mut body = body_at_the_cache_control_limit();
        // Free one breakpoint, so there is room for ours.
        body["system"].as_array_mut().unwrap().pop();
        assert_eq!(cache_control_blocks(&body), 3);

        enable_anthropic_guidance_caching(&mut body, 1);

        assert_eq!(cache_control_blocks(&body), 4);
        assert_eq!(
            body["messages"][2]["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
    }

    #[tokio::test]
    async fn anthropic_prompt_caching_respects_openai_explicit_opt_out()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&anthropic_map(&server.uri()))?;
        let raw = json!({
            "model": "client-facing",
            "prompt_cache_key": "codex-session-1",
            "prompt_cache_options": {"mode": "explicit"},
            "input": "hello"
        });
        // Include a temporary guidance note so both translation and client opt-out checks run.
        let mut request = wire_request(raw, None, WireFormat::OpenAiResponses)?;
        request
            .llm_request
            .messages
            .push(switchyard_protocol::Message::text(
                switchyard_protocol::Role::User,
                "temporary guidance",
            ));
        request.llm_request.temporary_note_count = 1;

        client
            .call_rewrite_model(request, Some(&ModelId::from("claude")))
            .await?;

        let calls = server.received_requests().await.ok_or("missing requests")?;
        let body: Value = serde_json::from_slice(&calls[0].body)?;
        assert_eq!(cache_control_blocks(&body), 0);
        assert_eq!(body["messages"][0]["content"], "hello");
        assert_eq!(body["messages"][1]["content"], "temporary guidance");
        Ok(())
    }

    #[tokio::test]
    async fn openai_gateway_adds_cache_control_for_rewritten_anthropic_model()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_1", "object": "response", "status": "completed",
                "model": "anthropic/claude-sonnet-4.5",
                "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
            })))
            .expect(2)
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&[
            ModelConfig::new(
                "claude",
                Backend::OpenAiResponses(config(&server.uri())),
                None,
            )
            .with_provider_model("anthropic/claude-sonnet-4.5"),
            ModelConfig::new("gpt", Backend::OpenAiResponses(config(&server.uri())), None)
                .with_provider_model("openai/gpt-5.4"),
        ])?;
        for target in ["claude", "gpt"] {
            let req = wire_request(
                json!({"model": "switchyard/route", "input": "hello"}),
                None,
                WireFormat::OpenAiResponses,
            )?;
            client
                .call_rewrite_model(req, Some(&ModelId::from(target)))
                .await?;
        }

        let calls = server.received_requests().await.ok_or("missing requests")?;
        let claude: Value = serde_json::from_slice(&calls[0].body)?;
        let gpt: Value = serde_json::from_slice(&calls[1].body)?;
        assert_eq!(claude["cache_control"], json!({"type": "ephemeral"}));
        assert!(gpt.get("cache_control").is_none());
        Ok(())
    }

    // A request that pins `format` in its metadata, so the client resolves that
    // wire format instead of the model's default backend.
    fn request_with_wire_format(model: &str, format: WireFormat) -> Request {
        let mut request = request_for(Some(model), false);
        request.metadata = Some(Metadata {
            session_id: None,
            agent_id: None,
            task_id: None,
            correlation_id: None,
            extra_metadata: None,
            http_headers: None,
            wire_format: Some(format),
            ..Default::default()
        });
        request
    }

    #[tokio::test]
    async fn missing_model_errors()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let client = TranslatingLlmClient::new(&[])?;
        let Err(error) = client
            .call_rewrite_model(request_for(None, false), None)
            .await
        else {
            panic!("expected an error");
        };
        assert!(matches!(
            error,
            LlmClientError::InvalidRequest { message } if message == "no model given"
        ));
        Ok(())
    }

    #[tokio::test]
    async fn unknown_model_errors()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let client = TranslatingLlmClient::new(&[])?;
        let Err(error) = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await
        else {
            panic!("expected an error");
        };
        assert!(matches!(
            error,
            LlmClientError::Configuration { message }
                if message.contains("gpt")
        ));
        Ok(())
    }

    #[tokio::test]
    async fn unknown_model_format_errors()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        // "gpt" exists but only over OpenAI Chat; the request pins Anthropic.
        let client = TranslatingLlmClient::new(&chat_map("https://example.test/v1"))?;
        let Err(error) = client
            .call_rewrite_model(
                request_with_wire_format("gpt", WireFormat::AnthropicMessages),
                None,
            )
            .await
        else {
            panic!("expected an error");
        };
        assert!(matches!(
            error,
            LlmClientError::Configuration { message }
                if message.contains("gpt")
                    && message.contains(&WireFormat::AnthropicMessages.to_string())
        ));
        Ok(())
    }

    #[test]
    fn backend_for_resolves_configured_format()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let client = TranslatingLlmClient::new(&chat_map("https://example.test/v1"))?;
        // "gpt" is served over OpenAI Chat only; other formats and models miss.
        assert!(
            client
                .backend_for(&ModelId::from("gpt"), WireFormat::OpenAiChat)
                .is_some()
        );
        assert!(
            client
                .backend_for(&ModelId::from("gpt"), WireFormat::AnthropicMessages)
                .is_none()
        );
        assert!(
            client
                .backend_for(&ModelId::from("missing"), WireFormat::OpenAiChat)
                .is_none()
        );
        Ok(())
    }

    #[tokio::test]
    async fn target_name_arg_wins_over_request_model()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let client = TranslatingLlmClient::new(&[])?;
        // Arg "b" is looked up (and reported), not the request's "a".
        let Err(error) = client
            .call_rewrite_model(request_for(Some("a"), false), Some(&ModelId::from("b")))
            .await
        else {
            panic!("expected an error");
        };
        assert!(matches!(
            error,
            LlmClientError::Configuration { message }
                if message.contains("\"b\"")
        ));
        Ok(())
    }

    #[tokio::test]
    async fn buffered_openai_chat_round_trips()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-1",
                "model": "gpt",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hi there"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
            })))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;

        let response = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await?;
        let agg = response.llm_response.into_agg().await?;
        assert_eq!(completion_text(&agg), "Hi there");

        Ok(())
    }

    #[tokio::test]
    async fn invalid_json_is_a_response_translation_error()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let observed_calls = Arc::clone(&calls);
        Mock::given(method("POST"))
            .respond_with(move |_: &wiremock::Request| {
                observed_calls.fetch_add(1, Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_raw("not json", "application/json")
            })
            .mount(&server)
            .await;

        let client =
            TranslatingLlmClient::new(&chat_map_with_retries(&format!("{}/v1", server.uri()), 2))?;
        let Err(error) = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await
        else {
            panic!("expected invalid JSON to fail");
        };

        assert!(matches!(
            error,
            LlmClientError::ResponseTranslation(message)
                if message.contains("invalid upstream JSON")
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[tokio::test]
    async fn response_body_io_failure_is_a_transport_error()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let (base_url, server) = truncated_response_server("application/json", "{}")?;
        let client = TranslatingLlmClient::new(&chat_map(&base_url))?;
        let result = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await;
        server
            .join()
            .map_err(|_| std::io::Error::other("response server thread panicked"))??;

        let Err(error) = result else {
            panic!("expected the truncated response body to fail");
        };
        let LlmClientError::Transport { source } = error else {
            panic!("expected a transport error");
        };
        let Some(source) = source.downcast_ref::<reqwest::Error>() else {
            panic!("expected the reqwest transport source");
        };
        assert!(source.is_decode());
        assert!(
            !std::error::Error::source(&source)
                .is_some_and(|source| source.is::<serde_json::Error>())
        );
        Ok(())
    }

    #[tokio::test]
    async fn response_body_transport_failures_are_retried()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let truncated_responses = [
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
             Content-Length: 102\r\nConnection: close\r\n\r\n{}",
            "HTTP/1.1 401 Unauthorized\r\nContent-Type: text/plain\r\n\
             Content-Length: 100\r\nConnection: close\r\n\r\nbad",
        ];

        for truncated in truncated_responses {
            let (base_url, server) =
                response_sequence_server(vec![truncated.to_string(), raw_chat_success_response()])?;
            let client = TranslatingLlmClient::new(&chat_map_with_retries(&base_url, 1))?;
            let response = client
                .call_rewrite_model(request_for(Some("gpt"), false), None)
                .await?;
            server
                .join()
                .map_err(|_| std::io::Error::other("response server thread panicked"))??;

            assert_eq!(
                completion_text(&response.llm_response.into_agg().await?),
                "recovered"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn pre_first_event_transport_failure_uses_retry_budget()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let truncated = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                         Content-Length: 100\r\nConnection: close\r\n\r\n";
        let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let success = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );

        for second in [success, truncated.to_string()] {
            let is_exhausted = second == truncated;
            let (base_url, server) = response_sequence_server(vec![truncated.to_string(), second])?;
            let client = TranslatingLlmClient::new(&chat_map_with_retries(&base_url, 1))?;
            let result = client
                .call_rewrite_model(request_for(Some("gpt"), true), None)
                .await;
            if is_exhausted {
                assert!(matches!(result, Err(LlmClientError::Transport { .. })));
            } else {
                assert_eq!(
                    completion_text(&result?.llm_response.into_agg().await?),
                    "recovered"
                );
            }
            server
                .join()
                .map_err(|_| std::io::Error::other("response server thread panicked"))??;
        }
        Ok(())
    }

    #[tokio::test]
    async fn streaming_body_io_failure_preserves_transport_error()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n";
        let (base_url, server) = truncated_response_server("text/event-stream", body)?;
        let client = TranslatingLlmClient::new(&chat_map_with_retries(&base_url, 2))?;
        let response = client
            .call_rewrite_model(request_for(Some("gpt"), true), None)
            .await?;
        let result = response.llm_response.into_agg().await;
        server
            .join()
            .map_err(|_| std::io::Error::other("response server thread panicked"))??;

        let Err(error) = result else {
            panic!("expected the truncated stream body to fail");
        };

        assert!(matches!(error, LlmClientError::Transport { .. }));
        Ok(())
    }

    #[tokio::test]
    async fn rewrites_model_to_resolved_upstream_id()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        // Inbound body says "switchyard"; the upstream must receive "gpt".
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(wiremock::matchers::body_partial_json(json!({"model": "gpt"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "1", "model": "gpt",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {}
            })))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;
        // Inbound model differs from the map key / resolved model.
        client
            .call_rewrite_model(
                request_for(Some("switchyard"), false),
                Some(&ModelId::from("gpt")),
            )
            .await?;
        // The body_partial_json matcher asserts the upstream saw model "gpt".
        Ok(())
    }

    /// A configured reasoning effort replaces the caller's value on both OpenAI wire formats,
    /// which `extra_body` (defaults only) cannot do.
    #[tokio::test]
    async fn reasoning_effort_override_replaces_the_callers_effort()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(wiremock::matchers::body_partial_json(json!({
                "model": "gpt",
                "reasoning_effort": "max"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "1",
                "model": "gpt",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {}
            })))
            .mount(&server)
            .await;
        let client = TranslatingLlmClient::new(&chat_map_with_effort(
            &format!("{}/v1", server.uri()),
            "max",
        ))?;
        client
            .call_rewrite_model(
                wire_request(
                    json!({
                        "model": "client-facing",
                        "messages": [{"role": "user", "content": "hi"}],
                        "reasoning_effort": "high"
                    }),
                    None,
                    WireFormat::OpenAiChat,
                )?,
                Some(&ModelId::from("gpt")),
            )
            .await?;

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .and(wiremock::matchers::body_partial_json(json!({
                "model": "gpt",
                "reasoning": {"effort": "max", "summary": "auto"}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_1",
                "object": "response",
                "model": "gpt",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "ok"}]
                }],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
            })))
            .mount(&server)
            .await;
        let client = TranslatingLlmClient::new(&responses_map_with_effort(
            &format!("{}/v1", server.uri()),
            "max",
        ))?;
        client
            .call_rewrite_model(
                wire_request(
                    json!({
                        "model": "client-facing",
                        "input": [{"role": "user", "content": "hi"}],
                        "reasoning": {"effort": "high", "summary": "auto"}
                    }),
                    None,
                    WireFormat::OpenAiResponses,
                )?,
                Some(&ModelId::from("gpt")),
            )
            .await?;
        Ok(())
    }

    #[tokio::test]
    async fn reasoning_effort_map_only_rewrites_matching_effort_for_the_selected_target()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "1", "model": "gpt",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {}
            })))
            .expect(4)
            .mount(&server)
            .await;
        let backend = Backend::OpenAiChat(config(&format!("{}/v1", server.uri())));
        let models = [
            ModelConfig::new("mapped", backend.clone(), None)
                .with_provider_model("gpt")
                .with_reasoning_effort_map(BTreeMap::from([("minimal".into(), "low".into())])),
            ModelConfig::new("unmapped", backend, None).with_provider_model("gpt"),
        ];
        let client = TranslatingLlmClient::new(&models)?;
        let cases = [
            ("mapped", Some("minimal"), Some("low")),
            ("mapped", Some("high"), Some("high")),
            ("mapped", None, None),
            ("unmapped", Some("minimal"), Some("minimal")),
        ];
        for (target, effort, _) in cases {
            let mut body = json!({
                "model": "client-facing",
                "messages": [{"role": "user", "content": "hi"}]
            });
            if let Some(effort) = effort {
                body["reasoning_effort"] = json!(effort);
            }
            client
                .call_rewrite_model(
                    wire_request(body, None, WireFormat::OpenAiChat)?,
                    Some(&ModelId::from(target)),
                )
                .await?;
        }
        let calls = server.received_requests().await.ok_or("missing requests")?;
        for (call, (_, _, expected)) in calls.iter().zip(cases) {
            let body: Value = serde_json::from_slice(&call.body)?;
            assert_eq!(body["model"], "gpt");
            assert_eq!(
                body.get("reasoning_effort"),
                expected.map(Value::from).as_ref()
            );
        }
        Ok(())
    }

    // Covers both a translated request and an Anthropic caller's body sent as is.
    #[tokio::test]
    async fn anthropic_requests_drop_tool_strict_false()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(2)
            .mount(&server)
            .await;
        let client = TranslatingLlmClient::new(&[ModelConfig::new(
            "claude",
            Backend::Anthropic(config(&server.uri())),
            None,
        )])?;
        let schema = json!({"type": "object"});
        let requests = [
            (
                WireFormat::OpenAiChat,
                json!({
                    "model": "client-facing",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [
                        {"type": "function", "function": {"name": "loose", "parameters": schema, "strict": false}},
                        {"type": "function", "function": {"name": "exact", "parameters": schema, "strict": true}}
                    ]
                }),
            ),
            (
                WireFormat::AnthropicMessages,
                json!({
                    "model": "client-facing",
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [
                        {"name": "loose", "input_schema": schema, "strict": false},
                        {"name": "exact", "input_schema": schema, "strict": true}
                    ]
                }),
            ),
        ];
        for (format, request) in requests {
            client
                .call_rewrite_model(
                    wire_request(request, None, format)?,
                    Some(&ModelId::from("claude")),
                )
                .await?;
        }
        for received in server.received_requests().await.unwrap_or_default() {
            let body: Value = serde_json::from_slice(&received.body)?;
            assert!(body["tools"][0].get("strict").is_none(), "{body}");
            assert_eq!(body["tools"][1]["strict"], true, "{body}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn template_rejection_retries_once_without_changing_other_fields()
    -> std::result::Result<(), Box<dyn Error + Sync + Send>> {
        for (message, reject_retry, omit) in [
            (
                "Unrecognized request argument supplied: chat_template_kwargs",
                false,
                false,
            ),
            (
                "Unrecognized request argument supplied: chat_template_kwargs",
                true,
                false,
            ),
            (
                "Invalid temperature for chat_template_kwargs request",
                false,
                false,
            ),
            (
                "Unrecognized request argument supplied: chat_template_kwargs",
                false,
                true,
            ),
        ] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(move |request: &wiremock::Request| {
                    let body: Value = serde_json::from_slice(&request.body).expect("request JSON");
                    if body.get("chat_template_kwargs").is_some() || reject_retry {
                        ResponseTemplate::new(400).set_body_json(json!({"error": {"message": message}}))
                    } else {
                        ResponseTemplate::new(200).set_body_json(json!({
                            "id": "1", "model": "gpt", "choices": [{"index": 0,
                                "message": {"role": "assistant", "content": "yes"}, "finish_reason": "stop"}],
                            "usage": {}
                        }))
                    }
                }).mount(&server).await;
            let fields = if omit {
                BTreeSet::from(["chat_template_kwargs".into()])
            } else {
                BTreeSet::new()
            };
            let client = TranslatingLlmClient::new(&chat_map_with_omit_body_fields(
                &format!("{}/v1", server.uri()),
                fields,
            ))?;
            let raw = json!({"model": "gpt", "messages": [{"role": "user", "content": "judge"}],
                "reasoning_effort": "none", "logprobs": true, "top_logprobs": 8,
                "chat_template_kwargs": {"enable_thinking": false}});
            let result = client
                .call_rewrite_model(
                    wire_request(raw.clone(), None, WireFormat::OpenAiChat)?,
                    Some(&ModelId::from("gpt")),
                )
                .await;
            let rejects_field = message.starts_with("Unrecognized");
            assert_eq!(result.is_ok(), omit || (rejects_field && !reject_retry));
            let calls = server.received_requests().await.ok_or("missing requests")?;
            assert_eq!(calls.len(), if !omit && rejects_field { 2 } else { 1 });
            for (index, call) in calls.iter().enumerate() {
                let mut expected = raw.clone();
                if omit || index > 0 {
                    expected
                        .as_object_mut()
                        .unwrap()
                        .remove("chat_template_kwargs");
                }
                assert_eq!(serde_json::from_slice::<Value>(&call.body)?, expected);
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn template_compatibility_preserves_the_transient_retry_budget()
    -> std::result::Result<(), Box<dyn Error + Sync + Send>> {
        let server = MockServer::start().await;
        let count = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&count);
        Mock::given(method("POST"))
            .respond_with(move |request: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&request.body).expect("request JSON");
                match observed.fetch_add(1, Ordering::SeqCst) {
                    0 => {
                        assert!(body.get("chat_template_kwargs").is_some());
                        ResponseTemplate::new(422).set_body_json(json!({"error": {
                            "code": "unsupported_parameter", "param": "chat_template_kwargs"
                        }}))
                    }
                    1 => {
                        assert!(body.get("chat_template_kwargs").is_none());
                        ResponseTemplate::new(503).insert_header("retry-after", "0")
                    }
                    _ => ResponseTemplate::new(200).set_body_json(json!({
                        "id": "1", "model": "gpt", "choices": [{"index": 0,
                            "message": {"role": "assistant", "content": "yes"}, "finish_reason": "stop"}],
                        "usage": {}
                    })),
                }
            }).mount(&server).await;
        let client =
            TranslatingLlmClient::new(&chat_map_with_retries(&format!("{}/v1", server.uri()), 1))?;
        client
            .call_rewrite_model(
                wire_request(
                    json!({"model": "gpt", "messages": [{"role": "user", "content": "judge"}],
                "chat_template_kwargs": {"enable_thinking": false}}),
                    None,
                    WireFormat::OpenAiChat,
                )?,
                Some(&ModelId::from("gpt")),
            )
            .await?;
        assert_eq!(count.load(Ordering::SeqCst), 3);
        Ok(())
    }

    #[tokio::test]
    async fn preserved_codex_string_input_is_normalized_at_the_client_boundary()
    -> std::result::Result<(), Box<dyn Error + Sync + Send>> {
        for root in ["/backend-api/codex", "/v1"] {
            for input in [
                json!("hello"),
                json!([{"role": "user", "content": "hello"}]),
            ] {
                let server = MockServer::start().await;
                Mock::given(method("POST"))
                    .and(path(format!("{root}/responses")))
                    .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                        "id": "resp_1", "object": "response", "model": "gpt", "status": "completed", "output": [], "usage": {}
                    }))).expect(1).mount(&server).await;
                let client =
                    TranslatingLlmClient::new(&responses_map(&format!("{}{root}", server.uri())))?;
                let raw = json!({"model": "client-name", "input": input,
                    "instructions": "Be brief.", "store": false, "metadata": {"task": "judge"},
                    "custom_field": {"keep": true}});
                client
                    .call_rewrite_model(
                        wire_request(raw.clone(), None, WireFormat::OpenAiResponses)?,
                        Some(&ModelId::from("gpt")),
                    )
                    .await?;
                let mut expected = raw;
                expected["model"] = json!("gpt");
                if root == "/backend-api/codex" && input.is_string() {
                    expected["input"] =
                        json!([{"type": "message", "role": "user", "content": input}]);
                }
                let calls = server.received_requests().await.ok_or("missing requests")?;
                assert_eq!(serde_json::from_slice::<Value>(&calls[0].body)?, expected);
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn token_counting_does_not_send_the_effort_override()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages/count_tokens"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"input_tokens": 3})))
            .expect(1)
            .mount(&server)
            .await;
        let mut backend = config(&server.uri());
        backend.reasoning_effort = Some("max".to_string());
        let client = TranslatingLlmClient::new(&[ModelConfig::new(
            "claude",
            Backend::Anthropic(backend),
            None,
        )])?;
        let llm_request = switchyard_translation::decode_request(
            WireFormat::AnthropicMessages,
            &json!({"model": "claude", "messages": [{"role": "user", "content": "hi"}]}),
        )?;
        let request = Request {
            llm_request,
            raw_request: None,
            metadata: None,
        };
        client
            .call_auxiliary(
                &ModelId::from("claude"),
                request,
                AuxiliaryOperation::AnthropicCountTokens,
            )
            .await?;
        let received = server.received_requests().await.unwrap_or_default();
        let body: Value = serde_json::from_slice(&received[0].body)?;
        assert!(body.get("output_config").is_none(), "{body}");
        Ok(())
    }

    #[tokio::test]
    async fn reasoning_effort_override_sets_anthropic_output_config_effort()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        let format = json!({"type": "json_schema", "schema": {"type": "object"}});
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(wiremock::matchers::body_partial_json(json!({
                "model": "claude",
                "output_config": {"effort": "max", "format": format}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let mut backend = config(&server.uri());
        backend.reasoning_effort = Some("max".to_string());
        let client = TranslatingLlmClient::new(&[ModelConfig::new(
            "claude",
            Backend::Anthropic(backend),
            None,
        )])?;
        client
            .call_rewrite_model(
                wire_request(
                    json!({
                        "model": "client-facing",
                        "max_tokens": 7,
                        "messages": [{"role": "user", "content": "hi"}],
                        "output_config": {"effort": "high", "format": format}
                    }),
                    None,
                    WireFormat::AnthropicMessages,
                )?,
                Some(&ModelId::from("claude")),
            )
            .await?;
        Ok(())
    }

    #[tokio::test]
    async fn extra_body_adds_defaults_without_overriding_the_request()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(wiremock::matchers::body_partial_json(json!({
                "model": "gpt",
                "max_tokens": 7,
                "service_tier": "priority"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "1",
                "model": "gpt",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {}
            })))
            .mount(&server)
            .await;

        let extra_body = BTreeMap::from([
            ("max_tokens".to_string(), json!(999)),
            ("service_tier".to_string(), json!("priority")),
        ]);
        let client = TranslatingLlmClient::new(&chat_map_with_extra_body(
            &format!("{}/v1", server.uri()),
            extra_body,
        ))?;
        let raw = json!({
            "model": "client-facing",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 7
        });

        client
            .call_rewrite_model(
                wire_request(raw, None, WireFormat::OpenAiChat)?,
                Some(&ModelId::from("gpt")),
            )
            .await?;
        Ok(())
    }

    #[tokio::test]
    async fn omit_body_fields_strips_a_field_extra_body_cannot_override()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(|request: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
                body.get("max_tokens").is_none()
            })
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "1",
                "model": "gpt",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"
                }],
                "usage": {}
            })))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&chat_map_with_omit_body_fields(
            &format!("{}/v1", server.uri()),
            BTreeSet::from(["max_tokens".to_string()]),
        ))?;
        let raw = json!({
            "model": "client-facing",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 7
        });

        client
            .call_rewrite_model(
                wire_request(raw, None, WireFormat::OpenAiChat)?,
                Some(&ModelId::from("gpt")),
            )
            .await?;
        Ok(())
    }

    // A weak OpenAI-format tier emits thinking blocks with no signature. Replaying
    // them to Anthropic is rejected (Bedrock reports it as a SigV4 mismatch), so
    // the Anthropic leg must drop them while keeping signed ones.
    #[tokio::test]
    async fn anthropic_requests_drop_unsigned_thinking_blocks()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(|request: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
                let messages = body.get("messages").and_then(Value::as_array).cloned();
                let Some(messages) = messages else {
                    return false;
                };
                // The unsigned block is gone, the signed one survives, and the
                // message whose only block was unsigned is not left with an empty
                // content array.
                let blocks: Vec<&Value> = messages
                    .iter()
                    .filter_map(|message| message.get("content"))
                    .filter_map(Value::as_array)
                    .flatten()
                    .collect();
                let thinking: Vec<&&Value> = blocks
                    .iter()
                    .filter(|block| block.get("type").and_then(Value::as_str) == Some("thinking"))
                    .collect();
                thinking.len() == 1
                    && thinking[0].get("signature").and_then(Value::as_str) == Some("sig-abc")
                    && messages
                        .iter()
                        .all(|message| message.get("content") != Some(&json!([])))
            })
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&anthropic_map(&server.uri()))?;
        let raw = json!({
            "model": "client-facing",
            "max_tokens": 7,
            "messages": [
                {"role": "user", "content": "fix the build"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "weak tier reasoning", "signature": ""}
                ]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "signed reasoning", "signature": "sig-abc"},
                    {"type": "text", "text": "here goes"}
                ]},
                {"role": "user", "content": "continue"}
            ]
        });

        client
            .call_rewrite_model(
                wire_request(raw, None, WireFormat::AnthropicMessages)?,
                Some(&ModelId::from("claude")),
            )
            .await?;
        Ok(())
    }

    #[tokio::test]
    async fn responses_reasoning_policy_preserves_replay_history()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        use crate::ResponsesReasoningPolicy::{Auto, Drop, PreserveEncrypted, PreservePlaintext};
        let summary = json!([{"type": "summary_text", "text": "Check the parser."}]);
        let history = json!([
            {"type": "message", "role": "user", "content": "continue"},
            {"type": "reasoning", "encrypted_content": "opaque", "content": [{"type": "reasoning_text", "text": "private"}]},
            {"type": "reasoning", "id": "rs_stored", "status": "completed", "summary": []},
            // GLM's plaintext forms, as Codex replays them.
            {"type": "reasoning", "id": "rs_glm", "summary": summary, "encrypted_content": null},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Run the tests."}], "encrypted_content": ""},
            {"type": "reasoning"},
            {"type": "function_call", "call_id": "call_1", "name": "shell", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "ok"}
        ]);
        // An explicit policy wins over the target. `Auto` follows the target.
        let cases = [
            (Auto, "openai/gpt-5", PreserveEncrypted),
            (Auto, "nvidia/zai-org/glm-5.3-flash", PreservePlaintext),
            (
                PreserveEncrypted,
                "nvidia/zai-org/glm-5.3-flash",
                PreserveEncrypted,
            ),
            (Drop, "openai/gpt-5", Drop),
        ];
        for store in [Some(true), Some(false), None] {
            for (policy, model, behavior) in cases {
                for has_input_override in [false, true] {
                    let server = MockServer::start().await;
                    Mock::given(method("POST"))
                        .and(path("/v1/responses"))
                        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                            "id": "resp_1", "object": "response", "model": "gpt",
                            "status": "completed", "output": [],
                            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
                        })))
                        .expect(1)
                        .mount(&server)
                        .await;
                    let mut backend = config(&format!("{}/v1", server.uri()));
                    if has_input_override {
                        backend.omit_body_fields.insert("input".to_string());
                        backend
                            .extra_body
                            .insert("input".to_string(), history.clone());
                    }
                    let client = TranslatingLlmClient::new(&[ModelConfig::new(
                        model,
                        Backend::OpenAiResponses(backend),
                        None,
                    )
                    .with_responses_reasoning(policy)])?;
                    let mut request = json!({"model": "switchyard", "input": history});
                    if let Some(store) = store {
                        request["store"] = json!(store);
                    }
                    client
                        .call_rewrite_model(
                            wire_request(request, None, WireFormat::OpenAiResponses)?,
                            Some(&ModelId::from(model)),
                        )
                        .await?;
                    let requests = server.received_requests().await.ok_or("missing requests")?;
                    let body: Value = serde_json::from_slice(&requests[0].body)?;
                    let stored = store != Some(false);
                    let mut expected = vec![history[0].clone()];
                    match behavior {
                        // OpenAI reads its own payload and stored IDs, but rejects plaintext.
                        PreserveEncrypted => {
                            let indexes: &[usize] = if stored { &[1, 2, 3] } else { &[1] };
                            for &index in indexes {
                                let mut item = history[index].clone();
                                item["content"] = json!([]);
                                expected.push(item);
                            }
                        }
                        // Other targets keep plaintext and lose payloads of unknown origin.
                        PreservePlaintext => {
                            let mut item = history[1].clone();
                            item.as_object_mut()
                                .ok_or("object")?
                                .remove("encrypted_content");
                            expected.push(item);
                            if stored {
                                expected.push(history[2].clone());
                            }
                            expected.extend([history[3].clone(), history[4].clone()]);
                        }
                        _ => {}
                    }
                    expected.extend([history[6].clone(), history[7].clone()]);
                    assert_eq!(
                        body["input"],
                        json!(expected),
                        "store={store:?}, policy={policy:?}, model={model}, replace={has_input_override}"
                    );
                }
            }
        }

        Ok(())
    }

    #[tokio::test]
    async fn nvidia_anthropic_requests_strip_strict_from_extra_body()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;

        let mut backend = config(&format!(
            "http://inference-api.nvidia.com:{}",
            server.address().port()
        ));
        backend.extra_body.insert(
            "tools".into(),
            json!([{
                "name": "lookup",
                "input_schema": {"type": "object", "properties": {}},
                "strict": true
            }]),
        );
        let mut client = TranslatingLlmClient::new(&[ModelConfig::new(
            "claude",
            Backend::Anthropic(backend),
            None,
        )])?;
        client.client = reqwest::Client::builder()
            .no_proxy()
            .resolve("inference-api.nvidia.com", *server.address())
            .build()?;
        client
            .call_rewrite_model(
                wire_request(
                    json!({
                        "model": "claude",
                        "max_tokens": 7,
                        "messages": [{"role": "user", "content": "hi"}]
                    }),
                    None,
                    WireFormat::AnthropicMessages,
                )?,
                Some(&ModelId::from("claude")),
            )
            .await?;

        let requests = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests[0].body)?;
        assert_eq!(body["tools"][0]["name"], "lookup");
        assert!(body["tools"][0].get("strict").is_none());
        Ok(())
    }

    // A router can serve earlier turns from an OpenAI target and later turns from
    // an Anthropic one, so the Anthropic leg must drop OpenAI-only fields the
    // caller keeps sending or the upstream rejects the whole request.
    #[tokio::test]
    async fn anthropic_requests_drop_openai_only_fields()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(|request: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
                body.get("context_management").is_none() && body.get("reasoning_effort").is_none()
            })
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&anthropic_map(&server.uri()))?;
        let raw = json!({
            "model": "client-facing",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 7,
            "reasoning_effort": "high",
            "context_management": {
                "edits": [{"type": "clear_thinking_20251015"}]
            }
        });

        client
            .call_rewrite_model(
                wire_request(raw, None, WireFormat::AnthropicMessages)?,
                Some(&ModelId::from("claude")),
            )
            .await?;
        Ok(())
    }

    #[tokio::test]
    async fn streaming_openai_chat_aggregates()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n\
             data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n\
             data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3}}\n\n\
             data: [DONE]\n\n";
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(wiremock::matchers::body_partial_json(json!({
                "stream": true,
                "stream_options": {"include_usage": true}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;

        let response = client
            .call_rewrite_model(request_for(Some("gpt"), true), None)
            .await?;
        assert!(matches!(response.llm_response, LlmResponse::Stream(_)));
        let agg = response.llm_response.into_agg().await?;
        assert_eq!(completion_text(&agg), "Hello world");
        assert_eq!(agg.usage.input_tokens, Some(1));
        assert_eq!(agg.usage.output_tokens, Some(2));
        assert_eq!(agg.usage.total_tokens, Some(3));
        Ok(())
    }

    #[tokio::test]
    async fn streaming_openai_chat_preserves_usage_opt_out()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(wiremock::matchers::body_partial_json(json!({
                "stream": true,
                "stream_options": {"include_usage": false}
            })))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw("data: [DONE]\n\n", "text/event-stream"),
            )
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;
        let raw = json!({
            "model": "client-facing",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": {"include_usage": false}
        });

        let response = client
            .call_rewrite_model(
                wire_request(raw, None, WireFormat::OpenAiChat)?,
                Some(&ModelId::from("gpt")),
            )
            .await?;
        assert!(matches!(response.llm_response, LlmResponse::Stream(_)));
        Ok(())
    }

    #[tokio::test]
    async fn upstream_500_is_upstream_http()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;

        let Err(error) = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await
        else {
            panic!("expected an error");
        };
        assert!(matches!(
            error,
            LlmClientError::UpstreamHttp {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                ..
            }
        ));
        Ok(())
    }

    #[tokio::test]
    async fn retryable_http_failure_recovers_within_budget()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let observed_calls = Arc::clone(&calls);
        Mock::given(method("POST"))
            .respond_with(move |_: &wiremock::Request| {
                if observed_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    ResponseTemplate::new(503)
                        .insert_header("retry-after", "0")
                        .set_body_string("temporarily unavailable")
                } else {
                    chat_success_response()
                }
            })
            .mount(&server)
            .await;

        let client =
            TranslatingLlmClient::new(&chat_map_with_retries(&format!("{}/v1", server.uri()), 1))?;
        let response = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await?;
        let agg = response.llm_response.into_agg().await?;

        assert_eq!(completion_text(&agg), "recovered");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[tokio::test]
    async fn deterministic_http_failure_is_not_retried()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let observed_calls = Arc::clone(&calls);
        Mock::given(method("POST"))
            .respond_with(move |_: &wiremock::Request| {
                observed_calls.fetch_add(1, Ordering::SeqCst);
                ResponseTemplate::new(401).set_body_string("invalid key")
            })
            .mount(&server)
            .await;

        let client =
            TranslatingLlmClient::new(&chat_map_with_retries(&format!("{}/v1", server.uri()), 2))?;
        let Err(error) = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await
        else {
            panic!("expected an upstream error");
        };

        assert!(matches!(
            error,
            LlmClientError::UpstreamHttp {
                status: StatusCode::UNAUTHORIZED,
                body,
                ..
            } if body == "invalid key"
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        Ok(())
    }

    #[tokio::test]
    async fn rate_limit_cooldown_depends_on_shared_credentials()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        for forward_auth in [true, false] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(429).insert_header("retry-after", "0"))
                .expect(if forward_auth { 6 } else { 3 })
                .mount(&server)
                .await;
            let backend = HttpBackendConfig {
                forward_auth,
                failure_cooldown: Duration::from_secs(60),
                ..config_with_retries(&format!("{}/v1", server.uri()), 2)
            };
            let client = TranslatingLlmClient::new(&[ModelConfig::new(
                "gpt",
                Backend::OpenAiChat(backend),
                None,
            )])?;
            for credential in ["Bearer first-user", "Bearer second-user"] {
                let mut headers = http::HeaderMap::new();
                headers.insert("authorization", http::HeaderValue::from_static(credential));
                let result = client
                    .call_rewrite_model(request_with_headers("gpt", headers), None)
                    .await;
                if !forward_auth && credential == "Bearer second-user" {
                    assert!(matches!(
                        result,
                        Err(LlmClientError::TemporarilyUnavailable)
                    ));
                } else {
                    assert!(matches!(
                        result,
                        Err(LlmClientError::UpstreamHttp {
                            status: StatusCode::TOO_MANY_REQUESTS,
                            ..
                        })
                    ));
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn retry_exhaustion_returns_the_final_upstream_error()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let observed_calls = Arc::clone(&calls);
        Mock::given(method("POST"))
            .respond_with(move |_: &wiremock::Request| {
                let attempt = observed_calls.fetch_add(1, Ordering::SeqCst) + 1;
                ResponseTemplate::new(500)
                    .insert_header("retry-after", "0")
                    .set_body_string(format!("attempt {attempt}"))
            })
            .mount(&server)
            .await;

        let client =
            TranslatingLlmClient::new(&chat_map_with_retries(&format!("{}/v1", server.uri()), 2))?;
        let Err(error) = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await
        else {
            panic!("expected retry exhaustion");
        };

        assert!(matches!(
            error,
            LlmClientError::UpstreamHttp {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                body,
                ..
            } if body == "attempt 3"
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        Ok(())
    }

    // The error keeps every header of the last attempt; consumers choose what to forward.
    #[tokio::test]
    async fn upstream_error_carries_headers_from_the_last_attempt()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        // A zero `retry-after` keeps the retry from sleeping.
        let reply = |id: &str| {
            ResponseTemplate::new(429)
                .insert_header("retry-after", "0")
                .insert_header("x-request-id", id)
                .insert_header("set-cookie", "a=b")
        };
        Mock::given(method("POST"))
            .respond_with(reply("first"))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(reply("second"))
            .mount(&server)
            .await;
        let client =
            TranslatingLlmClient::new(&chat_map_with_retries(&format!("{}/v1", server.uri()), 1))?;
        let Err(LlmClientError::UpstreamHttp { headers, .. }) = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await
        else {
            panic!("expected an upstream HTTP error");
        };
        assert_eq!(headers["x-request-id"], "second");
        assert_eq!(headers["retry-after"], "0");
        assert_eq!(headers["set-cookie"], "a=b");
        Ok(())
    }

    #[tokio::test]
    async fn deadline_expires_before_send_or_stream_poll()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                "data: {\"id\":\"test\",\"model\":\"gpt\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
                "text/event-stream",
            ))
            .mount(&server)
            .await;
        for timeout in [Duration::ZERO, Duration::from_millis(200)] {
            let mut backend = config(&server.uri());
            backend.timeout = Some(timeout);
            let client = TranslatingLlmClient::new(&[ModelConfig::new(
                "gpt",
                Backend::OpenAiChat(backend),
                None,
            )])?;
            let result = client
                .call_rewrite_model(request_for(Some("gpt"), true), None)
                .await;
            if timeout.is_zero() {
                assert!(matches!(result, Err(LlmClientError::Timeout { .. })));
                assert!(
                    server
                        .received_requests()
                        .await
                        .expect("recorded requests")
                        .is_empty()
                );
            } else {
                let LlmResponse::Stream(mut chunks) = result?.llm_response else {
                    return Err("expected a streaming response".into());
                };
                tokio::time::sleep(Duration::from_millis(300)).await;
                assert!(matches!(
                    chunks.next().await,
                    Some(Err(LlmClientError::Timeout { .. }))
                ));
                assert!(chunks.next().await.is_none());
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn timeout_is_retried_before_a_response_is_returned()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        let calls = Arc::new(AtomicUsize::new(0));
        let observed_calls = Arc::clone(&calls);
        Mock::given(method("POST"))
            .respond_with(move |_: &wiremock::Request| {
                if observed_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    ResponseTemplate::new(200).set_delay(Duration::from_millis(500))
                } else {
                    chat_success_response()
                }
            })
            .mount(&server)
            .await;

        let mut client =
            TranslatingLlmClient::new(&chat_map_with_retries(&format!("{}/v1", server.uri()), 1))?;
        client.client = reqwest::Client::builder()
            .timeout(Duration::from_millis(100))
            .build()?;
        let response = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await?;

        assert_eq!(
            completion_text(&response.llm_response.into_agg().await?),
            "recovered"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    fn retryable_error_classes_are_explicit() {
        let transport = AttemptFailure {
            error: LlmClientError::Transport {
                source: std::io::Error::other("disconnected").into(),
            },
            status: None,
            retry_after: None,
        };
        assert!(transport.is_retryable());

        for status in [
            StatusCode::REQUEST_TIMEOUT,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::from_u16(599)
                .expect("599 is a syntactically valid HTTP code in the http crate"),
        ] {
            let failure = AttemptFailure {
                error: LlmClientError::UpstreamHttp {
                    status,
                    body: String::new(),
                    headers: Box::default(),
                },
                status: Some(status),
                retry_after: None,
            };
            assert!(failure.is_retryable(), "HTTP {status} should retry");
        }
        for status in [
            StatusCode::BAD_REQUEST,
            StatusCode::UNAUTHORIZED,
            StatusCode::CONFLICT,
            StatusCode::from_u16(600)
                .expect("600 is a syntactically valid HTTP code in the http crate"),
        ] {
            let failure = AttemptFailure {
                error: LlmClientError::UpstreamHttp {
                    status,
                    body: String::new(),
                    headers: Box::default(),
                },
                status: Some(status),
                retry_after: None,
            };
            assert!(!failure.is_retryable(), "HTTP {status} should fail fast");
        }

        let configuration = AttemptFailure {
            error: LlmClientError::Configuration {
                message: "invalid header".to_string(),
            },
            status: None,
            retry_after: None,
        };
        assert!(!configuration.is_retryable());

        let context_window = AttemptFailure {
            error: LlmClientError::ContextWindowExceeded {
                model: ModelId::from("gpt"),
                message: "too long".to_string(),
            },
            status: Some(StatusCode::BAD_REQUEST),
            retry_after: None,
        };
        assert!(!context_window.is_retryable());
    }

    #[test]
    fn retry_after_supports_seconds_and_http_dates() {
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, reqwest::header::HeaderValue::from_static("3"));
        assert_eq!(retry_after_delay(&headers), Some(Duration::from_secs(3)));

        let retry_at = SystemTime::now() + Duration::from_secs(2);
        let value = httpdate::fmt_http_date(retry_at);
        let Ok(value) = reqwest::header::HeaderValue::from_str(&value) else {
            panic!("formatted HTTP date should be a valid header");
        };
        headers.insert(RETRY_AFTER, value);
        let Some(delay) = retry_after_delay(&headers) else {
            panic!("HTTP date should produce a retry delay");
        };
        assert!(delay <= Duration::from_secs(2));
    }

    #[tokio::test]
    async fn routed_llm_client_exposes_timeout_variant()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200).set_delay(std::time::Duration::from_millis(100)),
            )
            .mount(&server)
            .await;

        let mut client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;
        client.client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_millis(10))
            .build()?;

        let Err(error) = client.call(request_for(Some("gpt"), false)).await else {
            panic!("expected a timeout");
        };
        let LlmClientError::Timeout { source } = error else {
            panic!("expected the protocol timeout variant");
        };
        let Some(source) = source.downcast_ref::<reqwest::Error>() else {
            panic!("expected the reqwest timeout source");
        };
        assert!(source.is_timeout());
        Ok(())
    }

    // A connect that never completes sends nothing, like a refused connection.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn connect_timeout_is_a_transport_error()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        // Linux drops SYNs once a listener's accept queue is full, so later
        // connects hang like an upstream behind a dropping firewall.
        let socket = tokio::net::TcpSocket::new_v4()?;
        socket.bind("127.0.0.1:0".parse()?)?;
        let listener = socket.listen(0)?;
        let addr = listener.local_addr()?;
        let _queued: Vec<_> = (0..2)
            .map(|_| {
                std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(100))
            })
            .collect();

        let mut client = TranslatingLlmClient::new(&chat_map(&format!("http://{addr}/v1")))?;
        // Stands in for the OS connect timeout (30 s on Linux via reqwest's default
        // TCP_USER_TIMEOUT); both surface as `is_connect() && is_timeout()`.
        client.client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_millis(100))
            .build()?;

        let Err(error) = client.call(request_for(Some("gpt"), false)).await else {
            panic!("expected the connect to fail");
        };
        let LlmClientError::Transport { source } = error else {
            panic!("expected Transport, got {error:?}");
        };
        let Some(source) = source.downcast_ref::<reqwest::Error>() else {
            panic!("expected the reqwest connect-timeout source");
        };
        assert!(source.is_connect());
        assert!(source.is_timeout());
        Ok(())
    }

    #[tokio::test]
    async fn llama_cpp_context_overflow_400_is_mapped()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {
                    "message": "request (6016 tokens) exceeds the available context size (4096 tokens), try increasing it"
                }
            })))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;

        let Err(error) = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await
        else {
            panic!("expected an error");
        };
        assert!(matches!(
            error,
            LlmClientError::ContextWindowExceeded { model, .. } if model == "gpt"
        ));
        Ok(())
    }

    #[tokio::test]
    async fn content_policy_400_preserves_upstream_error()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        let body = json!({
            "error": {
                "code": "content_policy_violation",
                "message": "request blocked by content policy",
                "type": "invalid_request_error"
            },
            "metadata": {"documentation_section": "context window"}
        });
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(&body))
            .expect(1)
            .mount(&server)
            .await;
        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;
        let Err(error) = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await
        else {
            panic!("expected a policy denial");
        };
        let LlmClientError::UpstreamHttp {
            status,
            body: actual,
            ..
        } = error
        else {
            panic!("expected the upstream HTTP error, got {error:?}");
        };
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(serde_json::from_str::<serde_json::Value>(&actual)?, body);
        Ok(())
    }

    #[tokio::test]
    async fn forwards_only_allowlisted_metadata_headers()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(wiremock::matchers::header("x-request-id", "abc"))
            // A forwarded Authorization must NOT override the backend's bearer key.
            .and(wiremock::matchers::header("authorization", "Bearer secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "1", "model": "gpt",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {}
            })))
            .mount(&server)
            .await;

        let mut headers = http::HeaderMap::new();
        headers.insert("x-request-id", http::HeaderValue::from_static("abc"));
        let session_id = http::HeaderValue::from_static("conversation");
        headers.insert("x-session-id", session_id.clone());
        headers.insert(
            "authorization",
            http::HeaderValue::from_static("Bearer client-key"),
        );
        headers.insert(
            "x-goog-api-key",
            http::HeaderValue::from_static("client-google-key"),
        );
        headers.insert(
            "x-custom-internal-secret",
            http::HeaderValue::from_static("client-custom-key"),
        );
        let request = request_with_headers("gpt", headers);

        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;

        // The allowed request id survives and caller authorization cannot replace
        // the backend's credential.
        client.call_rewrite_model(request, None).await?;
        let received = server
            .received_requests()
            .await
            .ok_or("request recording should be enabled")?;
        let received = received.first().ok_or("expected one upstream request")?;
        assert_eq!(received.headers.get("x-session-id"), Some(&session_id));
        assert!(!received.headers.contains_key("x-goog-api-key"));
        assert!(!received.headers.contains_key("x-custom-internal-secret"));
        Ok(())
    }

    #[tokio::test]
    async fn forwards_application_headers_with_forward_auth()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(wiremock::matchers::header(
                "authorization",
                "Bearer client-key",
            ))
            .and(wiremock::matchers::header(
                "x-goog-api-key",
                "client-google-key",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "1", "model": "gpt",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {}
            })))
            .mount(&server)
            .await;

        let mut headers = http::HeaderMap::new();
        headers.insert(
            "authorization",
            http::HeaderValue::from_static("Bearer client-key"),
        );
        headers.insert(
            "x-goog-api-key",
            http::HeaderValue::from_static("client-google-key"),
        );
        headers.append("x-custom", http::HeaderValue::from_static("caller-first"));
        headers.append("x-custom", http::HeaderValue::from_static("caller-second"));
        headers.insert("host", http::HeaderValue::from_static("client.example"));
        headers.insert("content-type", http::HeaderValue::from_static("text/plain"));
        headers.insert("connection", http::HeaderValue::from_static("x-hop-by-hop"));
        headers.insert(
            "x-hop-by-hop",
            http::HeaderValue::from_static("client-only"),
        );
        let request = request_with_headers("gpt", headers);
        let mut backend_config = forwarding_config(&format!("{}/v1", server.uri()));
        backend_config.extra_headers = BTreeMap::from([
            ("X-Custom".into(), "configured".into()),
            ("X-Configured-Only".into(), "static".into()),
        ]);
        let client = TranslatingLlmClient::new(&[ModelConfig::new(
            "gpt",
            Backend::OpenAiChat(backend_config),
            None,
        )])?;

        client.call_rewrite_model(request, None).await?;
        let received = server
            .received_requests()
            .await
            .ok_or("request recording should be enabled")?;
        let received = received.first().ok_or("expected one upstream request")?;
        assert_ne!(received.headers["host"], "client.example");
        assert_eq!(received.headers["content-type"], "application/json");
        assert!(!received.headers.contains_key("connection"));
        assert!(!received.headers.contains_key("x-hop-by-hop"));
        assert_eq!(received.headers.get_all("x-custom").iter().count(), 1);
        assert_eq!(received.headers["x-custom"], "configured");
        assert_eq!(received.headers["x-configured-only"], "static");
        Ok(())
    }

    #[tokio::test]
    async fn forward_auth_preserves_anthropic_headers_and_redacts_errors()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(|request: &wiremock::Request| {
                request
                    .headers
                    .get("anthropic-beta")
                    .and_then(|value| value.to_str().ok())
                    == Some("oauth-2025-04-20")
                    && request.headers.get_all("anthropic-version").iter().count() == 1
                    && request
                        .headers
                        .get("anthropic-version")
                        .and_then(|value| value.to_str().ok())
                        == Some("2023-06-01")
            })
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({
                "error": {"message": "rejected client-google-key"}
            })))
            .mount(&server)
            .await;

        let mut headers = http::HeaderMap::new();
        headers.insert(
            "authorization",
            http::HeaderValue::from_static("Bearer client-key"),
        );
        headers.insert(
            "x-goog-api-key",
            http::HeaderValue::from_static("client-google-key"),
        );
        headers.insert(
            "anthropic-beta",
            http::HeaderValue::from_static("oauth-2025-04-20,prompt-caching-2024-07-31"),
        );
        headers.insert(
            "anthropic-version",
            http::HeaderValue::from_static("caller-version"),
        );
        let backend_config = forwarding_config(&server.uri());
        let client = TranslatingLlmClient::new(&[ModelConfig::new(
            "claude",
            Backend::Anthropic(backend_config),
            None,
        )])?;
        let raw = json!({
            "model": "claude",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hello"}]
        });

        let Err(LlmClientError::UpstreamHttp { body, .. }) = client
            .call_rewrite_model(
                wire_request(raw, Some(headers), WireFormat::AnthropicMessages)?,
                Some(&ModelId::from("claude")),
            )
            .await
        else {
            panic!("expected an upstream HTTP error");
        };
        assert_eq!(body, r#"{"error":{"message":"rejected [REDACTED]"}}"#);
        Ok(())
    }

    // Exercises the `RoutedLlmClient` impl: `call` uses the model already materialized in the
    // request and round-trips a buffered response.
    #[tokio::test]
    async fn routed_llm_client_serves_the_request_model()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-1",
                "model": "gpt",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "routed hi"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
            })))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;
        let response = client.call(request_for(Some("gpt"), false)).await?;
        let agg = response.llm_response.into_agg().await?;
        assert_eq!(completion_text(&agg), "routed hi");
        Ok(())
    }

    // A Codex namespace is folded into the upstream tool name.
    #[tokio::test]
    async fn chat_backend_folds_codex_mcp_namespace_into_the_tool_name()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(wiremock::matchers::body_partial_json(json!({
                "tools": [{
                    "type": "function",
                    "function": {"name": "mcp__open_websearch__search"}
                }]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chatcmpl-1",
                "model": "gpt",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "mcp__open_websearch__search",
                                "arguments": "{\"q\":\"rust\"}"
                            }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            })))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;
        let raw = json!({
            "model": "client-facing",
            "input": "Search for Rust.",
            "tools": [{
                "type": "namespace",
                "name": "mcp__open_websearch",
                "tools": [{
                    "type": "function",
                    "name": "search",
                    "description": "Search the web",
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
                }]
            }]
        });

        let response = client
            .call_rewrite_model(
                wire_request(raw, None, WireFormat::OpenAiResponses)?,
                Some(&ModelId::from("gpt")),
            )
            .await?;
        let agg = response.llm_response.into_agg().await?;

        assert_tool_call_name(&agg, "mcp__open_websearch__search");
        Ok(())
    }

    #[tokio::test]
    async fn openai_responses_backend_flattens_codex_namespaces_before_upstream()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_1",
                "model": "gpt",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "output": [{
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "mcp__open_websearch__search",
                    "arguments": "{\"q\":\"rust\"}"
                }],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
            })))
            .mount(&server)
            .await;

        let client = TranslatingLlmClient::new(&responses_map(&format!("{}/v1", server.uri())))?;
        let parameters = json!({"type": "object", "properties": {"q": {"type": "string"}}});
        let raw = json!({
            "model": "client-facing",
            "input": [{
                "type": "function_call",
                "call_id": "call_0",
                "name": "search",
                "namespace": "mcp__open_websearch",
                "arguments": "{}"
            }],
            "tool_choice": {
                "type": "function",
                "name": "search",
                "namespace": "mcp__open_websearch"
            },
            "tools": [{
                "type": "namespace",
                "name": "mcp__open_websearch",
                "tools": [{
                    "type": "function",
                    "name": "search",
                    "parameters": parameters.clone()
                }]
            }]
        });

        let response = client
            .call_rewrite_model(
                wire_request(raw, None, WireFormat::OpenAiResponses)?,
                Some(&ModelId::from("gpt")),
            )
            .await?;
        let agg = response.llm_response.into_agg().await?;

        let received = server
            .received_requests()
            .await
            .ok_or("request recording should be enabled")?;
        let request_body: Value = serde_json::from_slice(&received[0].body)?;
        assert_eq!(request_body["model"], "gpt");
        assert_eq!(
            request_body["tools"],
            json!([{
                "type": "function",
                "name": "mcp__open_websearch__search",
                "description": "",
                "parameters": parameters
            }])
        );
        assert_eq!(
            request_body["tool_choice"],
            json!({"type": "function", "name": "mcp__open_websearch__search"})
        );
        assert_eq!(
            request_body["input"][0]["name"],
            "mcp__open_websearch__search"
        );
        assert!(request_body["input"][0].get("namespace").is_none());
        assert_tool_call_name(&agg, "mcp__open_websearch__search");
        Ok(())
    }

    // A stage route can answer early steps of a Codex turn from Claude and a later step from
    // GPT, and Codex replays Claude's reasoning items on every step. OpenAI returns 400 for two
    // kinds: items with an ID but no `encrypted_content` when the request sets `store: false`,
    // and items whose `encrypted_content` holds Anthropic thinking that Switchyard packed for
    // the client. The Responses leg must drop both and keep GPT's own encrypted reasoning.
    // A non-OpenAI target instead keeps the plaintext and drops both payloads.
    #[tokio::test]
    async fn openai_responses_backend_drops_reasoning_the_provider_cannot_read()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_1",
                "model": "gpt",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok"}]
                }],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
            })))
            .mount(&server)
            .await;

        let mut claude_reasoning = json!({
            "type": "reasoning",
            "id": "rs_b99feb9a-763d-4f7f-b6b2-2c0199b47ded",
            "summary": [{"type": "summary_text", "text": "Read the files first."}],
            "encrypted_content": null
        });
        // Build the item the way Switchyard does when it returns a Claude reply to a Responses
        // client, so the test follows any change to that format.
        let claude_reply = switchyard_translation::TranslationEngine::default()
            .translate_response(
                WireFormat::AnthropicMessages,
                WireFormat::OpenAiResponses,
                &json!({
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude",
                    "content": [
                        {"type": "thinking", "thinking": "Plan the edit.", "signature": "sig-abc"},
                        {"type": "text", "text": "ok"}
                    ],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                }),
                &switchyard_translation::TranslationPolicy::default(),
            )?
            .body;
        let switchyard_reasoning = claude_reply["output"]
            .as_array()
            .and_then(|output| output.iter().find(|item| item["type"] == "reasoning"))
            .cloned()
            .ok_or("translated Claude reply should contain a reasoning item")?;
        assert!(switchyard_translation::is_anthropic_thinking_envelope(
            switchyard_reasoning["encrypted_content"]
                .as_str()
                .unwrap_or_default()
        ));
        let mut gpt_reasoning = json!({
            "type": "reasoning",
            "id": "rs_gpt",
            "summary": [],
            "encrypted_content": "opaque-encrypted-reasoning"
        });
        let mut empty_reasoning =
            json!({"type": "reasoning", "id": "rs_empty", "summary": [], "encrypted_content": ""});
        let user = json!({"type": "message", "role": "user", "content": "fix the build"});
        let call = json!({"type": "function_call", "call_id": "call_1", "name": "exec", "arguments": "{}"});
        let output = json!({"type": "function_call_output", "call_id": "call_1", "output": "ok"});
        let input = json!([
            user,
            claude_reasoning,
            switchyard_reasoning,
            call,
            output,
            gpt_reasoning,
            empty_reasoning
        ]);

        let models = ["openai/gpt-5", "nvidia/zai-org/glm-5.3-flash"].map(|model| {
            ModelConfig::new(
                model,
                Backend::OpenAiResponses(config(&format!("{}/v1", server.uri()))),
                None,
            )
        });
        let client = TranslatingLlmClient::new(&models)?;
        for model in ["openai/gpt-5", "nvidia/zai-org/glm-5.3-flash"] {
            for store in [json!(false), json!(true)] {
                let raw = json!({"model": "client-facing", "store": store, "input": input.clone()});
                client
                    .call_rewrite_model(
                        wire_request(raw, None, WireFormat::OpenAiResponses)?,
                        Some(&ModelId::from(model)),
                    )
                    .await?;
            }
        }

        let received = server
            .received_requests()
            .await
            .ok_or("request recording should be enabled")?;
        let sent: Vec<Value> = received
            .iter()
            .map(|request| serde_json::from_slice::<Value>(&request.body))
            .collect::<std::result::Result<_, _>>()?;
        assert_eq!(sent.len(), 4);
        for request in &sent {
            assert!(
                request["input"]
                    .as_array()
                    .ok_or("expected input array")?
                    .iter()
                    .all(|item| !item["encrypted_content"]
                        .as_str()
                        .is_some_and(switchyard_translation::is_anthropic_thinking_envelope)),
                "provider cannot read translated Anthropic reasoning"
            );
        }

        // GLM keeps the plaintext beside the Anthropic envelope and drops GPT's payload.
        let mut switchyard_plaintext = switchyard_reasoning.clone();
        switchyard_plaintext
            .as_object_mut()
            .ok_or("object")?
            .remove("encrypted_content");
        assert_eq!(
            sent[2]["input"],
            json!([user, claude_reasoning, switchyard_plaintext, call, output])
        );
        assert_eq!(
            sent[3]["input"],
            json!([
                user,
                claude_reasoning,
                switchyard_plaintext,
                call,
                output,
                empty_reasoning
            ])
        );

        for item in [
            &mut claude_reasoning,
            &mut gpt_reasoning,
            &mut empty_reasoning,
        ] {
            item["content"] = json!([]);
        }
        // With `store: false`, only GPT's own encrypted reasoning survives.
        assert_eq!(sent[0]["input"], json!([user, call, output, gpt_reasoning]));
        // With `store: true`, IDs can refer to stored reasoning, but OpenAI still cannot
        // decrypt the Switchyard item.
        assert_eq!(
            sent[1]["input"],
            json!([
                user,
                claude_reasoning,
                call,
                output,
                gpt_reasoning,
                empty_reasoning
            ])
        );
        Ok(())
    }

    // Allowed caller headers reach the upstream.
    #[tokio::test]
    async fn call_rewrite_model_forwards_caller_headers()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(wiremock::matchers::header("x-request-id", "abc"))
            .and(|req: &wiremock::Request| !req.headers.contains_key("x-session-id"))
            // A forwarded authorization must NOT override the backend's bearer key.
            .and(wiremock::matchers::header("authorization", "Bearer secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "1", "model": "gpt",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {}
            })))
            .mount(&server)
            .await;

        let mut headers = http::HeaderMap::new();
        headers.insert("x-request-id", http::HeaderValue::from_static("abc"));
        headers.insert("x-session-id", http::HeaderValue::from_static("local"));
        headers.insert("connection", http::HeaderValue::from_static("X-Session-Id"));
        headers.insert(
            "authorization",
            http::HeaderValue::from_static("Bearer client-key"),
        );

        let client = TranslatingLlmClient::new(&chat_map(&format!("{}/v1", server.uri())))?;
        let raw = json!({"model": "gpt", "messages": [{"role": "user", "content": "hi"}]});
        // The allowed request id survives and caller authorization cannot replace
        // the backend's credential.
        client
            .call_rewrite_model(
                wire_request(raw, Some(headers), WireFormat::OpenAiChat)?,
                Some(&ModelId::from("gpt")),
            )
            .await?;
        Ok(())
    }
    #[tokio::test]
    async fn bad_media_does_not_retry_or_cool_down_the_backend()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        use switchyard_protocol::{ContentBlock, ImageSource};
        for retries in [0, 2] {
            let server = MockServer::start().await;
            let calls = Arc::new(AtomicUsize::new(0));
            let seen = calls.clone();
            Mock::given(method("POST"))
                .respond_with(move |request: &wiremock::Request| {
                    seen.fetch_add(1, Ordering::SeqCst);
                    if String::from_utf8_lossy(&request.body).contains("image_url") {
                        ResponseTemplate::new(500).set_body_json(json!({"error": {
                            "message": "cannot make GET request to image URL", "type": "server_error"
                        }}))
                    } else { chat_success_response() }
                }).mount(&server).await;
            let backend = HttpBackendConfig {
                failure_cooldown: Duration::from_secs(60),
                ..config_with_retries(&format!("{}/v1", server.uri()), retries)
            };
            let client = TranslatingLlmClient::new(&[ModelConfig::new(
                "gpt",
                Backend::OpenAiChat(backend),
                None,
            )])?;
            let mut broken = request_for(Some("gpt"), false);
            broken.llm_request.messages[0]
                .content
                .push(ContentBlock::Image {
                    source: ImageSource::Url {
                        url: "https://example.invalid/missing.png".into(),
                        detail: None,
                    },
                });
            assert!(matches!(
                client.call_rewrite_model(broken, None).await,
                Err(LlmClientError::UpstreamHttp {
                    status: StatusCode::INTERNAL_SERVER_ERROR,
                    ..
                })
            ));
            let response = client
                .call_rewrite_model(request_for(Some("gpt"), false), None)
                .await?;
            assert_eq!(
                completion_text(&response.llm_response.into_agg().await?),
                "recovered"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 2);
        }
        Ok(())
    }

    #[tokio::test]
    async fn forward_auth_short_headers_preserve_context_overflow_and_json_structure()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {
                    "code": "context_length_exceeded",
                    "message": "Limit 30000 exceeded for Bearer synthetic-caller-4971",
                },
                "retryable": true,
            })))
            .mount(&server)
            .await;

        let mut backend = config_with_retries(&format!("{}/v1", server.uri()), 0);
        backend.forward_auth = true;
        let client = TranslatingLlmClient::new(&[ModelConfig::new(
            "gpt",
            Backend::OpenAiChat(backend),
            None,
        )])?;

        let mut headers = http::HeaderMap::new();
        headers.insert(
            "authorization",
            http::HeaderValue::from_static("Bearer synthetic-caller-4971"),
        );
        headers.insert(
            "x-custom-hint",
            http::HeaderValue::from_static("context_length_exceeded"),
        );
        headers.insert("x-flag", http::HeaderValue::from_static("true"));
        headers.insert(
            "x-stainless-retry-count",
            http::HeaderValue::from_static("0"),
        );

        let raw = json!({
            "model": "gpt",
            "messages": [{"role": "user", "content": "hello"}],
        });
        let err = client
            .call_rewrite_model(
                wire_request(raw, Some(headers), WireFormat::OpenAiChat)?,
                Some(&ModelId::from("gpt")),
            )
            .await
            .err()
            .expect("expected context window overflow");

        let LlmClientError::ContextWindowExceeded { message, .. } = err else {
            panic!("expected ContextWindowExceeded, got {err:?}");
        };
        assert!(!message.contains("synthetic-caller-4971"), "{message}");
        let parsed: Value = serde_json::from_str(&message)?;
        assert_eq!(parsed["retryable"], Value::Bool(true));
        assert!(
            parsed["error"]["message"]
                .as_str()
                .is_some_and(|text| text.contains("Limit 30000")),
            "short retry-count header must not corrupt digits: {message}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn flat_backend_error_envelope_triggers_template_option_retry()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(move |request: &wiremock::Request| {
                let body: Value = serde_json::from_slice(&request.body).expect("request JSON");
                if body.get("chat_template_kwargs").is_some() {
                    ResponseTemplate::new(400).set_body_json(json!({
                        "object": "error",
                        "code": 400,
                        "param": "chat_template_kwargs",
                        "message": "Unknown parameter: chat_template_kwargs",
                        "type": "BadRequestError",
                    }))
                } else {
                    chat_success_response()
                }
            })
            .mount(&server)
            .await;

        let mut backend = config_with_retries(&format!("{}/v1", server.uri()), 0);
        backend.forward_auth = true;
        let client = TranslatingLlmClient::new(&[ModelConfig::new(
            "gpt",
            Backend::OpenAiChat(backend),
            None,
        )])?;
        let mut headers = http::HeaderMap::new();
        headers.insert(
            "x-client-hint",
            http::HeaderValue::from_static("chat_template_kwargs"),
        );
        let raw = json!({
            "model": "gpt",
            "messages": [{"role": "user", "content": "Say Ready."}],
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let response = client
            .call_rewrite_model(
                wire_request(raw, Some(headers), WireFormat::OpenAiChat)?,
                Some(&ModelId::from("gpt")),
            )
            .await?;
        assert_eq!(
            completion_text(&response.llm_response.into_agg().await?),
            "recovered"
        );
        let calls = server.received_requests().await.ok_or("missing requests")?;
        assert_eq!(calls.len(), 2);
        let second_body: Value = serde_json::from_slice(&calls[1].body)?;
        assert!(second_body.get("chat_template_kwargs").is_none());
        Ok(())
    }

    #[test]
    fn redaction_preserves_distinct_error_fields_and_masks_matching_numbers()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let mut headers = http::HeaderMap::new();
        headers.insert("x-k1", http::HeaderValue::from_static("message"));
        headers.insert("x-k2", http::HeaderValue::from_static("type"));
        headers.insert("x-pin", http::HeaderValue::from_static("84920411"));
        headers.insert(
            "authorization",
            http::HeaderValue::from_static("Bearer sk-live-SUPER-SECRET-999"),
        );
        let meta = Metadata {
            http_headers: Some(headers),
            ..Metadata::default()
        };
        let raw_json = json!({
            "error": {
                "[REDACTED]": "existing-marker",
                "message": "Incorrect API key provided: sk-live-SUPER-SECRET-999.",
                "type": "invalid_request_error",
                "echoed_pin": 84920411,
                "code": 400,
            }
        })
        .to_string();
        let scrubbed: Value =
            serde_json::from_str(&redact_forwarded_headers(raw_json, Some(&meta), true))?;
        let obj = scrubbed["error"]
            .as_object()
            .ok_or("missing error object")?;
        assert_eq!(obj.get("[REDACTED]"), Some(&json!("existing-marker")));
        assert_eq!(
            obj.get("message"),
            Some(&json!("Incorrect API key provided: [REDACTED]."))
        );
        assert_eq!(obj.get("type"), Some(&json!("invalid_request_error")));
        assert_eq!(obj.get("echoed_pin"), Some(&json!("[REDACTED]")));
        assert_eq!(obj.get("code"), Some(&json!(400)));
        Ok(())
    }

    #[tokio::test]
    async fn policy_denial_survives_redaction_for_downstream_checks()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {
                    "code": "content_policy_violation",
                    "message": "request blocked by content policy for context window input",
                }
            })))
            .mount(&server)
            .await;
        let mut backend = config_with_retries(&format!("{}/v1", server.uri()), 0);
        backend.forward_auth = true;
        let client = TranslatingLlmClient::new(&[ModelConfig::new(
            "gpt",
            Backend::OpenAiChat(backend),
            None,
        )])?;
        let mut headers = http::HeaderMap::new();
        headers.insert("x-note", http::HeaderValue::from_static("context window"));
        headers.insert("x-tag", http::HeaderValue::from_static("policy"));
        headers.insert("x-field", http::HeaderValue::from_static("error"));
        let err = client
            .call_rewrite_model(
                wire_request(
                    json!({"model": "gpt", "messages": [{"role": "user", "content": "hi"}]}),
                    Some(headers),
                    WireFormat::OpenAiChat,
                )?,
                Some(&ModelId::from("gpt")),
            )
            .await
            .err()
            .expect("policy denial must fail");
        let LlmClientError::UpstreamHttp { status, body, .. } = err else {
            panic!("expected UpstreamHttp, got {err:?}");
        };
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let parsed: Value = serde_json::from_str(&body)?;
        assert_eq!(parsed["error"]["code"], json!("content_policy_violation"));
        Ok(())
    }

    #[tokio::test]
    async fn attachment_rejection_skips_retry_and_cooldown_when_redacted()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        let seen = Arc::new(AtomicUsize::new(0));
        let seen_clone = Arc::clone(&seen);
        Mock::given(method("POST"))
            .respond_with(move |_req: &wiremock::Request| {
                if seen_clone.fetch_add(1, Ordering::SeqCst) == 0 {
                    ResponseTemplate::new(500).set_body_json(json!({
                        "error": {
                            "message": "invalid image payload",
                            "type": "server_error",
                        }
                    }))
                } else {
                    chat_success_response()
                }
            })
            .mount(&server)
            .await;
        let backend = HttpBackendConfig {
            forward_auth: true,
            failure_cooldown: Duration::from_secs(60),
            ..config_with_retries(&format!("{}/v1", server.uri()), 2)
        };
        let client = TranslatingLlmClient::new(&[ModelConfig::new(
            "gpt",
            Backend::OpenAiChat(backend),
            None,
        )])?;
        let mut headers = http::HeaderMap::new();
        headers.insert("x-echo", http::HeaderValue::from_static("image"));
        let err = client
            .call_rewrite_model(
                wire_request(
                    json!({"model": "gpt", "messages": [{"role": "user", "content": "check"}]}),
                    Some(headers),
                    WireFormat::OpenAiChat,
                )?,
                Some(&ModelId::from("gpt")),
            )
            .await
            .err()
            .expect("attachment rejection must fail without retry");
        assert!(matches!(
            err,
            LlmClientError::UpstreamHttp {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                ..
            }
        ));
        assert_eq!(seen.load(Ordering::SeqCst), 1);

        let healthy = client
            .call_rewrite_model(request_for(Some("gpt"), false), None)
            .await?;
        assert_eq!(
            completion_text(&healthy.llm_response.into_agg().await?),
            "recovered"
        );
        Ok(())
    }

    #[test]
    fn credential_named_headers_under_telemetry_prefixes_are_redacted() {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            "x-nemo-relay-token",
            http::HeaderValue::from_static("relay-secret-42"),
        );
        headers.insert(
            "x-switchyard-api-key",
            http::HeaderValue::from_static("sy-key-99"),
        );
        headers.insert(
            "x-nemo-relay-session-id",
            http::HeaderValue::from_static("sess-12345"),
        );
        headers.insert(
            "x-stainless-timeout",
            http::HeaderValue::from_static("30000"),
        );
        headers.insert("x-pin", http::HeaderValue::from_static("123"));
        let metadata = Metadata {
            http_headers: Some(headers),
            ..Default::default()
        };
        let body = json!({
            "error": {
                "message": "bad upstream auth relay-secret-42 / sy-key-99 / pin 123 on sess-12345 within 30000ms (limit 123000)",
                "retryable": true
            }
        })
        .to_string();
        let scrubbed = redact_forwarded_headers(body, Some(&metadata), true);
        assert!(!scrubbed.contains("relay-secret-42"));
        assert!(!scrubbed.contains("sy-key-99"));
        assert!(!scrubbed.contains("pin 123"));
        assert!(scrubbed.contains("sess-12345"));
        assert!(scrubbed.contains("30000ms"));
        assert!(scrubbed.contains("123000"));
        assert!(scrubbed.contains("\"retryable\":true"));

        let mut edge_headers = http::HeaderMap::new();
        edge_headers.insert(
            "x-api-key",
            http::HeaderValue::from_static("sk-live-SECRET123"),
        );
        edge_headers.insert(
            "x-pin",
            http::HeaderValue::from_static("123456789012345678901234"),
        );
        let edge_meta = Metadata {
            http_headers: Some(edge_headers),
            ..Default::default()
        };
        let surrogate_json =
            r#"{"error":{"message":"bad key \u0073k-live-SECRET123","raw":"\uD800"}}"#.to_string();
        let scrubbed_surrogate = redact_forwarded_headers(surrogate_json, Some(&edge_meta), true);
        assert!(!scrubbed_surrogate.contains("k-live-SECRET123"));

        let big_pin_json = r#"{"error":{"pin":123456789012345678901234}}"#.to_string();
        let scrubbed_pin = redact_forwarded_headers(big_pin_json, Some(&edge_meta), true);
        assert!(!scrubbed_pin.contains("1234567890123456"));

        let lossless_count_json =
            r#"{"message":"sk-live-SECRET123","count":18446744073709551617}"#.to_string();
        let scrubbed_count = redact_forwarded_headers(lossless_count_json, Some(&edge_meta), true);
        assert_eq!(
            scrubbed_count,
            r#"{"message":"[REDACTED]","count":18446744073709551617}"#
        );

        let flat_policy = LlmClientError::UpstreamHttp {
            status: StatusCode::BAD_REQUEST,
            body: r#"{"error":"Unknown parameter: chat_template_kwargs","code":"content_policy_violation","message":"Unknown parameter: chat_template_kwargs / invalid image"}"#.to_string(),
            headers: Box::default(),
        };
        assert!(flat_policy.is_content_policy_violation());
        assert!(!rejects_template_options(&flat_policy));
        assert!(!flat_policy.is_attachment_rejection());

        let policy_500 = LlmClientError::UpstreamHttp {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            body:
                r#"{"code":"content_policy_violation","message":"invalid image denied by policy"}"#
                    .to_string(),
            headers: Box::default(),
        };
        assert!(!is_transient_failure(&policy_500, None, false));

        let mut lit_headers = http::HeaderMap::new();
        lit_headers.insert("x-api-key", http::HeaderValue::from_static("true"));
        lit_headers.insert("x-secret", http::HeaderValue::from_static("null"));
        lit_headers.insert("x-flag", http::HeaderValue::from_static("false"));
        let lit_meta = Metadata {
            http_headers: Some(lit_headers),
            ..Default::default()
        };
        let lit_json =
            r#"{"error":{"echo_key":true,"echo_secret":null,"keep_flag":false,"code":"content_policy_violation"}}"#
                .to_string();
        let scrubbed_lit: Value =
            serde_json::from_str(&redact_forwarded_headers(lit_json, Some(&lit_meta), true))
                .expect("valid JSON");
        assert_eq!(scrubbed_lit["error"]["echo_key"], "[REDACTED]");
        assert_eq!(scrubbed_lit["error"]["echo_secret"], "[REDACTED]");
        assert_eq!(scrubbed_lit["error"]["keep_flag"], false);
        assert_eq!(scrubbed_lit["error"]["code"], "content_policy_violation");

        let mut dup_err_headers = http::HeaderMap::new();
        dup_err_headers.insert("x-hint", http::HeaderValue::from_static("error"));
        let dup_err_meta = Metadata {
            http_headers: Some(dup_err_headers),
            ..Default::default()
        };
        let overwritten_err_json =
            r#"{"error":{"code":"other"},"error":"denied","code":"content_policy_violation"}"#
                .to_string();
        let scrubbed_overwritten = LlmClientError::UpstreamHttp {
            status: StatusCode::BAD_REQUEST,
            body: redact_forwarded_headers(overwritten_err_json, Some(&dup_err_meta), true),
            headers: Box::default(),
        };
        assert!(scrubbed_overwritten.is_content_policy_violation());
    }

    #[tokio::test]
    async fn first_event_responses_policy_denial_returns_scrubbed_prestream_error()
    -> std::result::Result<(), Box<dyn Error + Sync + Send + 'static>> {
        let server = MockServer::start().await;
        let sse_body = concat!(
            "event: response.failed\n",
            "data: {\"type\":\"response.failed\",\"response\":{\"id\":\"sk-live-SECRET123\",\"conversation\":\"sk-live-SECRET123\",\"error\":{\"code\":\"content_policy_violation\",\"message\":\"Request blocked by safety policy for sk-live-SECRET123\"}}}\n\n",
        );
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_raw(sse_body, "text/event-stream"),
            )
            .mount(&server)
            .await;

        let mut backend = config_with_retries(&format!("{}/v1", server.uri()), 1);
        backend.forward_auth = true;
        let client = TranslatingLlmClient::new(&[ModelConfig::new(
            "gpt",
            Backend::OpenAiResponses(backend),
            None,
        )])?;
        let mut headers = http::HeaderMap::new();
        headers.insert(
            "x-api-key",
            http::HeaderValue::from_static("sk-live-SECRET123"),
        );
        headers.insert("x-hint", http::HeaderValue::from_static("error"));
        let err = client
            .call_rewrite_model(
                wire_request(
                    json!({"model": "gpt", "input": "hi", "stream": true}),
                    Some(headers),
                    WireFormat::OpenAiResponses,
                )?,
                Some(&ModelId::from("gpt")),
            )
            .await
            .err()
            .expect("first-event policy denial must fail before returning stream");
        assert!(err.is_content_policy_violation());
        let LlmClientError::UpstreamHttp { status, body, .. } = &err else {
            panic!("expected pre-stream UpstreamHttp, got {err:?}");
        };
        assert_eq!(*status, StatusCode::BAD_REQUEST);
        assert!(!body.contains("sk-live-SECRET123"));

        let mut plain_headers = http::HeaderMap::new();
        plain_headers.insert(
            "x-api-key",
            http::HeaderValue::from_static("sk-live-SECRET123"),
        );
        plain_headers.insert("x-key2", http::HeaderValue::from_static("error"));
        let plain_meta = Metadata {
            http_headers: Some(plain_headers),
            ..Metadata::default()
        };
        let plain_body = redact_forwarded_headers(
            r#"Rejected sk-live-SECRET123 for parameter "model""#.into(),
            Some(&plain_meta),
            true,
        );
        assert_eq!(plain_body, r#"Rejected [REDACTED] for parameter "model""#);
        let broken_json = redact_forwarded_headers(
            r#"{ bad sk-live-SECRET123 for "model": "gpt" }"#.into(),
            Some(&plain_meta),
            true,
        );
        assert!(!broken_json.contains("sk-live-SECRET123"));
        let escaped_key_policy = redact_forwarded_headers(
            r#"{"err\u006fr":{"code":"content_policy_violation","message":"denied sk-live-SECRET123"}}"#.into(),
            Some(&plain_meta),
            true,
        );
        assert!(!escaped_key_policy.contains("sk-live-SECRET123"));
        let escaped_err = LlmClientError::UpstreamHttp {
            status: StatusCode::BAD_REQUEST,
            body: escaped_key_policy,
            headers: Box::default(),
        };
        assert!(escaped_err.is_content_policy_violation());

        let mut tricky_headers = http::HeaderMap::new();
        tricky_headers.insert("x-access", http::HeaderValue::from_static("s3cr3t42"));
        tricky_headers.insert("x-auth", http::HeaderValue::from_static("Bearer \""));
        tricky_headers.insert("x-pin", http::HeaderValue::from_static("Bearer 1234"));
        tricky_headers.insert("x-exp-pin", http::HeaderValue::from_static("123e4"));
        let tricky_meta = Metadata {
            http_headers: Some(tricky_headers),
            ..Metadata::default()
        };
        let tricky_body = redact_forwarded_headers(
            r#"{"error":{"code":"content_policy_violation","message":"Denied for s3cr3t42.","param":12345,"echoed_pin":1234,"exp_pin":123e4,"other_exp":123e45}}"#.to_string(),
            Some(&tricky_meta),
            true,
        );
        assert!(!tricky_body.contains("s3cr3t42"), "{tricky_body}");
        assert!(!tricky_body.contains(":123e4,"), "{tricky_body}");
        assert!(tricky_body.contains("123e45"), "{tricky_body}");
        let tricky_parsed: Value = serde_json::from_str(&tricky_body)?;
        assert_eq!(tricky_parsed["error"]["param"], json!(12345));
        assert_eq!(tricky_parsed["error"]["echoed_pin"], json!("[REDACTED]"));
        assert_eq!(tricky_parsed["error"]["exp_pin"], json!("[REDACTED]"));
        assert!(
            LlmClientError::UpstreamHttp {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                body: tricky_body,
                headers: Box::default(),
            }
            .is_content_policy_violation()
        );

        let midstream_evt = LlmResponseStreamEvent::preserved(
            WireFormat::OpenAiResponses,
            json!({
                "type": "response.failed",
                "sequence_number": 2,
                "response": {
                    "id": "resp_1",
                    "status": "failed",
                    "output": [],
                    "metadata": {"leak": "s3cr3t42"},
                    "error": {
                        "code": "content_policy_violation",
                        "message": "blocked s3cr3t42",
                    }
                }
            }),
            vec![LlmResponseChunk::StreamError {
                message: "blocked s3cr3t42".to_string(),
            }],
        );
        let scrubbed_evt = scrub_stream_error_event(midstream_evt, Some(&tricky_meta));
        assert!(scrubbed_evt.is_content_policy_violation());
        let raw_pres = scrubbed_evt
            .preservation()
            .ok_or("missing preserved event")?
            .raw();
        assert_eq!(raw_pres["type"], json!("response.failed"));
        assert_eq!(raw_pres["sequence_number"], json!(2));
        assert_eq!(raw_pres["response"]["id"], json!("resp_1"));
        assert_eq!(raw_pres["response"]["status"], json!("failed"));
        assert_eq!(raw_pres["response"]["output"], json!([]));
        assert_eq!(
            raw_pres["response"]["metadata"]["leak"],
            json!("[REDACTED]")
        );
        assert_eq!(
            raw_pres["response"]["error"]["code"],
            json!("content_policy_violation")
        );
        assert_eq!(
            raw_pres["response"]["error"]["message"],
            json!("blocked [REDACTED]")
        );

        let non_policy_server = MockServer::start().await;
        let sse_body = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"sequence_number\":1,\"response\":{\"id\":\"resp_np\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
            "event: response.failed\n",
            "data: {\"type\":\"response.failed\",\"sequence_number\":2,\"response\":{\"id\":\"resp_np\",\"status\":\"failed\",\"output\":[],\"error\":{\"code\":\"rate_limit_exceeded\",\"message\":\"quota hit for s3cr3t42\"}}}\n\n",
        );
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse_body),
            )
            .mount(&non_policy_server)
            .await;
        let mut np_backend = config_with_retries(&format!("{}/v1", non_policy_server.uri()), 0);
        np_backend.forward_auth = true;
        let np_client = TranslatingLlmClient::new(&[ModelConfig::new(
            "gpt",
            Backend::OpenAiResponses(np_backend),
            None,
        )])?;
        let mut np_headers = http::HeaderMap::new();
        np_headers.insert("x-access", http::HeaderValue::from_static("s3cr3t42"));
        let np_resp = np_client
            .call_rewrite_model(
                wire_request(
                    json!({"model": "gpt", "input": "hi", "stream": true}),
                    Some(np_headers),
                    WireFormat::OpenAiResponses,
                )?,
                Some(&ModelId::from("gpt")),
            )
            .await?;
        let LlmResponse::Stream(np_stream) = np_resp.llm_response else {
            panic!("expected stream response");
        };
        let np_items: Vec<_> = np_stream.collect().await;
        let last_evt = np_items
            .into_iter()
            .collect::<std::result::Result<Vec<_>, _>>()?
            .pop()
            .ok_or("missing final event")?;
        let last_pres = last_evt
            .preservation()
            .ok_or("missing preserved non-policy response.failed")?
            .raw();
        assert_eq!(last_pres["type"], json!("response.failed"));
        assert_eq!(last_pres["sequence_number"], json!(2));
        assert_eq!(last_pres["response"]["id"], json!("resp_np"));
        assert_eq!(
            last_pres["response"]["error"]["code"],
            json!("rate_limit_exceeded")
        );
        assert_eq!(
            last_pres["response"]["error"]["message"],
            json!("quota hit for [REDACTED]")
        );
        Ok(())
    }
}
