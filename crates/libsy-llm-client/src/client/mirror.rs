// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::OnceLock;

use futures_util::TryStreamExt;
use switchyard_libsy::LibsyError;
use tokio::sync::Semaphore;
use tracing::instrument::WithSubscriber;
use tracing_opentelemetry::OpenTelemetrySpanExt;

use super::*;
use crate::{observability, run::model_call_span};

const MAX_IN_FLIGHT: usize = 8;
const DEADLINE: Duration = Duration::from_secs(45);

/// A route-local Responses client that mirrors eligible completions to other targets.
/// The response and errors from the primary client are returned as usual.
pub struct MirroringClient {
    primary: Arc<TranslatingLlmClient>,
    mirrors: Vec<(ModelId, Arc<TranslatingLlmClient>)>,
    slots: Arc<Semaphore>,
}

impl MirroringClient {
    pub fn new(
        primary: Arc<TranslatingLlmClient>,
        mirror: Arc<TranslatingLlmClient>,
        target: ModelId,
    ) -> Self {
        Self::with_targets(primary, vec![(target, mirror)])
    }

    /// Mirror to each target with one shared, route-local concurrency limit.
    pub fn with_targets(
        primary: Arc<TranslatingLlmClient>,
        mirrors: Vec<(ModelId, Arc<TranslatingLlmClient>)>,
    ) -> Self {
        Self {
            primary,
            mirrors,
            slots: Arc::new(Semaphore::new(MAX_IN_FLIGHT)),
        }
    }

    fn dispatch(
        &self,
        format: WireFormat,
        request: LlmRequest,
        primary_body: Arc<Value>,
        streaming: bool,
    ) -> &'static str {
        let primary = Span::current();
        if self.mirrors.is_empty() {
            return "disabled";
        }
        let skip = if format != WireFormat::OpenAiResponses {
            Some("unsupported_format")
        } else if primary_body["model"].as_str() != request.model.as_deref() {
            Some("model_override")
        } else {
            skip_reason(&primary_body)
        };
        let context = primary.context();
        let request = Arc::new(request);
        let redact_json = trace_content_redactor();
        let mut admitted = 0;
        for (target, mirror) in &self.mirrors {
            let attempt = tracing::info_span!(
                target: "libsy",
                parent: None,
                "switchyard.mirror",
                selected_target = %target,
                gen_ai.request.model = %mirror.provider_model(target),
                openinference.span.kind = "CHAIN",
                outcome = tracing::field::Empty,
            );
            // Preserve the trace link without holding the primary span open during mirror I/O.
            let _ = attempt.set_parent(context.clone());
            if let Some(reason) = skip {
                record_outcome(&attempt, reason);
                continue;
            }
            // No queue: an unavailable slot never delays the primary or other targets.
            let Ok(slot) = Arc::clone(&self.slots).try_acquire_owned() else {
                record_outcome(&attempt, "overloaded");
                continue;
            };
            admitted += 1;
            let mirror = Arc::clone(mirror);
            let target = target.clone();
            let request = Arc::clone(&request);
            let primary_body = Arc::clone(&primary_body);
            let redact_json = redact_json.clone();
            let deadline = tokio::time::Instant::now() + DEADLINE;
            tokio::spawn(
                async move {
                    let _slot = slot;
                    let outcome = tokio::time::timeout_at(
                        deadline,
                        run_mirror(
                            &mirror,
                            &target,
                            request,
                            &primary_body,
                            streaming,
                            redact_json,
                        )
                        .instrument(attempt.clone()),
                    )
                    .await
                    .unwrap_or("timeout");
                    record_outcome(&attempt, outcome);
                }
                .with_current_subscriber(),
            );
        }
        skip.unwrap_or(match admitted {
            0 => "overloaded",
            count if count == self.mirrors.len() => "admitted",
            _ => "partially_admitted",
        })
    }
}

fn record_outcome(attempt: &Span, outcome: &'static str) {
    attempt.record("outcome", outcome);
    attempt.set_attribute("switchyard.mirror.outcome", outcome);
}

#[async_trait]
impl RoutedLlmClient for MirroringClient {
    fn provider_model<'a>(&'a self, target: &'a ModelId) -> &'a ModelId {
        self.primary.provider_model(target)
    }

    async fn call(&self, request: Request) -> Result<Response> {
        let span = Span::current();
        span.set_attribute("switchyard.call_role", "primary");
        // OTel appends attributes, so record the aggregate only once, even on cancellation.
        let dispatch = PrimaryDispatch {
            client: self,
            span,
            outcome: OnceLock::new(),
        };
        self.primary
            .call_completion(request, None, Some(&dispatch))
            .await
    }
}

pub(super) struct PrimaryDispatch<'a> {
    client: &'a MirroringClient,
    span: Span,
    outcome: OnceLock<&'static str>,
}

impl PrimaryDispatch<'_> {
    pub(super) fn send(
        &self,
        format: WireFormat,
        request: LlmRequest,
        primary_body: Arc<Value>,
        streaming: bool,
    ) {
        self.outcome.get_or_init(|| {
            self.client
                .dispatch(format, request, primary_body, streaming)
        });
    }
}

impl Drop for PrimaryDispatch<'_> {
    fn drop(&mut self) {
        self.span.set_attribute(
            "switchyard.mirror.outcome",
            self.outcome.get().copied().unwrap_or("primary_not_sent"),
        );
    }
}

async fn run_mirror(
    client: &TranslatingLlmClient,
    target: &ModelId,
    request: Arc<LlmRequest>,
    primary_body: &Value,
    streaming: bool,
    redact_json: Option<TraceContentRedactor>,
) -> &'static str {
    let format = WireFormat::OpenAiResponses;
    let Some(backend) = client.backend_for(target, format) else {
        return "unsupported_format";
    };
    if backend.is_forwarding_auth() {
        return "requires_caller_auth";
    }
    let provider_model = client.provider_model(target);
    let endpoint = UpstreamEndpoint::Mirror;
    let mut request = Arc::unwrap_or_clone(request);
    request.model = Some(provider_model.to_string());
    let Ok(body) = client
        .prepare_body(backend, format, &request, target, endpoint)
        .await
    else {
        return "request_preparation_failed";
    };
    if !matches_except_model(primary_body, &body) {
        return "different_request_body";
    }
    if body["model"] == primary_body["model"]
        || body["model"].as_str() != Some(provider_model.as_str())
    {
        return "model_override";
    }
    let Ok(url) = endpoint.url(backend, provider_model, streaming) else {
        return "invalid_endpoint";
    };

    let span = model_call_span(
        Span::current().id(),
        "passthrough",
        target,
        provider_model,
        "mirror",
        0,
        1,
    );
    span.set_attribute("switchyard.call_role", "mirror");
    async {
        let span = Span::current();
        observability::record_gen_ai_request(&span, &request);
        record_gen_ai_request(&url, provider_model, streaming);
        if let Some(redact_json) = &redact_json {
            record_trace_input(&span, &body, redact_json);
        }
        // The mirror uses its configured transport only, without inbound headers or credentials.
        let result = TranslatingLlmClient::send_with_retries(
            &client.no_redirect_client,
            &url,
            backend,
            &body,
            None,
            target,
            streaming,
        )
        .await
        .and_then(|response| decode_completion(response, backend, format, None, redact_json));
        let failure = if matches!(result, Err(LlmClientError::Timeout { .. })) {
            "timeout"
        } else {
            "error"
        };
        let result = result.map_err(|source| LibsyError::client_call(target.clone(), source));
        let Ok(response) = observability::observe_client_call(result) else {
            return failure;
        };
        if let LlmResponse::Stream(mut stream) = response.llm_response {
            loop {
                match stream.try_next().await {
                    Ok(Some(event)) => {
                        if event.normalized().iter().any(is_stream_error) {
                            return "error";
                        }
                        // A native terminal event ends the attempt, even if generation was incomplete.
                        if responses_stream_terminal(&event).is_some() {
                            return "ok";
                        }
                    }
                    Ok(None) => return "incomplete_stream",
                    Err(LlmClientError::Timeout { .. }) => return "timeout",
                    Err(_) => return "error",
                }
            }
        }
        "ok"
    }
    .instrument(span)
    .await
}

fn matches_except_model(primary: &Value, mirror: &Value) -> bool {
    match (primary.as_object(), mirror.as_object()) {
        (Some(primary), Some(mirror)) => {
            primary.len() == mirror.len()
                && primary.get("model").is_some_and(Value::is_string)
                && mirror.get("model").is_some_and(Value::is_string)
                && primary
                    .iter()
                    .all(|(key, value)| key == "model" || mirror.get(key) == Some(value))
        }
        _ => false,
    }
}

fn skip_reason(body: &Value) -> Option<&'static str> {
    let references_provider_state = !body["previous_response_id"].is_null()
        || !body["conversation"].is_null()
        || body["background"] == true
        || !body["prompt"].is_null();
    if references_provider_state
        || body["input"]
            .as_array()
            .is_some_and(|items| items.iter().any(references_provider_item))
    {
        return Some("provider_state");
    }
    if !body["tools"].is_null()
        && !body["tools"].as_array().is_some_and(|tools| {
            tools
                .iter()
                .all(|tool| matches!(tool["type"].as_str(), Some("function" | "custom")))
        })
    {
        return Some("provider_tools");
    }
    let choice = &body["tool_choice"];
    if choice["type"] == "allowed_tools" {
        let mut definitions = std::collections::HashSet::new();
        if let Some(tools) = body["tools"].as_array() {
            definitions.extend(tools.iter().filter_map(client_tool_key));
        }
        if let Some(items) = body["input"].as_array() {
            for item in items {
                if item["type"] == "additional_tools"
                    && let Some(tools) = item["tools"].as_array()
                {
                    definitions.extend(tools.iter().filter_map(client_tool_key));
                }
            }
        }
        let local_choices = choice["tools"].as_array().is_some_and(|tools| {
            !tools.is_empty()
                && tools
                    .iter()
                    .all(|tool| client_tool_key(tool).is_some_and(|key| definitions.contains(&key)))
        });
        return (!local_choices || !matches!(choice["mode"].as_str(), Some("auto" | "required")))
            .then_some("provider_tools");
    }
    if !(choice.is_null()
        || matches!(choice.as_str(), Some("auto" | "none" | "required"))
        || matches!(choice["type"].as_str(), Some("function" | "custom")))
    {
        return Some("provider_tools");
    }
    None
}

fn client_tool_key(tool: &Value) -> Option<(&str, &str)> {
    let kind = tool["type"].as_str()?;
    let name = tool["name"].as_str()?;
    (matches!(kind, "function" | "custom") && !name.is_empty()).then_some((kind, name))
}

fn references_provider_item(item: &Value) -> bool {
    let self_contained = match item["type"].as_str() {
        None => item["role"].is_string(),
        Some("additional_tools") => {
            item["id"].is_null()
                && item["tools"]
                    .as_array()
                    .is_some_and(|tools| tools.iter().all(|tool| client_tool_key(tool).is_some()))
        }
        Some(
            "message"
            | "function_call"
            | "function_call_output"
            | "custom_tool_call"
            | "custom_tool_call_output",
        ) => true,
        Some("reasoning") => {
            // A summary can accompany a stored reasoning ID without making it portable.
            let has_parts = |value: &Value| value.as_array().is_some_and(|parts| !parts.is_empty());
            item["encrypted_content"].is_null()
                && (has_parts(&item["content"])
                    || (item["id"].is_null() && has_parts(&item["summary"])))
        }
        _ => false,
    };
    !self_contained
        || [&item["content"], &item["output"]]
            .into_iter()
            .any(|value| {
                value
                    .as_array()
                    .is_some_and(|parts| parts.iter().any(|part| !part["file_id"].is_null()))
            })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::tests::{config, request_for};
    use wiremock::matchers::path;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn mirrors_only_self_contained_tool_choices() {
        let tools = serde_json::json!([{"type":"function", "name":"lookup"}]);
        let choice = serde_json::json!({"type":"allowed_tools", "mode":"auto", "tools":tools});
        let mut body = serde_json::json!({"tools":tools, "tool_choice":choice});
        assert_eq!(skip_reason(&body), None);
        body["tools"] = Value::Null;
        body["input"] =
            serde_json::json!([{"type":"additional_tools", "role":"developer", "tools":tools}]);
        assert_eq!(skip_reason(&body), None);
        body["tool_choice"]["tools"][0]["name"] = Value::from("undefined");
        assert_eq!(skip_reason(&body), Some("provider_tools"));
        body["tool_choice"] = Value::Null;
        body["input"][0]["tools"][0]["type"] = Value::from("web_search");
        assert!(skip_reason(&body).is_some());
    }

    #[cfg(feature = "media")]
    #[tokio::test]
    async fn mirror_and_primary_prepare_images_with_independent_capacity() -> Result<()> {
        let server = MockServer::start().await;
        let backend = Backend::OpenAiResponses(config(&server.uri()));
        let media = MediaConfig {
            image_max_edge: Some(1),
            timeout_ms: 1000,
            ..Default::default()
        };
        let client = TranslatingLlmClient::new(&[
            ModelConfig::new("primary", backend.clone(), None).with_media(media.clone()),
            ModelConfig::new("mirror", backend.clone(), None).with_media(media),
            ModelConfig::new("passthrough", backend, None).with_media(MediaConfig::default()),
        ])?;
        let body = json!({"model":"primary", "input":[{"role":"user", "content":[{
            "type":"input_image", "image_url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAADklEQVR4nGMQVDJ2AWEABVkBVcCCHroAAAAASUVORK5CYII="
        }]}]});
        Mock::given(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id":"resp_test", "object":"response", "status":"completed", "model":"served", "output":[]
            })))
            .expect(3)
            .mount(&server)
            .await;
        let format = WireFormat::OpenAiResponses;
        let request = switchyard_translation::decode_request(format, &body).unwrap();
        let mirror_permit = client.mirror_media_slots.try_acquire().unwrap();
        client
            .call(Request {
                llm_request: request.clone(),
                ..Default::default()
            })
            .await?;
        drop(mirror_permit);
        let sent = server.received_requests().await.unwrap();
        let primary_body: Value = serde_json::from_slice(&sent[0].body).unwrap();
        assert_ne!(primary_body["input"], body["input"]);
        let _primary_permits = client.media_slots.try_acquire_many(2).unwrap();
        let request = Arc::new(request);
        assert_eq!(
            run_mirror(
                &client,
                &ModelId::from("mirror"),
                Arc::clone(&request),
                &primary_body,
                false,
                None,
            )
            .await,
            "ok"
        );
        let _mirror_permit = client.mirror_media_slots.try_acquire().unwrap();
        let mut passthrough_body = primary_body;
        passthrough_body["input"] = body["input"].clone();
        assert_eq!(
            run_mirror(
                &client,
                &ModelId::from("passthrough"),
                request,
                &passthrough_body,
                false,
                None,
            )
            .await,
            "ok"
        );
        Ok(())
    }

    #[tokio::test]
    async fn provider_state_skips_before_mirror_admission() -> Result<()> {
        let backend = Backend::OpenAiResponses(config("http://localhost"));
        let transport = Arc::new(TranslatingLlmClient::new(&[ModelConfig::new(
            "mirror", backend, None,
        )])?);
        let client = MirroringClient::new(transport.clone(), transport, "mirror".into());
        let body = json!({"model":"primary", "previous_response_id":"resp_previous"});
        let outcome = client.dispatch(
            WireFormat::OpenAiResponses,
            request_for(Some("primary"), false).llm_request,
            Arc::new(body),
            false,
        );
        assert_eq!(outcome, "provider_state");
        assert_eq!(client.slots.available_permits(), MAX_IN_FLIGHT);
        Ok(())
    }

    #[tokio::test]
    async fn only_primary_follows_redirect() -> Result<()> {
        let server = MockServer::start().await;
        let mut configs = Vec::new();
        for (name, expected_redirects) in [("primary", 1), ("mirror", 0)] {
            let mut backend = config(&format!("{}/{name}", server.uri()));
            backend.api_key = None;
            configs.push(ModelConfig::new(
                name,
                Backend::OpenAiResponses(backend),
                None,
            ));
            Mock::given(path(format!("/{name}/responses")))
                .respond_with(
                    ResponseTemplate::new(307).insert_header("Location", format!("/{name}/next")),
                )
                .expect(1)
                .mount(&server)
                .await;
            Mock::given(path(format!("/{name}/next")))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "id": "resp_test", "object": "response", "status": "completed", "model": name, "output": []
                })))
                .expect(expected_redirects)
                .mount(&server)
                .await;
        }
        let transport = Arc::new(TranslatingLlmClient::new(&configs)?);
        let client = MirroringClient::new(transport.clone(), transport, "mirror".into());
        client.call(request_for(Some("primary"), false)).await?;
        let _slots = tokio::time::timeout(
            Duration::from_secs(3),
            client.slots.acquire_many(MAX_IN_FLIGHT as u32),
        )
        .await
        .expect("mirror finished")
        .unwrap();
        server.verify().await;
        Ok(())
    }
}
