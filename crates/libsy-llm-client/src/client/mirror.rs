// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use futures_util::TryStreamExt;
use switchyard_libsy::LibsyError;
use tokio::sync::Semaphore;
use tracing::instrument::WithSubscriber;
use tracing_opentelemetry::OpenTelemetrySpanExt;

use super::*;
use crate::{observability, run::model_call_span};

const MAX_IN_FLIGHT: usize = 8;
const DEADLINE: Duration = Duration::from_secs(45);

/// A route-local Responses client that mirrors eligible completions to another target.
/// The response and errors from the primary client are returned as usual.
pub struct MirroringClient {
    primary: Arc<TranslatingLlmClient>,
    mirror: Arc<TranslatingLlmClient>,
    target: ModelId,
    slots: Arc<Semaphore>,
}

impl MirroringClient {
    pub fn new(
        primary: Arc<TranslatingLlmClient>,
        mirror: Arc<TranslatingLlmClient>,
        target: ModelId,
    ) -> Self {
        Self {
            primary,
            mirror,
            target,
            slots: Arc::new(Semaphore::new(MAX_IN_FLIGHT)),
        }
    }

    pub(super) fn dispatch(
        &self,
        format: WireFormat,
        request: LlmRequest,
        primary_body: Arc<Value>,
        streaming: bool,
    ) {
        let primary = Span::current();
        // There is no local queue: an unavailable slot never delays the primary.
        if format != WireFormat::OpenAiResponses {
            primary.set_attribute("switchyard.mirror.outcome", "unsupported_format");
            return;
        }
        if primary_body["model"].as_str() != request.model.as_deref() {
            primary.set_attribute("switchyard.mirror.outcome", "model_override");
            return;
        }
        let Ok(slot) = Arc::clone(&self.slots).try_acquire_owned() else {
            primary.set_attribute("switchyard.mirror.outcome", "overloaded");
            return;
        };
        let mirror = Arc::clone(&self.mirror);
        let target = self.target.clone();
        let redact_json = trace_content_redactor();
        let attempt = tracing::info_span!(
            target: "libsy",
            parent: None,
            "switchyard.mirror",
            selected_target = %target,
            openinference.span.kind = "CHAIN",
            outcome = tracing::field::Empty,
        );
        // Keep the primary's trace context without holding its span open during mirror I/O.
        let _ = attempt.set_parent(primary.context());
        primary.set_attribute("switchyard.mirror.outcome", "admitted");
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
                attempt.record("outcome", outcome);
                attempt.set_attribute("switchyard.mirror.outcome", outcome);
            }
            .with_current_subscriber(),
        );
    }
}

#[async_trait]
impl RoutedLlmClient for MirroringClient {
    fn provider_model<'a>(&'a self, target: &'a ModelId) -> &'a ModelId {
        self.primary.provider_model(target)
    }

    async fn call(&self, request: Request) -> Result<Response> {
        let span = Span::current();
        span.set_attribute("switchyard.call_role", "primary");
        span.set_attribute("switchyard.mirror.outcome", "primary_not_sent");
        self.primary
            .call_completion(request, None, Some(self))
            .await
    }
}

async fn run_mirror(
    client: &TranslatingLlmClient,
    target: &ModelId,
    mut request: LlmRequest,
    primary_body: &Value,
    streaming: bool,
    redact_json: Option<TraceContentRedactor>,
) -> &'static str {
    if let Some(reason) = skip_reason(primary_body) {
        return reason;
    }
    let format = WireFormat::OpenAiResponses;
    let Some(backend) = client.backend_for(target, format) else {
        return "unsupported_format";
    };
    if backend.is_forwarding_auth() {
        return "requires_caller_auth";
    }
    let provider_model = client.provider_model(target);
    let endpoint = UpstreamEndpoint::Completion(None);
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
            record_trace_json(&span, "input.value", &body, redact_json);
        }
        // The mirror uses its configured transport only, without inbound headers or credentials.
        let result = client
            .send_with_retries(&url, backend, &body, None, target, streaming)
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
            let mut completed = false;
            loop {
                match stream.try_next().await {
                    Ok(Some(event)) => {
                        for chunk in event.normalized() {
                            match chunk {
                                LlmResponseChunk::MessageStop { .. } => completed = true,
                                LlmResponseChunk::DecodeError { .. }
                                | LlmResponseChunk::StreamError { .. } => return "error",
                                _ => {}
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(LlmClientError::Timeout { .. }) => return "timeout",
                    Err(_) => return "error",
                }
            }
            if !completed {
                return "incomplete_stream";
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
    if !(choice.is_null()
        || matches!(choice.as_str(), Some("auto" | "none" | "required"))
        || matches!(choice["type"].as_str(), Some("function" | "custom")))
    {
        return Some("provider_tools");
    }
    None
}

fn references_provider_item(item: &Value) -> bool {
    let self_contained = match item["type"].as_str() {
        None => item["role"].is_string(),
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
