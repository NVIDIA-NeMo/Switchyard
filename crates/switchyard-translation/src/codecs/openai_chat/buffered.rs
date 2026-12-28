// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Buffered codec for OpenAI Chat Completions request and response JSON.

use serde_json::{Map, Value, json};
use switchyard_protocol::MAX_IR_TEMPERATURE;

use super::MAX_TEMPERATURE;
use crate::codecs::common::{
    OPENAI_REQUEST_KEY, apply_anthropic_cache_control_if_target, decode_stop_sequences,
    first_nonempty_string, is_known_role_name, limited_stop_sequences, provider_extensions,
    reasoning_text_from_blocks, reasoning_text_from_details, scale_temperature, text_from_blocks,
};
use crate::codecs::media::{
    ImagePayload, file_payload, file_source_text, image_part, image_payload, image_source_text,
};
use crate::codecs::structured_output::{decode_openai_schema_enforcement, encode_openai_format};
use crate::codecs::{
    DecodedRequest, DecodedResponse, EncodedRequest, EncodedResponse, FormatCodec,
};
use crate::diagnostic::TranslationDiagnostic;
use crate::error::{Result, TranslationError};
use crate::format::{FormatId, WireFormat};
use crate::llm::{
    AggLlmResponse, ContentBlock, FileSource, ImageSource, InstructionBlock, LlmRequest,
    MediaSource, Message, OutputParams, ProviderExtensions, ReasoningParams, ResponseOutput, Role,
    SamplingParams, StopReason, Tool, ToolCall, ToolChoice, ToolDefinition, ToolResult, Usage,
};
use crate::policy::{DeterministicIdPolicy, TranslationPolicy};
use crate::util::{
    capture_request_preservation, capture_response_preservation, embed_preservation,
    exact_preserved_request, exact_preserved_response, json_string, object, push_lossy,
    reject_responses_native_input_item, stable_id, string_value, validate_request_capabilities,
};

/// Format codec for OpenAI Chat Completions payloads.
pub struct OpenAiChatCodec;

impl FormatCodec for OpenAiChatCodec {
    fn format(&self) -> FormatId {
        WireFormat::OpenAiChat.into()
    }

    fn decode_request(&self, body: &Value, policy: &TranslationPolicy) -> Result<DecodedRequest> {
        let body = object(body, "$")?;
        if let Some(n) = body.get("n") {
            let n = n.as_u64().ok_or_else(|| TranslationError::InvalidValue {
                path: "$.n".to_string(),
                message: "expected a non-negative integer".to_string(),
            })?;
            if n > 1 {
                return Err(TranslationError::InvalidValue {
                    path: "$.n".to_string(),
                    message: "multiple OpenAI Chat choices are not supported; set `n` to 1"
                        .to_string(),
                });
            }
        }
        let mut diagnostics = Vec::new();
        let mut request = LlmRequest {
            model: body
                .get("model")
                .and_then(Value::as_str)
                .filter(|model| !model.is_empty())
                .map(ToOwned::to_owned),
            stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
            sampling: SamplingParams {
                temperature: body
                    .get("temperature")
                    .and_then(Value::as_f64)
                    .map(|value| scale_temperature(value, MAX_TEMPERATURE, MAX_IR_TEMPERATURE)),
                top_p: body.get("top_p").and_then(Value::as_f64),
                top_k: None,
            },
            output: OutputParams {
                stop_sequences: body.get("stop").and_then(decode_stop_sequences),
                max_output_tokens: body
                    .get("max_completion_tokens")
                    .or_else(|| body.get("max_tokens"))
                    .and_then(Value::as_u64),
                response_format: body.get("response_format").cloned(),
                is_schema_enforced: decode_openai_schema_enforcement(body.get("response_format")),
            },
            reasoning: ReasoningParams {
                effort: body
                    .get("reasoning_effort")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        body.get("reasoning")
                            .and_then(|reasoning| reasoning.get("effort"))
                            .and_then(Value::as_str)
                    })
                    .map(ToOwned::to_owned),
                raw: None,
            },
            preservation: capture_request_preservation(
                WireFormat::OpenAiChat,
                &Value::Object(body.clone()),
                policy,
            ),
            ..LlmRequest::default()
        };

        if let Some(messages) = body.get("messages") {
            let messages = messages
                .as_array()
                .ok_or_else(|| TranslationError::InvalidType {
                    path: "$.messages".to_string(),
                    expected: "array",
                })?;
            let mut generated_id = 0;
            for (index, message) in messages.iter().enumerate() {
                let Some(message) = message.as_object() else {
                    push_lossy(
                        &mut diagnostics,
                        policy,
                        format!("OpenAI message at index {index} is not an object"),
                    )?;
                    continue;
                };
                let role = role_from_openai(
                    message.get("role").and_then(Value::as_str),
                    &format!("$.messages[{index}].role"),
                )?;
                let mut content = decode_openai_content(
                    message.get("content").unwrap_or(&Value::Null),
                    WireFormat::OpenAiChat,
                    &mut diagnostics,
                    policy,
                    format!("$.messages[{index}].content"),
                )?;
                prepend_openai_reasoning_blocks(&mut content, message);
                if role == Role::Assistant
                    && let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array)
                {
                    if is_empty_text_only(&content) {
                        content.clear();
                    }
                    for tool_call in tool_calls {
                        generated_id += 1;
                        if let Some(call) =
                            decode_openai_tool_call(tool_call, generated_id, policy)?
                        {
                            content.push(ContentBlock::ToolCall(call));
                        }
                    }
                }
                if role == Role::Tool {
                    let tool_call_id = message
                        .get("tool_call_id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    request.messages.push(Message::new(
                        Role::User,
                        vec![ContentBlock::ToolResult(ToolResult {
                            tool_call_id,
                            content,
                            is_error: message.get("is_error").and_then(Value::as_bool),
                        })],
                    ));
                    continue;
                }
                // Leading system and developer messages are top-level instructions.
                // Later ones stay in place as messages.
                if matches!(role, Role::System | Role::Developer) && request.messages.is_empty() {
                    request
                        .instructions
                        .push(InstructionBlock { role, content });
                } else {
                    request.messages.push(Message::new(role, content));
                }
            }
        }

        request.tools = decode_openai_tools(body.get("tools"), &mut diagnostics, policy)?
            .into_iter()
            .map(Tool::from)
            .collect();
        request.tool_choice = body.get("tool_choice").map(decode_openai_tool_choice);
        request.extensions.fields = provider_extensions(
            body,
            &[
                "model",
                "messages",
                "stream",
                "temperature",
                "top_p",
                "max_completion_tokens",
                "stop",
                "max_tokens",
                "response_format",
                "reasoning_effort",
                "tools",
                "tool_choice",
            ],
        );

        request
            .extensions
            .fields
            .insert(OPENAI_REQUEST_KEY.to_string(), Value::Bool(true));

        Ok(DecodedRequest {
            request,
            diagnostics,
        })
    }

    fn encode_request(
        &self,
        request: &LlmRequest,
        policy: &TranslationPolicy,
    ) -> Result<EncodedRequest> {
        if let Some(mut body) =
            exact_preserved_request(&request.preservation, WireFormat::OpenAiChat, policy)
        {
            if let Some(object) = body.as_object_mut() {
                apply_anthropic_cache_control_if_target(object, request);
            }
            return Ok(EncodedRequest {
                body,
                diagnostics: Vec::new(),
            });
        }
        let mut diagnostics = Vec::new();
        validate_request_capabilities(request, &mut diagnostics, policy)?;
        let allowed = match &request.tool_choice {
            Some(ToolChoice::Raw(choice))
                if choice.get("type").and_then(Value::as_str) == Some("allowed_tools")
                    && choice.get("allowed_tools").is_some() =>
            {
                None
            }
            _ => crate::codecs::common::allowed_function_tools(request)?,
        };
        let (tools, tool_choice) = allowed.as_ref().map_or(
            (request.tools.as_slice(), request.tool_choice.as_ref()),
            |(tools, choice)| (tools.as_slice(), Some(choice)),
        );
        let mut body = Map::new();
        if let Some(model) = &request.model {
            body.insert("model".to_string(), Value::String(model.clone()));
        }

        let mut messages = Vec::new();
        for instruction in &request.instructions {
            let role = match instruction.role {
                Role::Developer => "developer",
                _ => "system",
            };
            messages.push(json!({
                "role": role,
                "content": text_from_blocks(&instruction.content, "\n\n"),
            }));
        }
        // Images from parallel tool calls must follow the entire group of replies.
        let mut deferred_messages = Vec::new();
        for message in &request.messages {
            if message_has_tool_results(message) {
                encode_message_with_tool_results_to_openai(
                    message,
                    &mut messages,
                    &mut deferred_messages,
                    &mut diagnostics,
                    policy,
                )?;
            } else {
                messages.append(&mut deferred_messages);
                messages.push(encode_message_without_tool_results_to_openai(
                    message,
                    &mut diagnostics,
                    policy,
                )?);
            }
        }
        messages.append(&mut deferred_messages);
        body.insert("messages".to_string(), Value::Array(messages));

        if !tools.is_empty() {
            body.insert("tools".to_string(), encode_openai_tools(tools)?);
            if let Some(choice) = tool_choice {
                body.insert("tool_choice".to_string(), encode_openai_tool_choice(choice));
            }
        }
        if let Some(value) = request.output.max_output_tokens {
            body.insert("max_completion_tokens".to_string(), json!(value));
        }
        if let Some(stops) = &request.output.stop_sequences {
            let stop = limited_stop_sequences(
                stops,
                WireFormat::OpenAiChat,
                super::MAX_STOP_SEQUENCES,
                &mut diagnostics,
                policy,
            )?;
            if stop.as_array().is_some_and(|values| !values.is_empty()) {
                body.insert("stop".into(), stop);
            }
        }
        if let Some(value) = request.sampling.temperature {
            let value = scale_temperature(value, MAX_IR_TEMPERATURE, MAX_TEMPERATURE);
            body.insert("temperature".to_string(), json!(value));
        }
        if let Some(value) = request.sampling.top_p {
            body.insert("top_p".to_string(), json!(value));
        }
        if request.stream {
            body.insert("stream".to_string(), Value::Bool(true));
        }
        if let Some(effort) = &request.reasoning.effort {
            body.insert(
                "reasoning_effort".to_string(),
                Value::String(effort.clone()),
            );
        }
        if let Some(format) = encode_openai_format(&request.output, &mut diagnostics, policy)? {
            body.insert("response_format".to_string(), format);
        }
        copy_openai_chat_request_extensions(&mut body, &request.extensions.fields);
        apply_anthropic_cache_control_if_target(&mut body, request);

        let body = embed_preservation(Value::Object(body), &request.preservation, policy);
        Ok(EncodedRequest { body, diagnostics })
    }

    fn decode_response(
        &self,
        body: &Value,
        _policy: &TranslationPolicy,
    ) -> Result<DecodedResponse> {
        let object = object(body, "$")?;
        // `abort`, `error` and `repetition` mean the generation did not complete.
        if let Some(reason @ ("abort" | "error" | "repetition")) = object
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
            .and_then(|choice| choice.get("finish_reason"))
            .and_then(Value::as_str)
        {
            return Err(TranslationError::UpstreamFailure {
                error: json!({ "message": format!("provider finished with finish_reason \"{reason}\"") }),
            });
        }
        let mut response = AggLlmResponse {
            id: object
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            model: object
                .get("model")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            outputs: Vec::new(),
            usage: decode_openai_usage(object.get("usage")),
            extensions: ProviderExtensions {
                fields: provider_extensions(object, &["id", "model", "choices", "usage"]),
            },
            preservation: capture_response_preservation(
                WireFormat::OpenAiChat,
                &Value::Object(object.clone()),
                _policy,
            ),
        };
        if let Some(choice) = object
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
            .and_then(Value::as_object)
        {
            let message = choice
                .get("message")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let refusal = message
                .get("refusal")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty());
            let mut content = match message.get("content") {
                // decode_openai_content would turn absent response text into an empty text block.
                None | Some(Value::Null) => Vec::new(),
                Some(content) => decode_openai_content(
                    content,
                    WireFormat::OpenAiChat,
                    &mut Vec::new(),
                    &TranslationPolicy::default(),
                    "$.choices[0].message.content",
                )?,
            };
            prepend_openai_reasoning_blocks(&mut content, &message);
            if let Some(text) = refusal {
                content.push(ContentBlock::Refusal {
                    text: text.to_string(),
                });
            }
            if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) {
                for (index, tool_call) in tool_calls.iter().enumerate() {
                    if let Some(call) = decode_openai_tool_call(
                        tool_call,
                        index + 1,
                        &TranslationPolicy::default(),
                    )? {
                        content.push(ContentBlock::ToolCall(call));
                    }
                }
            }
            let finish_reason = choice.get("finish_reason").and_then(Value::as_str);
            let stop_reason = if refusal.is_some() && matches!(finish_reason, Some("stop") | None) {
                StopReason::ContentFilter
            } else {
                map_openai_finish_reason(finish_reason)
            };
            response.outputs.push(ResponseOutput {
                url_citations: message
                    .get("annotations")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter(|annotation| annotation["type"] == "url_citation")
                    .filter_map(|annotation| {
                        serde_json::from_value(annotation["url_citation"].clone()).ok()
                    })
                    .collect(),
                role: Role::Assistant,
                content,
                stop_reason: Some(stop_reason),
            });
        }

        Ok(DecodedResponse {
            response,
            diagnostics: Vec::new(),
        })
    }

    fn encode_response(
        &self,
        response: &AggLlmResponse,
        policy: &TranslationPolicy,
    ) -> Result<EncodedResponse> {
        super::super::responses::validate_response_output(response, WireFormat::OpenAiChat)?;
        if let Some(body) =
            exact_preserved_response(&response.preservation, WireFormat::OpenAiChat, policy)
        {
            return Ok(EncodedResponse {
                body,
                diagnostics: Vec::new(),
            });
        }
        let mut diagnostics = Vec::new();
        let output = response.first_output();
        let mut content = String::new();
        let mut refusal = None::<String>;
        let mut url_citations = output
            .map(|output| output.url_citations.clone())
            .unwrap_or_default();
        let mut content_offset = 0;
        if let Some(output) = output {
            for block in &output.content {
                match block {
                    ContentBlock::Text { text } => {
                        content.push_str(text);
                        content_offset += text.chars().count();
                    }
                    ContentBlock::Refusal { text } => {
                        refusal.get_or_insert_with(String::new).push_str(text);
                        let refusal_len = text.chars().count();
                        // IR offsets include refusal text; Chat content excludes it.
                        for citation in &mut url_citations {
                            citation.start_index -= refusal_len
                                .min(citation.start_index.saturating_sub(content_offset));
                            citation.end_index -=
                                refusal_len.min(citation.end_index.saturating_sub(content_offset));
                        }
                        url_citations.retain(|citation| citation.start_index < citation.end_index);
                    }
                    ContentBlock::Unknown { provider, raw } => {
                        if super::super::responses::is_hosted_output_block(provider, raw) {
                            push_lossy(
                                &mut diagnostics,
                                policy,
                                "Responses hosted output item omitted from OpenAI Chat",
                            )?;
                        } else if let Some(text) = raw.as_str() {
                            content.push_str(text);
                            content_offset += text.chars().count();
                        }
                    }
                    _ => {}
                }
            }
        }
        let tool_calls = output
            .map(|output| {
                output
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::ToolCall(call) => Some(json!({
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json_string(&call.arguments),
                            },
                        })),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let mut message = json!({
            "role": "assistant",
            "content": if content.is_empty() && (!tool_calls.is_empty() || refusal.is_some()) {
                Value::Null
            } else {
                Value::String(content)
            },
        });
        if let Some(refusal) = refusal {
            message["refusal"] = Value::String(refusal);
        }
        if !url_citations.is_empty() {
            message["annotations"] = Value::Array(
                url_citations
                    .iter()
                    .map(|citation| json!({"type": "url_citation", "url_citation": citation}))
                    .collect(),
            );
        }
        if let Some(reasoning) = output
            .map(|output| reasoning_text_from_blocks(&output.content, "\n"))
            .filter(|reasoning| !reasoning.is_empty())
        {
            message["reasoning_content"] = Value::String(reasoning);
        }
        if let Some(details) = output
            .map(|output| reasoning_details_from_blocks(&output.content))
            .filter(|details| !details.is_empty())
        {
            message["reasoning_details"] = Value::Array(details);
        }
        if !tool_calls.is_empty() {
            message["tool_calls"] = Value::Array(tool_calls);
        }

        let body = json!({
            "id": response.id.clone().unwrap_or_else(|| "chatcmpl_switchyard".to_string()),
            "object": "chat.completion",
            "created": 0,
            "model": response.model.clone().unwrap_or_else(|| "unknown".to_string()),
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": output
                    .and_then(|output| output.stop_reason)
                    .map(openai_finish_reason)
                    .unwrap_or("stop"),
            }],
            "usage": encode_openai_usage(&response.usage),
        });
        Ok(EncodedResponse {
            body: embed_preservation(body, &response.preservation, policy),
            diagnostics,
        })
    }
}

// Pulls OpenAI-compatible reasoning fields into private reasoning IR blocks.
fn prepend_openai_reasoning_blocks(content: &mut Vec<ContentBlock>, object: &Map<String, Value>) {
    if let Some(details) = object
        .get("reasoning_details")
        .and_then(Value::as_array)
        .filter(|details| !details.is_empty())
    {
        let text = reasoning_text_from_details(details)
            .or_else(|| {
                first_nonempty_string(object, &["reasoning_content", "reasoning"])
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_default();
        let signature = details.iter().find_map(|detail| {
            detail
                .get("signature")
                .and_then(Value::as_str)
                .filter(|signature| !signature.is_empty())
                .map(ToOwned::to_owned)
        });
        content.insert(
            0,
            ContentBlock::Reasoning {
                text,
                signature,
                details: details.clone(),
            },
        );
        return;
    }

    if let Some(text) = first_nonempty_string(object, &["reasoning_content", "reasoning"]) {
        content.insert(
            0,
            ContentBlock::Reasoning {
                text: text.to_string(),
                signature: None,
                details: Vec::new(),
            },
        );
    }
}

// Returns true when a detail is a Responses reasoning item without an opaque encrypted payload.
fn is_unencrypted_responses_reasoning_item(detail: &Value) -> bool {
    detail.as_object().is_some_and(|item| {
        item.get("type").and_then(Value::as_str) == Some("reasoning")
            && !item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .is_some_and(|data| !data.is_empty())
    })
}

// Returns structured reasoning details in their original order, omitting Responses-only
// reasoning items that carry no encrypted payload.
fn reasoning_details_from_blocks(content: &[ContentBlock]) -> Vec<Value> {
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Reasoning { details, .. } => Some(details.as_slice()),
            _ => None,
        })
        .flatten()
        .filter(|detail| !is_unencrypted_responses_reasoning_item(detail))
        .cloned()
        .collect()
}

/// Decodes OpenAI role strings into normalized roles.
///
/// Unknown role strings are rejected with [`TranslationError::InvalidValue`] so
/// the router returns the same `invalid_value` error the provider would, rather
/// than silently coercing an invalid role to `user`. A missing role and
/// known-but-unmapped roles (e.g. the legacy `function` role) keep their
/// historical mapping to `user`. `path` points at the offending field.
pub(crate) fn role_from_openai(role: Option<&str>, path: &str) -> Result<Role> {
    match role {
        Some("system") => Ok(Role::System),
        Some("developer") => Ok(Role::Developer),
        Some("assistant") => Ok(Role::Assistant),
        Some("tool") => Ok(Role::Tool),
        None => Ok(Role::User),
        Some(other) if is_known_role_name(other) => Ok(Role::User),
        Some(other) => Err(TranslationError::unsupported_role(path, other)),
    }
}

/// Decodes OpenAI-style content into normalized content blocks.
pub(crate) fn decode_openai_content(
    content: &Value,
    provider: WireFormat,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
    path: impl Into<String>,
) -> Result<Vec<ContentBlock>> {
    let path = path.into();
    match content {
        Value::Null => Ok(vec![ContentBlock::Text {
            text: String::new(),
        }]),
        Value::String(text) => Ok(vec![ContentBlock::Text { text: text.clone() }]),
        Value::Array(blocks) => {
            let mut content = Vec::new();
            for (index, block) in blocks.iter().enumerate() {
                let Some(block) = block.as_object() else {
                    push_lossy(
                        diagnostics,
                        policy,
                        format!("content block at {path}[{index}] is not an object"),
                    )?;
                    continue;
                };
                match block.get("type").and_then(Value::as_str) {
                    Some("text") | Some("input_text") | Some("output_text") => {
                        content.push(ContentBlock::Text {
                            text: block
                                .get("text")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                        });
                    }
                    Some("refusal") => {
                        content.push(ContentBlock::Refusal {
                            text: block
                                .get("refusal")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                        });
                    }
                    Some("image_url") | Some("input_image") => {
                        if let Some(source) = decode_image_source(block) {
                            content.push(ContentBlock::Image { source });
                        }
                    }
                    Some("video_url" | "input_video") => content.push(ContentBlock::Video {
                        source: crate::codecs::media::decode_video_source(block),
                    }),
                    Some("file")
                        if block
                            .get("file")
                            .filter(|file| file.get("file_id").is_none())
                            .and_then(|file| file.get("format"))
                            .and_then(Value::as_str)
                            .is_some_and(|mime| mime.starts_with("video/")) =>
                    {
                        content.push(ContentBlock::Video {
                            source: crate::codecs::media::decode_video_source(block),
                        })
                    }
                    Some("input_audio") => content.push(ContentBlock::Audio {
                        source: MediaSource::Raw(Value::Object(block.clone())),
                    }),
                    Some("file") | Some("input_file") => {
                        content.push(ContentBlock::File {
                            source: decode_file_source(block),
                        });
                    }
                    _ => content.push(ContentBlock::Unknown {
                        provider: provider.into(),
                        raw: Value::Object(block.clone()),
                    }),
                }
            }
            if content.is_empty() {
                Ok(vec![ContentBlock::Text {
                    text: String::new(),
                }])
            } else {
                Ok(content)
            }
        }
        other => Ok(vec![ContentBlock::Text {
            text: string_value(other).unwrap_or_default(),
        }]),
    }
}

/// Decodes OpenAI image block shapes into normalized image sources.
pub(crate) fn decode_image_source(block: &Map<String, Value>) -> Option<ImageSource> {
    if let Some(image_url) = block.get("image_url") {
        if let Some(url) = image_url.as_str() {
            return Some(ImageSource::Url {
                url: url.to_string(),
                detail: block
                    .get("detail")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
            });
        }
        if let Some(payload) = image_url.as_object() {
            return payload
                .get("url")
                .and_then(Value::as_str)
                .map(|url| ImageSource::Url {
                    url: url.to_string(),
                    detail: payload
                        .get("detail")
                        .or_else(|| block.get("detail"))
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned),
                });
        }
    }
    if let Some(image_url) = block.get("image_url").and_then(Value::as_str) {
        return Some(ImageSource::Url {
            url: image_url.to_string(),
            detail: block
                .get("detail")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
        });
    }
    Some(ImageSource::Raw(Value::Object(block.clone())))
}

/// Decodes OpenAI file block shapes into normalized file sources.
///
/// Accepts both the Chat shape, which nests the payload under a `file` object,
/// and the Responses shape, which carries `file_id`/`file_data`/`filename`
/// directly on the block. Returns `FileSource::Raw` when neither shape carries a
/// field this can normalize.
pub(crate) fn decode_file_source(block: &Map<String, Value>) -> FileSource {
    if let Some(file) = block.get("file").and_then(Value::as_object) {
        if let Some(file_id) = file.get("file_id").and_then(Value::as_str) {
            return FileSource::FileId(file_id.to_string());
        }
        if let Some(file_data) = file.get("file_data").and_then(Value::as_str) {
            return FileSource::FileData {
                data: file_data.to_string(),
                filename: file
                    .get("filename")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
            };
        }
        return FileSource::Raw(Value::Object(file.clone()));
    }
    // A Chat block never reaches here with these keys, having matched the nested
    // branch above.
    if let Some(file_id) = block.get("file_id").and_then(Value::as_str) {
        return FileSource::FileId(file_id.to_string());
    }
    if let Some(file_data) = block.get("file_data").and_then(Value::as_str) {
        return FileSource::FileData {
            data: file_data.to_string(),
            filename: block
                .get("filename")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
        };
    }
    FileSource::Raw(Value::Object(block.clone()))
}

/// Decodes one OpenAI tool call into a normalized tool call.
pub(crate) fn decode_openai_tool_call(
    tool_call: &Value,
    generated_counter: usize,
    policy: &TranslationPolicy,
) -> Result<Option<ToolCall>> {
    let Some(tool_call) = tool_call.as_object() else {
        return Ok(None);
    };
    let function = tool_call
        .get("function")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let id = tool_call
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| match &policy.deterministic_ids {
            DeterministicIdPolicy::GenerateStable { prefix } => {
                stable_id(prefix, generated_counter)
            }
            DeterministicIdPolicy::Preserve => String::new(),
        });
    // A custom (freeform) call has `custom.name` and a raw `custom.input` string. Carry the
    // input as the single `input` argument, the same way Responses custom calls are carried.
    let custom = tool_call.get("custom").and_then(Value::as_object);
    let arguments = match custom {
        Some(custom) => json!({
            crate::codex_custom_tools::INPUT_ARGUMENT:
                custom.get("input").and_then(Value::as_str).unwrap_or_default()
        }),
        None => function
            .get("arguments")
            .map(parse_arguments)
            .unwrap_or_else(|| json!({})),
    };
    let name = custom
        .unwrap_or(&function)
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    Ok(Some(ToolCall {
        id,
        name,
        arguments,
    }))
}

/// Parses stringified tool-call arguments when possible.
pub(crate) fn parse_arguments(value: &Value) -> Value {
    match value {
        Value::String(text) => serde_json::from_str(text).unwrap_or_else(|_| value.clone()),
        other => other.clone(),
    }
}

/// Decodes OpenAI tool definitions into normalized tool definitions.
pub(crate) fn decode_openai_tools(
    tools: Option<&Value>,
    _diagnostics: &mut Vec<TranslationDiagnostic>,
    _policy: &TranslationPolicy,
) -> Result<Vec<ToolDefinition>> {
    let Some(tools) = tools.and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut definitions = Vec::new();
    for tool in tools {
        let Some(tool) = tool.as_object() else {
            continue;
        };
        let function = tool
            .get("function")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_else(|| tool.clone());
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if name.is_empty() {
            continue;
        }
        definitions.push(ToolDefinition {
            name,
            description: function
                .get("description")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            parameters: function
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({})),
            strict: function.get("strict").and_then(Value::as_bool),
        });
    }
    Ok(definitions)
}

/// Decodes OpenAI tool-choice values into normalized policy.
pub(crate) fn decode_openai_tool_choice(value: &Value) -> ToolChoice {
    match value {
        Value::String(text) if text == "auto" => ToolChoice::Auto,
        Value::String(text) if text == "required" => ToolChoice::Required,
        Value::String(text) if text == "none" => ToolChoice::None,
        Value::Object(object) => object
            .get("function")
            .and_then(Value::as_object)
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
            .map(|name| ToolChoice::Tool {
                name: name.to_string(),
            })
            .unwrap_or_else(|| ToolChoice::Raw(value.clone())),
        _ => ToolChoice::Raw(value.clone()),
    }
}

// Splits mixed content so OpenAI tool-result messages stay separate.
fn encode_message_with_tool_results_to_openai(
    message: &Message,
    out: &mut Vec<Value>,
    deferred_messages: &mut Vec<Value>,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<()> {
    let mut pending_content = Vec::new();

    for block in &message.content {
        if let ContentBlock::ToolResult(result) = block {
            out.push(json!({
                "role": "tool",
                "tool_call_id": result.tool_call_id,
                "content": text_from_blocks(&result.content, " "),
            }));
            let non_text = result
                .content
                .iter()
                .filter(|block| {
                    !matches!(
                        block,
                        ContentBlock::Text { .. } | ContentBlock::Refusal { .. }
                    )
                })
                .cloned()
                .collect::<Vec<_>>();
            if !non_text.is_empty() {
                push_lossy(
                    diagnostics,
                    policy,
                    "OpenAI Chat tool messages only support text; non-text tool-result content was moved to a user message",
                )?;
                pending_content.extend(non_text);
            }
        } else {
            pending_content.push(block.clone());
        }
    }

    push_pending_openai_message(
        deferred_messages,
        message.role,
        &mut pending_content,
        diagnostics,
        policy,
    )
}

// Flushes accumulated non-tool-result content as a normal OpenAI message.
fn push_pending_openai_message(
    out: &mut Vec<Value>,
    role: Role,
    pending_content: &mut Vec<ContentBlock>,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<()> {
    if pending_content.is_empty() {
        return Ok(());
    }

    let message = Message::new(role, std::mem::take(pending_content));
    out.push(encode_message_without_tool_results_to_openai(
        &message,
        diagnostics,
        policy,
    )?);
    Ok(())
}

// Encodes a normalized message that has no tool-result blocks.
fn encode_message_without_tool_results_to_openai(
    message: &Message,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Value> {
    let role = match message.role {
        Role::System => "system",
        Role::Developer => "developer",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
        Role::User => "user",
    };
    let tool_calls = message
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall(call) => Some(json!({
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json_string(&call.arguments),
                },
            })),
            _ => None,
        })
        .collect::<Vec<_>>();
    let content_blocks = message
        .content
        .iter()
        .filter(|block| {
            !matches!(
                block,
                ContentBlock::ToolCall(_) | ContentBlock::Reasoning { .. }
            )
        })
        .cloned()
        .collect::<Vec<_>>();
    let mut message_json = json!({
        "role": role,
        "content": encode_openai_content(&content_blocks, message.role, diagnostics, policy)?,
    });
    encode_openai_message_reasoning(&mut message_json, &message.content);
    if !tool_calls.is_empty() {
        message_json["tool_calls"] = Value::Array(tool_calls);
        if message_json["content"] == Value::String(String::new()) {
            message_json["content"] = Value::Null;
        }
    }
    Ok(message_json)
}

// Adds either plaintext reasoning or structured details to an OpenAI Chat message.
fn encode_openai_message_reasoning(message: &mut Value, content: &[ContentBlock]) {
    let details = reasoning_details_from_blocks(content);
    if details.is_empty() {
        encode_openai_message_plaintext_reasoning(message, content);
    } else {
        encode_openai_message_structured_reasoning(message, content, details);
    }
}

// Adds reasoning blocks that have no structured provider representation.
fn encode_openai_message_plaintext_reasoning(message: &mut Value, content: &[ContentBlock]) {
    let reasoning = content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Reasoning {
                text,
                signature: None,
                ..
            } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    if !reasoning.is_empty() {
        message["reasoning"] = Value::String(reasoning);
    }
}

// Adds exact provider details and text that cannot be recovered from those details.
fn encode_openai_message_structured_reasoning(
    message: &mut Value,
    content: &[ContentBlock],
    details: Vec<Value>,
) {
    message["reasoning_details"] = Value::Array(details);
    let fallback = content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Reasoning {
                text,
                signature,
                details,
            } if !text.is_empty() => {
                let has_emitted_detail = details
                    .iter()
                    .any(|detail| !is_unencrypted_responses_reasoning_item(detail));
                if has_emitted_detail {
                    (reasoning_text_from_details(details).as_deref() != Some(text.as_str()))
                        .then_some(text.as_str())
                } else {
                    signature.is_none().then_some(text.as_str())
                }
            }
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    if !fallback.is_empty() {
        message["reasoning"] = Value::String(fallback);
    }
}

// Checks whether any block in a message is a tool result.
fn message_has_tool_results(message: &Message) -> bool {
    message
        .content
        .iter()
        .any(|block| matches!(block, ContentBlock::ToolResult(_)))
}

// Copies Chat-compatible extension fields preserved in the IR.
fn copy_openai_chat_request_extensions(
    body: &mut Map<String, Value>,
    extensions: &Map<String, Value>,
) {
    for field in [
        // Template switches for llama.cpp, vLLM and SGLang, such as `enable_thinking`.
        "chat_template_kwargs",
        "metadata",
        "parallel_tool_calls",
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
        "service_tier",
        "store",
        "stream_options",
        // `top_logprobs` is only valid alongside `logprobs`.
        "logprobs",
        "top_logprobs",
        "user",
    ] {
        if let Some(value) = extensions.get(field) {
            body.entry(field.to_string())
                .or_insert_with(|| value.clone());
        }
    }
}

// Detects placeholder empty text generated while decoding assistant tool calls.
fn is_empty_text_only(content: &[ContentBlock]) -> bool {
    matches!(content, [ContentBlock::Text { text }] if text.is_empty())
}

/// Encodes normalized content into OpenAI Chat content JSON.
pub(crate) fn encode_openai_content(
    content: &[ContentBlock],
    role: Role,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Value> {
    if content
        .iter()
        .any(|block| matches!(block, ContentBlock::Mcp(_)))
    {
        return Err(TranslationError::LossyConversion(
            "MCP history encoding is not implemented".into(),
        ));
    }
    let has_non_text = content.iter().any(|block| {
        matches!(
            block,
            ContentBlock::Image { .. }
                | ContentBlock::Audio { .. }
                | ContentBlock::Video { .. }
                | ContentBlock::File { .. }
                | ContentBlock::Unknown { .. }
        )
    });
    if !has_non_text {
        return Ok(Value::String(text_from_blocks(content, "\n")));
    }
    if role != Role::User {
        for block in content {
            if let ContentBlock::Unknown { provider, raw } = block {
                reject_responses_native_input_item(provider, raw, WireFormat::OpenAiChat)?;
            }
        }
        push_lossy(
            diagnostics,
            policy,
            "OpenAI Chat only supports text content for non-user messages",
        )?;
        return Ok(Value::String(text_from_blocks(content, "\n")));
    }
    let mut blocks = Vec::new();
    for block in content {
        crate::codecs::media::validate_media(block, WireFormat::OpenAiChat)?;
        match block {
            ContentBlock::Text { text } => blocks.push(json!({"type": "text", "text": text})),
            ContentBlock::Refusal { text } => blocks.push(json!({"type": "text", "text": text})),
            ContentBlock::Image { source } => match openai_image_part(source) {
                Some(part) => blocks.push(part),
                None => {
                    push_lossy(
                        diagnostics,
                        policy,
                        "OpenAI Chat codec could not map image content",
                    )?;
                    blocks.push(openai_text_part(&image_source_text(source)));
                }
            },
            ContentBlock::File { source } => match openai_file_part(source) {
                Some(part) => blocks.push(part),
                None => {
                    push_lossy(
                        diagnostics,
                        policy,
                        "OpenAI Chat codec could not map file content",
                    )?;
                    blocks.push(openai_text_part(&file_source_text(source)));
                }
            },
            ContentBlock::Audio { source } => {
                blocks.push(crate::codecs::media::audio_part(source)?);
            }
            ContentBlock::Video { source } => {
                blocks.push(crate::codecs::media::video_part(source));
            }
            ContentBlock::Mcp(_) => {
                return Err(TranslationError::LossyConversion(
                    "MCP history encoding is not implemented".into(),
                ));
            }
            ContentBlock::Unknown { provider, raw } => {
                reject_responses_native_input_item(provider, raw, WireFormat::OpenAiChat)?;
                push_lossy(
                    diagnostics,
                    policy,
                    "unknown content block encoded as text for OpenAI Chat",
                )?;
                blocks.push(openai_text_part(&json_string(raw)));
            }
            ContentBlock::Reasoning { .. }
            | ContentBlock::ToolCall(_)
            | ContentBlock::ToolResult(_) => {}
        }
    }
    Ok(Value::Array(blocks))
}

// Builds an OpenAI text content part.
fn openai_text_part(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn openai_image_part(source: &ImageSource) -> Option<Value> {
    let ImagePayload { url, detail } = image_payload(source)?;
    image_part(WireFormat::OpenAiChat, &url, detail.as_deref()).ok()
}

fn openai_file_part(source: &FileSource) -> Option<Value> {
    let mut part = json!({"type": "file"});
    part["file"] = Value::Object(file_payload(source)?);
    Some(part)
}

/// Encodes normalized tool definitions into OpenAI tool JSON.
pub(crate) fn encode_openai_tools(tools: &[Tool]) -> Result<Value> {
    let mut names = std::collections::HashSet::new();
    Ok(Value::Array(
        tools
            .iter()
            .map(|tool| {
                let tool = tool.function().ok_or_else(|| {
                    TranslationError::LossyConversion(
                        "MCP and provider tool encoding is not implemented".into(),
                    )
                })?;
                if !names.insert(tool.name.as_str()) {
                    return Err(TranslationError::InvalidValue {
                        path: "$.tools".to_string(),
                        message: format!("duplicate tool name: {:?}", tool.name),
                    });
                }
                let mut function = json!({
                    "name": tool.name,
                    "description": tool.description.clone().unwrap_or_default(),
                    "parameters": tool.parameters,
                });
                if let Some(strict) = tool.strict {
                    function["strict"] = Value::Bool(strict);
                }
                Ok(json!({"type": "function", "function": function}))
            })
            .collect::<Result<_>>()?,
    ))
}

/// Encodes normalized tool choice into OpenAI Chat JSON.
pub(crate) fn encode_openai_tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => Value::String("auto".to_string()),
        ToolChoice::Required => Value::String("required".to_string()),
        ToolChoice::None => Value::String("none".to_string()),
        ToolChoice::Tool { name } => json!({"type": "function", "function": {"name": name}}),
        ToolChoice::Raw(value) => value.clone(),
    }
}

impl OpenAiChatCodec {
    pub(crate) fn decode_usage_snapshot(raw: &Value) -> crate::usage::DecodedUsage {
        let Some(value) = raw.as_object() else {
            return crate::usage::DecodedUsage::default();
        };
        let aggregate_input_tokens = value.get("prompt_tokens").and_then(Value::as_u64);
        let explicit_total_tokens = value.get("total_tokens").and_then(Value::as_u64);
        let cached_input_tokens = value
            .get("prompt_tokens_details")
            .and_then(|details| details.get("cached_tokens"))
            .and_then(Value::as_u64);
        let cache_creation_input_tokens = value
            .get("prompt_tokens_details")
            .and_then(|details| {
                details
                    .get("cache_write_tokens")
                    .or_else(|| details.get("cache_creation_tokens"))
            })
            .and_then(Value::as_u64);
        let output_tokens = value.get("completion_tokens").and_then(Value::as_u64);
        let usage = Usage {
            provider_cost: crate::codecs::common::provider_cost(value),
            cost_details: crate::codecs::common::cost_details(value),
            input_tokens: aggregate_input_tokens.map(|tokens| {
                crate::uncached_input_tokens(
                    tokens,
                    cached_input_tokens,
                    cache_creation_input_tokens,
                )
            }),
            cache: crate::codecs::common::cache_usage_details(
                value,
                cached_input_tokens,
                cache_creation_input_tokens,
            ),
            output_tokens,
            total_tokens: explicit_total_tokens.or_else(|| {
                aggregate_input_tokens
                    .zip(output_tokens)
                    .and_then(|(input, output)| input.checked_add(output))
            }),
            reasoning_tokens: value
                .get("completion_tokens_details")
                .and_then(|details| details.get("reasoning_tokens"))
                .or_else(|| {
                    value
                        .get("output_tokens_details")
                        .and_then(|details| details.get("reasoning_tokens"))
                })
                .and_then(Value::as_u64),
        };
        crate::usage::DecodedUsage {
            usage,
            aggregate_input_tokens,
            explicit_total_tokens,
        }
    }
}

/// Decodes OpenAI usage JSON into a `Usage` struct with uncached input counts.
pub(crate) fn decode_openai_usage(value: Option<&Value>) -> Usage {
    value
        .map(OpenAiChatCodec::decode_usage_snapshot)
        .map(|decoded| decoded.usage)
        .unwrap_or_default()
}

/// Encodes normalized usage into OpenAI Chat usage JSON.
pub(crate) fn encode_openai_usage(usage: &Usage) -> Value {
    let prompt_tokens = usage.input_tokens.unwrap_or(0)
        + usage.cached_input_tokens().unwrap_or(0)
        + usage.cache_creation_input_tokens().unwrap_or(0);
    let mut value = json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": usage.output_tokens.unwrap_or(0),
        "total_tokens": crate::codecs::common::total_tokens(usage).unwrap_or(0),
    });
    if usage.cached_input_tokens().is_some() || usage.cache_creation_input_tokens().is_some() {
        value["prompt_tokens_details"] = json!({
            "cached_tokens": usage.cached_input_tokens().unwrap_or(0),
            "cache_write_tokens": usage.cache_creation_input_tokens().unwrap_or(0),
        });
    }
    if let Some(reasoning_tokens) = usage.reasoning_tokens {
        value["completion_tokens_details"] = json!({
            "reasoning_tokens": reasoning_tokens,
        });
    }
    crate::codecs::common::encode_usage_metadata(value, usage)
}

/// Maps OpenAI finish reasons to normalized stop reasons.
pub(crate) fn map_openai_finish_reason(reason: Option<&str>) -> StopReason {
    match reason {
        Some("length") => StopReason::MaxTokens,
        Some("tool_calls") | Some("function_call") => StopReason::ToolUse,
        Some("content_filter") => StopReason::ContentFilter,
        Some("stop") | None => StopReason::EndTurn,
        _ => StopReason::Unknown,
    }
}

/// Maps normalized stop reasons back to OpenAI's vocabulary.
pub(crate) fn openai_finish_reason(reason: StopReason) -> &'static str {
    match reason {
        StopReason::MaxTokens => "length",
        StopReason::ToolUse => "tool_calls",
        StopReason::ContentFilter => "content_filter",
        // Chat defines `stop` for both natural completion and a matched stop sequence.
        StopReason::EndTurn
        | StopReason::StopSequence
        | StopReason::Unknown
        | StopReason::Error => "stop",
    }
}
