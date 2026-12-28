// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Display;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Map, Value, json};

use super::{
    CONVERSE_NATIVE_FIELDS_KEY, MAX_TEMPERATURE, decode_usage, new_response_id, usage_fields,
};
use crate::codecs::common::{
    allowed_function_tools, anthropic_cache_control, decode_stop_sequences, is_anthropic_model,
    limited_stop_sequences, provider_extensions, scale_temperature,
};
use crate::codecs::media::{
    decode_base64_text_document, encode_document_options, encode_file_url, file_extensions,
    image_payload, openai_file_detail_for_target, split_base64_data_uri, url_filename,
};
use crate::codecs::{
    DecodedRequest, DecodedResponse, EncodedRequest, EncodedResponse, FormatCodec,
};
use crate::format::FormatId;
use crate::util::{
    capture_request_preservation, capture_response_preservation, exact_preserved_request,
    exact_preserved_response, json_string, push_lossy, reject_responses_native_input_item,
    validate_request_capabilities,
};
use crate::{
    AggLlmResponse, ContentBlock, FileSource, ImageSource, InstructionBlock, LlmRequest,
    MAX_IR_TEMPERATURE, MediaSource, Message, ResponseOutput, Result, Role, StopReason, Tool,
    ToolCall, ToolChoice, ToolDefinition, ToolResult, TranslationDiagnostic, TranslationError,
    TranslationPolicy, UrlCitation, Usage, WireFormat,
};

const FORMAT: WireFormat = WireFormat::AmazonConverse;

/// Buffered codec for Amazon Bedrock Converse requests and responses.
pub struct AmazonConverseCodec;

impl FormatCodec for AmazonConverseCodec {
    fn format(&self) -> FormatId {
        FORMAT.into()
    }

    fn decode_request(&self, body: &Value, policy: &TranslationPolicy) -> Result<DecodedRequest> {
        let fields = crate::util::object(body, "$")?;
        let mut request = LlmRequest {
            preservation: capture_request_preservation(FORMAT, body, policy),
            ..Default::default()
        };
        if let Some(blocks) = body.get("system") {
            request.instructions.push(InstructionBlock {
                role: Role::System,
                content: decode_blocks(blocks, "$.system", false)?,
            });
        }
        if let Some(messages) = body.get("messages") {
            for (index, message) in array_field(messages, "$.messages")?.iter().enumerate() {
                let role = match string_field(
                    &message["role"],
                    format_args!("$.messages[{index}].role"),
                )? {
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    "system" => Role::System,
                    other => {
                        return Err(TranslationError::InvalidValue {
                            path: format!("$.messages[{index}].role"),
                            message: format!(
                                "Invalid value: {other:?}. Supported Converse message roles are user, assistant, system."
                            ),
                        });
                    }
                };
                let content = decode_blocks(
                    &message["content"],
                    format_args!("$.messages[{index}].content"),
                    false,
                )?;
                request.messages.push(Message::new(role, content));
            }
        }

        let inference = &body["inferenceConfig"];
        request.output.max_output_tokens = inference["maxTokens"].as_u64();
        request.sampling.temperature = inference["temperature"]
            .as_f64()
            .map(|t| scale_temperature(t, MAX_TEMPERATURE, MAX_IR_TEMPERATURE));
        request.sampling.top_p = inference["topP"].as_f64();
        request.output.stop_sequences = inference
            .get("stopSequences")
            .and_then(decode_stop_sequences);
        // Converse passes additionalModelRequestFields as-is to the underlying model. These
        // attributes are model-specific, so even another model served by Converse may reject them.
        let mut diagnostics = Vec::new();
        if fields.contains_key("additionalModelRequestFields") {
            push_lossy(
                &mut diagnostics,
                policy,
                "Parameters in $.additionalModelRequestFields are not portable across models. \
                 Other wire formats have no equivalent field for passing model-specific parameters.",
            )?;
        }
        let native = provider_extensions(
            fields,
            &[
                "system",
                "messages",
                "inferenceConfig",
                "toolConfig",
                "outputConfig",
                // Routing and Switchyard preservation are handled outside the Converse body.
                "model",
                "stream",
                "metadata",
            ],
        );
        if !native.is_empty() {
            request
                .extensions
                .fields
                .insert(CONVERSE_NATIVE_FIELDS_KEY.into(), native.into());
        }
        request.reasoning.effort = body
            .pointer("/outputConfig/effort")
            .and_then(Value::as_str)
            .map(String::from);
        let config = &body["toolConfig"];
        if let Some(tools) = config.get("tools") {
            for (index, tool) in array_field(tools, "$.toolConfig.tools")?.iter().enumerate() {
                let definition = match tool.get("toolSpec") {
                    Some(spec) => Tool::Function(ToolDefinition {
                        name: string_field(
                            &spec["name"],
                            format_args!("$.toolConfig.tools[{index}].toolSpec.name"),
                        )?
                        .into(),
                        description: spec["description"].as_str().map(String::from),
                        parameters: spec["inputSchema"]["json"].clone(),
                        strict: spec["strict"].as_bool(),
                    }),
                    None => Tool::Provider {
                        provider: FORMAT.into(),
                        raw: tool.clone(),
                    },
                };
                request.tools.push(definition);
            }
        }
        if let Some(choice) = config.get("toolChoice") {
            request.tool_choice = Some(if choice.get("auto").is_some() {
                ToolChoice::Auto
            } else if choice.get("any").is_some() {
                ToolChoice::Required
            } else if let Some(tool) = choice.get("tool") {
                ToolChoice::Tool {
                    name: string_field(&tool["name"], "$.toolConfig.toolChoice.tool.name")?.into(),
                }
            } else {
                ToolChoice::Raw(choice.clone())
            });
        }
        if let Some(format) = body.pointer("/outputConfig/textFormat/structure/jsonSchema") {
            let path = "$.outputConfig.textFormat.structure.jsonSchema.schema";
            let schema: Value = serde_json::from_str(string_field(&format["schema"], path)?)
                .map_err(|err| TranslationError::InvalidValue {
                    path: path.into(),
                    message: err.to_string(),
                })?;
            let mut definition =
                json!({"name": format["name"].as_str().unwrap_or("response"), "schema": schema});
            if let Some(description) = format.get("description") {
                definition["description"] = description.clone();
            }
            request.output.response_format =
                Some(json!({"type":"json_schema", "json_schema":definition}));
            request.output.is_schema_enforced = Some(true);
        }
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
        if let Some(body) = exact_preserved_request(&request.preservation, FORMAT, policy) {
            return Ok(EncodedRequest {
                body,
                diagnostics: Vec::new(),
            });
        }
        let mut diagnostics = Vec::new();
        validate_request_capabilities(request, &mut diagnostics, policy)?;
        let mut body = request
            .extensions
            .fields
            .get(CONVERSE_NATIVE_FIELDS_KEY)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();

        let mut system = Vec::new();
        for (index, instruction) in request.instructions.iter().enumerate() {
            if instruction.role == Role::Developer {
                push_lossy(
                    &mut diagnostics,
                    policy,
                    "Converse doesn't support a developer role, mapping messages with a developer role to system role",
                )?;
            }
            system.extend(encode_blocks(
                &instruction.content,
                format_args!("$.instructions[{index}].content"),
                Role::System,
                &[],
                &mut diagnostics,
                policy,
            )?);
        }
        let mut messages: Vec<Value> = Vec::new();
        let mut previous_tool_result = false;
        for (index, message) in request.messages.iter().enumerate() {
            let role = match message.role {
                Role::Developer => {
                    push_lossy(
                        &mut diagnostics,
                        policy,
                        "Converse represents developer messages as system messages",
                    )?;
                    Role::System
                }
                Role::Tool => Role::User,
                other => other,
            };
            let mut content = encode_blocks(
                &message.content,
                format_args!("$.messages[{index}].content"),
                role,
                &[],
                &mut diagnostics,
                policy,
            )?;
            if role == Role::System {
                // Some Converse models accept instruction text only in the top-level system
                // field. Native operations such as toolAddition must stay at their position.
                let (text, inline): (Vec<_>, Vec<_>) = content
                    .into_iter()
                    .partition(|block| block["text"].is_string());
                if !text.is_empty() && !messages.is_empty() {
                    push_lossy(
                        &mut diagnostics,
                        policy,
                        format!(
                            "Moving instruction text from messages[{index}] to the Converse system field makes it apply before earlier turns"
                        ),
                    )?;
                }
                system.extend(text);
                content = inline;
            }
            if content.is_empty() {
                continue;
            }
            let tool_result = content
                .iter()
                .all(|block| block.get("toolResult").is_some());
            // Chat Completions sends a separate tool message for each parallel call.
            // Merge adjacent results so the next Converse user message answers every
            // toolUse in the preceding assistant message. Bedrock can reject split results.
            if tool_result
                && previous_tool_result
                && let Some(blocks) = messages
                    .last_mut()
                    .and_then(|m| m["content"].as_array_mut())
            {
                blocks.extend(content);
            } else {
                let mut message = json!({"role": role});
                message["content"] = Value::Array(content);
                messages.push(message);
            }
            previous_tool_result = tool_result;
        }
        if !system.is_empty() {
            body.insert("system".into(), system.into());
        }
        if !messages.is_empty() {
            body.insert("messages".into(), messages.into());
        }
        let mut inference_config = Map::new();
        if let Some(max) = request.output.max_output_tokens {
            inference_config.insert("maxTokens".into(), max.into());
        }
        if let Some(t) = request.sampling.temperature {
            inference_config.insert(
                "temperature".into(),
                scale_temperature(t, MAX_IR_TEMPERATURE, MAX_TEMPERATURE).into(),
            );
        }
        if let Some(p) = request.sampling.top_p {
            inference_config.insert("topP".into(), p.into());
        }
        if let Some(stops) = &request.output.stop_sequences {
            inference_config.insert(
                "stopSequences".into(),
                limited_stop_sequences(
                    stops,
                    FORMAT,
                    super::MAX_STOP_SEQUENCES,
                    &mut diagnostics,
                    policy,
                )?,
            );
        }
        if !inference_config.is_empty() {
            body.insert("inferenceConfig".into(), inference_config.into());
        }
        if request.sampling.top_k.is_some() {
            push_lossy(
                &mut diagnostics,
                policy,
                "Converse has no portable top_k setting",
            )?;
        }
        // Responses retains its reasoning object even when effort is its only setting.
        if let Some(raw) = &request.reasoning.raw
            && !raw.as_object().is_some_and(|fields| {
                fields.keys().all(|key| key == "effort")
                    && raw["effort"].as_str() == request.reasoning.effort.as_deref()
            })
        {
            push_lossy(
                &mut diagnostics,
                policy,
                "Converse cannot represent the source-specific reasoning configuration",
            )?;
        }
        if let Some(config) = encode_tools(request, &mut diagnostics, policy)? {
            body.insert("toolConfig".into(), config);
        }
        if let Some(format) = &request.output.response_format {
            if format["type"] == "json_schema" && format["json_schema"]["schema"].is_object() {
                if request
                    .output
                    .is_schema_enforced
                    .or(format["json_schema"]["strict"].as_bool())
                    == Some(false)
                {
                    push_lossy(
                        &mut diagnostics,
                        policy,
                        "Converse enforces the requested JSON schema",
                    )?;
                }
                let source = &format["json_schema"];
                let mut schema = Cow::Borrowed(&source["schema"]);
                if has_open_structured_output_object(&schema) {
                    push_lossy(
                        &mut diagnostics,
                        policy,
                        "Converse structured output changed object schemas to use additionalProperties: false",
                    )?;
                    close_structured_output_objects(schema.to_mut());
                }
                let mut definition = json!({"schema": schema.to_string()});
                for key in ["name", "description"] {
                    if let Some(value) = source.get(key) {
                        definition[key] = value.clone();
                    }
                }
                body.insert(
                    "outputConfig".into(),
                    json!({"textFormat": {
                        "type":"json_schema", "structure":{"jsonSchema":definition}
                    }}),
                );
            } else if format["type"] != "text" {
                push_lossy(
                    &mut diagnostics,
                    policy,
                    "Converse requires a JSON schema for structured output",
                )?;
            }
        }
        if let Some(effort) = &request.reasoning.effort {
            body.entry("outputConfig").or_insert_with(|| json!({}))["effort"] =
                effort.clone().into();
        }
        // Bedrock Prompt Management rejects `additionalModelRequestFields` alongside `promptVariables`.
        if is_anthropic_model(request.model.as_deref())
            && !body.contains_key("promptVariables")
            && let Some(cache_control) = anthropic_cache_control(request)
        {
            let additional = body
                .entry("additionalModelRequestFields".to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            if let Some(fields) = additional.as_object_mut() {
                fields
                    .entry("cache_control".to_string())
                    .or_insert(cache_control);
            }
        }
        if policy.preservation == crate::PreservationPolicy::Embed {
            return Err(TranslationError::LossyConversion(
                "Converse cannot carry the Switchyard preservation envelope".into(),
            ));
        }
        Ok(EncodedRequest {
            body: Value::Object(body),
            diagnostics,
        })
    }

    fn decode_response(&self, body: &Value, policy: &TranslationPolicy) -> Result<DecodedResponse> {
        let fields = crate::util::object(body, "$")?;
        let mut native = provider_extensions(fields, &["output", "stopReason", "usage"]);
        let blocks = &body["output"]["message"]["content"];
        let content = decode_blocks(blocks, "$.output.message.content", false)?;
        let mut diagnostics = Vec::new();
        let url_citations = decode_url_citations(blocks, &mut diagnostics, policy)?;
        let stop_reason = body["stopReason"].as_str().map(|reason| {
            let normalized = decode_stop_reason(reason);
            if encode_stop_reason(normalized) != reason {
                // Preserve distinctions that the IR stop reason cannot express.
                native.insert("stopReason".into(), reason.into());
            }
            normalized
        });
        let mut response = AggLlmResponse {
            id: Some(new_response_id()),
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content,
                url_citations,
                stop_reason,
            }],
            usage: decode_usage(&body["usage"]),
            preservation: capture_response_preservation(FORMAT, body, policy),
            ..Default::default()
        };
        if !native.is_empty() {
            response
                .extensions
                .fields
                .insert(CONVERSE_NATIVE_FIELDS_KEY.into(), native.into());
        }
        Ok(DecodedResponse {
            response,
            diagnostics,
        })
    }

    fn encode_response(
        &self,
        response: &AggLlmResponse,
        policy: &TranslationPolicy,
    ) -> Result<EncodedResponse> {
        if let Some(body) = exact_preserved_response(&response.preservation, FORMAT, policy) {
            return Ok(EncodedResponse {
                body,
                diagnostics: Vec::new(),
            });
        }
        if policy.preservation == crate::PreservationPolicy::Embed {
            return Err(TranslationError::LossyConversion(
                "Converse cannot carry the Switchyard preservation envelope".into(),
            ));
        }
        crate::codecs::responses::validate_response_output(response, FORMAT)?;
        let mut diagnostics = Vec::new();
        let output = response.first_output().ok_or_else(|| {
            TranslationError::LossyConversion(
                "Converse requires responses to contain at least one output".into(),
            )
        })?;
        if response.outputs.len() > 1 {
            push_lossy(
                &mut diagnostics,
                policy,
                "Converse can return only the first response candidate",
            )?;
        }
        let content = encode_blocks(
            &output.content,
            "$.output.message.content",
            Role::Assistant,
            &output.url_citations,
            &mut diagnostics,
            policy,
        )?;
        let mut body = response
            .extensions
            .fields
            .get(CONVERSE_NATIVE_FIELDS_KEY)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let reason = output.stop_reason.unwrap_or_else(|| {
            if output
                .content
                .iter()
                .any(|block| matches!(block, ContentBlock::ToolCall(_)))
            {
                StopReason::ToolUse
            } else {
                StopReason::EndTurn
            }
        });
        let native = body.get("stopReason").and_then(Value::as_str);
        let stop_reason = native
            .filter(|raw| decode_stop_reason(raw) == reason)
            .unwrap_or_else(|| encode_stop_reason(reason));
        body.insert("stopReason".into(), stop_reason.into());
        let mut wire_output = json!({"message":{"role":"assistant"}});
        wire_output["message"]["content"] = Value::Array(content);
        body.insert("output".into(), wire_output);
        body.insert(
            "usage".into(),
            encode_usage(&response.usage, &mut diagnostics, policy)?,
        );
        Ok(EncodedResponse {
            body: Value::Object(body),
            diagnostics,
        })
    }
}

pub fn decode_request(body: &Value, policy: &TranslationPolicy) -> Result<DecodedRequest> {
    AmazonConverseCodec.decode_request(body, policy)
}

pub fn encode_request(request: &LlmRequest, policy: &TranslationPolicy) -> Result<EncodedRequest> {
    AmazonConverseCodec.encode_request(request, policy)
}

pub fn decode_response(body: &Value, policy: &TranslationPolicy) -> Result<DecodedResponse> {
    AmazonConverseCodec.decode_response(body, policy)
}

// Visit schema positions only. Defaults, examples, and enum values are data.
const SCHEMA_MAPS: &[&str] = &[
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
];
const SCHEMA_ARRAYS: &[&str] = &["allOf", "anyOf", "oneOf", "prefixItems"];
const SCHEMA_CHILDREN: &[&str] = &["items", "contains", "not", "if", "then", "else"];

fn is_open_schema_object(schema: &Map<String, Value>) -> bool {
    if let Some(value) = schema.get("additionalProperties") {
        return value == true;
    }
    schema.get("type").is_some_and(|kind| {
        kind == "object"
            || kind
                .as_array()
                .is_some_and(|types| types.iter().any(|kind| kind == "object"))
    }) || schema.contains_key("properties")
        || schema.contains_key("patternProperties")
}

fn has_open_structured_output_object(schema: &Value) -> bool {
    let Some(schema) = schema.as_object() else {
        return false;
    };
    is_open_schema_object(schema)
        || SCHEMA_MAPS
            .iter()
            .filter_map(|key| schema.get(*key).and_then(Value::as_object))
            .flat_map(Map::values)
            .any(has_open_structured_output_object)
        || SCHEMA_ARRAYS
            .iter()
            .filter_map(|key| schema.get(*key).and_then(Value::as_array))
            .flatten()
            .any(has_open_structured_output_object)
        || SCHEMA_CHILDREN
            .iter()
            .filter_map(|key| schema.get(*key))
            .any(has_open_structured_output_object)
}

fn close_structured_output_objects(schema: &mut Value) {
    let Some(schema) = schema.as_object_mut() else {
        return;
    };
    if is_open_schema_object(schema) {
        schema.insert("additionalProperties".into(), Value::Bool(false));
    }
    for &key in SCHEMA_MAPS {
        if let Some(children) = schema.get_mut(key).and_then(Value::as_object_mut) {
            for child in children.values_mut() {
                close_structured_output_objects(child);
            }
        }
    }
    for &key in SCHEMA_ARRAYS {
        if let Some(children) = schema.get_mut(key).and_then(Value::as_array_mut) {
            for child in children {
                close_structured_output_objects(child);
            }
        }
    }
    for &key in SCHEMA_CHILDREN {
        if let Some(child) = schema.get_mut(key) {
            close_structured_output_objects(child);
        }
    }
}

fn decode_stop_reason(reason: &str) -> StopReason {
    match reason {
        "end_turn" => StopReason::EndTurn,
        "stop_sequence" => StopReason::StopSequence,
        "tool_use" => StopReason::ToolUse,
        "max_tokens" => StopReason::MaxTokens,
        "content_filtered" | "guardrail_intervened" => StopReason::ContentFilter,
        "malformed_model_output" | "malformed_tool_use" => StopReason::Error,
        _ => StopReason::Unknown,
    }
}

fn encode_stop_reason(reason: StopReason) -> &'static str {
    match reason {
        // Converse has no generic error or unknown reason. Without a native reason,
        // use end_turn to return the response without guessing why generation stopped.
        StopReason::EndTurn | StopReason::Error | StopReason::Unknown => "end_turn",
        StopReason::StopSequence => "stop_sequence",
        StopReason::ToolUse => "tool_use",
        StopReason::MaxTokens => "max_tokens",
        StopReason::ContentFilter => "content_filtered",
    }
}

pub fn encode_response(
    response: &AggLlmResponse,
    policy: &TranslationPolicy,
) -> Result<EncodedResponse> {
    AmazonConverseCodec.encode_response(response, policy)
}

fn encode_usage(
    usage: &Usage,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Value> {
    for (field, count) in [
        ("inputTokens", usage.input_tokens),
        ("outputTokens", usage.output_tokens),
        ("totalTokens", crate::codecs::common::total_tokens(usage)),
    ] {
        if count.is_none() {
            push_lossy(
                diagnostics,
                policy,
                format!("Using zero for missing Converse usage.{field}"),
            )?;
        }
    }
    Ok(usage_fields(usage))
}

fn decode_url_citations(
    blocks: &Value,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Vec<UrlCitation>> {
    let mut citations = Vec::new();
    let mut offset = 0;
    for (index, block) in blocks.as_array().into_iter().flatten().enumerate() {
        if let Some(text) = block["text"].as_str() {
            offset += text.chars().count();
        } else if let Some(cited) = block.get("citationsContent") {
            // A Converse citation applies to all generated text in this block.
            let start_index = offset;
            for part in cited["content"].as_array().into_iter().flatten() {
                if let Some(text) = part["text"].as_str() {
                    offset += text.chars().count();
                }
            }
            for (i, citation) in cited["citations"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                if let Some(url) = citation
                    .pointer("/location/web/url")
                    .and_then(Value::as_str)
                {
                    citations.push(UrlCitation {
                        start_index,
                        end_index: offset,
                        url: url.into(),
                        title: citation["title"].as_str().unwrap_or_default().into(),
                    });
                } else {
                    push_lossy(
                        diagnostics,
                        policy,
                        format!(
                            "Citation attribution at $.output.message.content[{index}].citationsContent.citations[{i}] has no representable web URL"
                        ),
                    )?;
                }
            }
        }
    }
    Ok(citations)
}

// Converse attaches citations to a whole block. Group sources with identical spans
// and split only the visible text; tool calls and other intervening blocks stay in order.
fn encode_url_citations(
    blocks: Vec<Value>,
    visible_indices: &[usize],
    citations: &[UrlCitation],
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Vec<Value>> {
    let mut spans = BTreeMap::new();
    for citation in citations {
        spans
            .entry((citation.start_index, citation.end_index))
            .or_insert_with(Vec::new)
            .push(json!({"location":{"web":{"url":citation.url}}, "title":citation.title}));
    }

    let mut spans = spans.into_iter().peekable();
    let mut encoded = Vec::new();
    let mut blocks = blocks.into_iter();
    let mut wire_index = 0;
    let mut offset = 0;
    for run in visible_indices.chunk_by(|a, b| *a + 1 == *b) {
        encoded.extend(blocks.by_ref().take(run[0] - wire_index));
        wire_index = run[0] + run.len();
        let text_blocks: Vec<_> = blocks.by_ref().take(run.len()).collect();
        let parts = text_blocks
            .iter()
            .map(|block| {
                block["text"].as_str().ok_or_else(|| {
                    TranslationError::Other(
                        "Expected a text block while encoding Converse citations".into(),
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let run_end = offset + parts.iter().map(|part| part.chars().count()).sum::<usize>();
        if spans.peek().is_none_or(|((start, _), _)| *start >= run_end) {
            encoded.extend(text_blocks);
            offset = run_end;
            continue;
        }
        let mut parts = parts.into_iter().peekable();
        let mut take_parts = |mut count: usize| {
            let mut result = Vec::new();
            while let Some(part) = parts.peek_mut().filter(|_| count > 0) {
                let end = part
                    .char_indices()
                    .nth(count)
                    .map_or(part.len(), |(byte, _)| byte);
                let (text, rest) = part.split_at(end);
                result.push(json!({"text":text}));
                count -= text.chars().count();
                if rest.is_empty() {
                    parts.next();
                } else {
                    *part = rest;
                }
            }
            result
        };
        while let Some(((start, end), sources)) = spans.next_if(|((start, _), _)| *start < run_end)
        {
            if start < offset || end < start || end > run_end {
                push_lossy(
                    diagnostics,
                    policy,
                    format!(
                        "Cannot attach URL citation span {start}..{end} to a Converse content block"
                    ),
                )?;
                continue;
            }
            encoded.extend(take_parts(start - offset));
            encoded.push(
                json!({"citationsContent":{"content":take_parts(end - start),"citations":sources}}),
            );
            offset = end;
        }
        encoded.extend(take_parts(run_end - offset));
        offset = run_end;
    }
    encoded.extend(blocks);
    for ((start, end), sources) in spans {
        if start == offset && end == offset {
            encoded.push(json!({"citationsContent":{"content":[],"citations":sources}}));
            continue;
        }
        push_lossy(
            diagnostics,
            policy,
            format!("URL citation span {start}..{end} is outside the Converse response text"),
        )?;
    }
    Ok(encoded)
}

fn encode_tools(
    request: &LlmRequest,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Option<Value>> {
    let allowed = allowed_function_tools(request)?;
    let (tools, choice) = allowed.as_ref().map_or(
        (request.tools.as_slice(), request.tool_choice.as_ref()),
        |(tools, choice)| (tools.as_slice(), Some(choice)),
    );
    if tools.is_empty() || choice == Some(&ToolChoice::None) {
        if crate::util::messages_have_tools(&request.messages) {
            return Err(TranslationError::LossyConversion(
                "Converse requires toolConfig for messages containing toolUse or toolResult. Provide tool definitions and allow tool use.".into(),
            ));
        }
        return Ok(None);
    }
    let mut definitions = Vec::new();
    let mut names = std::collections::HashSet::new();
    for (index, tool) in tools.iter().enumerate() {
        match tool {
            Tool::Function(f) => {
                if !names.insert(f.name.as_str()) {
                    return Err(TranslationError::InvalidValue {
                        path: "$.toolConfig.tools".to_string(),
                        message: format!("duplicate tool name: {:?}", f.name),
                    });
                }
                validate_tool_field_length(
                    &f.name,
                    format_args!("$.toolConfig.tools[{index}].toolSpec.name"),
                )?;
                if f.parameters.is_null() {
                    return Err(TranslationError::LossyConversion(format!(
                        "Converse tool {:?} has null parameters and requires an object input schema",
                        f.name
                    )));
                }
                let mut spec = json!({"name": f.name});
                let is_empty = f.parameters.as_object().is_some_and(Map::is_empty);
                spec["inputSchema"] = if is_empty {
                    json!({
                        "json": {
                            "type": "object",
                            "properties": {},
                            "additionalProperties": false
                        }
                    })
                } else {
                    json!({"json": f.parameters})
                };
                if let Some(description) = f.description.as_deref()
                    && !description.is_empty()
                {
                    spec["description"] = description.into();
                }
                if let Some(strict) = f.strict {
                    spec["strict"] = strict.into();
                }
                definitions.push(json!({"toolSpec":spec}));
            }
            Tool::Provider { provider, raw } if provider.as_str() == FORMAT.as_str() => {
                definitions.push(raw.clone())
            }
            _ => {
                return Err(TranslationError::LossyConversion(
                    "Converse cannot execute this provider tool".into(),
                ));
            }
        }
    }
    if request
        .extensions
        .fields
        .get("parallel_tool_calls")
        .and_then(Value::as_bool)
        == Some(false)
    {
        push_lossy(
            diagnostics,
            policy,
            "Converse cannot disable parallel tool calls",
        )?;
    }
    let mut config = json!({"tools":definitions});
    match choice {
        Some(ToolChoice::Auto) => config["toolChoice"] = json!({"auto":{}}),
        Some(ToolChoice::Required) => config["toolChoice"] = json!({"any":{}}),
        Some(ToolChoice::Tool { name }) => {
            validate_tool_field_length(name, "$.toolConfig.toolChoice.tool.name")?;
            config["toolChoice"] = json!({"tool":{"name":name}});
        }
        Some(ToolChoice::Raw(value)) => config["toolChoice"] = value.clone(),
        _ => {}
    }
    Ok(Some(config))
}

fn validate_tool_field_length(value: &str, path: impl Display) -> Result<()> {
    const MAX_LENGTH: usize = 64;
    if value.chars().nth(MAX_LENGTH).is_some() {
        return Err(TranslationError::InvalidValue {
            path: path.to_string(),
            message: format!("Converse allows at most {MAX_LENGTH} characters"),
        });
    }
    Ok(())
}

fn string_field(value: &Value, path: impl Display) -> Result<&str> {
    value.as_str().ok_or_else(|| TranslationError::InvalidType {
        path: path.to_string(),
        expected: "string",
    })
}

fn array_field(value: &Value, path: impl Display) -> Result<&[Value]> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| TranslationError::InvalidType {
            path: path.to_string(),
            expected: "array",
        })
}

fn decode_blocks(
    blocks: &Value,
    path: impl Display,
    in_tool_result: bool,
) -> Result<Vec<ContentBlock>> {
    let mut content = Vec::new();
    for (index, block) in array_field(blocks, &path)?.iter().enumerate() {
        let block_path = format_args!("{path}[{index}]");
        let decoded = if in_tool_result && let Some(value) = block.get("json") {
            ContentBlock::Text {
                text: value.to_string(),
            }
        } else if let Some(text) = block["text"].as_str() {
            ContentBlock::Text { text: text.into() }
        } else if let Some(media) = decode_media(block, block_path)? {
            media
        } else if let Some(call) = block
            .get("toolUse")
            .filter(|call| call.get("type").is_none_or(|kind| kind == "tool_use"))
        {
            ContentBlock::ToolCall(ToolCall {
                id: string_field(
                    &call["toolUseId"],
                    format_args!("{block_path}.toolUse.toolUseId"),
                )?
                .into(),
                name: string_field(&call["name"], format_args!("{block_path}.toolUse.name"))?
                    .into(),
                arguments: call["input"].clone(),
            })
        } else if let Some(result) = block
            .get("toolResult")
            .filter(|result| result.get("type").is_none())
        {
            ContentBlock::ToolResult(ToolResult {
                tool_call_id: string_field(
                    &result["toolUseId"],
                    format_args!("{block_path}.toolResult.toolUseId"),
                )?
                .into(),
                content: decode_blocks(
                    &result["content"],
                    format_args!("{block_path}.toolResult.content"),
                    true,
                )?,
                is_error: result["status"].as_str().map(|s| s == "error"),
            })
        } else if let Some(reasoning) = block.pointer("/reasoningContent/reasoningText") {
            ContentBlock::Reasoning {
                text: string_field(
                    &reasoning["text"],
                    format_args!("{block_path}.reasoningContent.reasoningText.text"),
                )?
                .into(),
                signature: reasoning["signature"].as_str().map(String::from),
                details: Vec::new(),
            }
        } else if let Some(cited) = block.get("citationsContent") {
            let Some(parts) = cited.get("content") else {
                continue;
            };
            let parts_path = format_args!("{block_path}.citationsContent.content");
            for (index, part) in array_field(parts, parts_path)?.iter().enumerate() {
                content.push(ContentBlock::Text {
                    text: string_field(&part["text"], format_args!("{parts_path}[{index}].text"))?
                        .into(),
                });
            }
            continue;
        } else {
            ContentBlock::Unknown {
                provider: FORMAT.into(),
                raw: block.clone(),
            }
        };
        content.push(decoded);
    }
    Ok(content)
}

fn encode_blocks(
    content: &[ContentBlock],
    path: impl Display,
    role: Role,
    url_citations: &[UrlCitation],
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Vec<Value>> {
    let mut blocks = Vec::new();
    let mut visible_indices = Vec::new();
    let mut omitted_hosted_output = false;
    for (index, block) in content.iter().enumerate() {
        let block_path = format_args!("{path}[{index}]");
        let wire = match block {
            ContentBlock::Text { text } => json!({"text":text}),
            ContentBlock::Refusal { text } => {
                push_lossy(
                    diagnostics,
                    policy,
                    "Converse encodes refusal content as text",
                )?;
                json!({"text":text})
            }
            ContentBlock::Unknown { provider, raw } => {
                if provider.as_str() == FORMAT.as_str() {
                    raw.clone()
                } else if role == Role::Assistant
                    && provider.as_str() == WireFormat::AnthropicMessages.as_str()
                    && raw["type"] == "redacted_thinking"
                    && let Some(data) = raw["data"].as_str()
                {
                    json!({"reasoningContent":{"redactedContent":data}})
                } else if role == Role::Assistant
                    && crate::codecs::responses::is_hosted_output_block(provider, raw)
                {
                    push_lossy(
                        diagnostics,
                        policy,
                        "Responses hosted output item omitted from Converse",
                    )?;
                    omitted_hosted_output = true;
                    continue;
                } else {
                    reject_responses_native_input_item(provider, raw, FORMAT)?;
                    if role == Role::System {
                        push_lossy(
                            diagnostics,
                            policy,
                            "Unsupported provider content omitted from Converse system instructions",
                        )?;
                        continue;
                    }
                    push_lossy(
                        diagnostics,
                        policy,
                        "Unknown content block encoded as text for Converse",
                    )?;
                    json!({"text": json_string(raw)})
                }
            }
            ContentBlock::ToolCall(call) if role == Role::Assistant => {
                validate_tool_field_length(&call.name, format_args!("{block_path}.toolUse.name"))?;
                validate_tool_field_length(
                    &call.id,
                    format_args!("{block_path}.toolUse.toolUseId"),
                )?;
                json!({"toolUse":{
                    "toolUseId":call.id, "name":call.name, "input":call.arguments
                }})
            }
            ContentBlock::ToolResult(result) if role == Role::User => {
                validate_tool_field_length(
                    &result.tool_call_id,
                    format_args!("{block_path}.toolResult.toolUseId"),
                )?;
                let mut values = Vec::new();
                for (index, part) in result.content.iter().enumerate() {
                    let value = match part {
                        ContentBlock::Text { text } => tool_result_text(text),
                        ContentBlock::Unknown { provider, raw }
                            if provider.as_str() == FORMAT.as_str() =>
                        {
                            raw.clone()
                        }
                        ContentBlock::Image { .. }
                        | ContentBlock::File { .. }
                        | ContentBlock::Video { .. } => encode_media(
                            part,
                            format_args!("{block_path}.content[{index}]"),
                            diagnostics,
                            policy,
                        )?,
                        _ => {
                            return Err(TranslationError::LossyConversion(
                                "Unsupported Converse tool result content".into(),
                            ));
                        }
                    };
                    values.push(value);
                }
                if values.is_empty() {
                    // Converse rejects tool results with an empty content array.
                    values.push(json!({"text":""}));
                }
                let mut value = json!({"toolUseId":result.tool_call_id, "content":values});
                if let Some(error) = result.is_error {
                    value["status"] = (if error { "error" } else { "success" }).into();
                }
                json!({"toolResult":value})
            }
            ContentBlock::Image { .. } | ContentBlock::File { .. } if role != Role::User => {
                return Err(TranslationError::LossyConversion(
                    "Converse accepts images and documents only in user messages".into(),
                ));
            }
            ContentBlock::Image { .. }
            | ContentBlock::File { .. }
            | ContentBlock::Audio { .. }
            | ContentBlock::Video { .. }
                if role != Role::System =>
            {
                encode_media(block, block_path, diagnostics, policy)?
            }
            ContentBlock::Reasoning {
                text,
                signature,
                details,
            } if role == Role::Assistant => {
                if !details.is_empty() {
                    push_lossy(
                        diagnostics,
                        policy,
                        "Converse cannot replay foreign reasoning details",
                    )?;
                    if text.is_empty() {
                        continue;
                    }
                }
                let mut reasoning = json!({"text":text});
                if let Some(signature) = signature {
                    reasoning["signature"] = signature.clone().into();
                }
                json!({"reasoningContent":{"reasoningText":reasoning}})
            }
            _ => {
                return Err(TranslationError::LossyConversion(format!(
                    "Unsupported content in a Converse {role} message"
                )));
            }
        };
        if !url_citations.is_empty()
            && matches!(
                block,
                ContentBlock::Text { .. } | ContentBlock::Refusal { .. }
            )
        {
            // Text synthesized from an unknown block is outside the IR citation offsets.
            visible_indices.push(blocks.len());
        }
        blocks.push(wire);
    }
    if blocks.iter().any(|block| block.get("document").is_some())
        && !blocks.iter().any(|block| block.get("text").is_some())
    {
        return Err(TranslationError::LossyConversion(
            "A Converse document needs accompanying text in the same message".into(),
        ));
    }
    if blocks.is_empty() && !content.is_empty() {
        if omitted_hosted_output {
            blocks.push(json!({"text": ""}));
        } else {
            return Err(TranslationError::LossyConversion(
                "None of the content blocks could be represented in Converse".into(),
            ));
        }
    }
    if !url_citations.is_empty() {
        blocks =
            encode_url_citations(blocks, &visible_indices, url_citations, diagnostics, policy)?;
    }
    Ok(blocks)
}

// Converse supports a `json` content block, none of the other supported wire formats do.
// Encode text that parses as a JSON object or array as a `json` block. Keep all other text as `text`.
fn tool_result_text(text: &str) -> Value {
    if text.trim_start().starts_with(['{', '['])
        && let Ok(value) = serde_json::from_str::<Value>(text)
    {
        return json!({"json":value});
    }
    json!({"text":text})
}

const DOCUMENTS: &[(&str, &str)] = &[
    ("pdf", "application/pdf"),
    ("txt", "text/plain"),
    ("csv", "text/csv"),
    ("md", "text/markdown"),
    ("html", "text/html"),
    ("doc", "application/msword"),
    (
        "docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    ("xls", "application/vnd.ms-excel"),
    (
        "xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ),
];
const IMAGES: &[(&str, &str)] = &[
    ("png", "image/png"),
    ("jpeg", "image/jpeg"),
    ("gif", "image/gif"),
    ("webp", "image/webp"),
];
const AUDIO: &[(&str, &str)] = &[
    ("mp3", "audio/mpeg"),
    ("wav", "audio/wav"),
    ("flac", "audio/flac"),
    ("ogg", "audio/ogg"),
    ("opus", "audio/opus"),
    ("aac", "audio/aac"),
    ("mp4", "audio/mp4"),
    ("webm", "audio/webm"),
    ("mkv", "audio/x-matroska"),
    ("mka", "audio/x-matroska"),
    ("x-aac", "audio/x-aac"),
    ("m4a", "audio/x-m4a"),
    ("mpeg", "audio/mpeg"),
    ("mpga", "audio/mpeg"),
    ("pcm", "audio/pcm"),
];
const VIDEO: &[(&str, &str)] = &[
    ("mp4", "video/mp4"),
    ("mov", "video/quicktime"),
    ("webm", "video/webm"),
    ("mkv", "video/x-matroska"),
    ("flv", "video/x-flv"),
    ("mpeg", "video/mpeg"),
    ("mpg", "video/mpeg"),
    ("wmv", "video/x-ms-wmv"),
    ("three_gp", "video/3gpp"),
];

fn mime<'a>(formats: &'a [(&str, &str)], format: &str) -> Option<&'a str> {
    formats
        .iter()
        .find(|(format_name, _)| *format_name == format)
        .map(|(_, media_type)| *media_type)
}

fn format_for<'a>(formats: &'a [(&str, &str)], mime: &str) -> Result<&'a str> {
    formats
        .iter()
        .find(|(_, media_type)| *media_type == mime)
        .map(|(format_name, _)| *format_name)
        .ok_or_else(|| {
            TranslationError::LossyConversion(format!("Unsupported Converse media type: {mime}"))
        })
}

fn inline_image_source(image: &Value) -> Option<ImageSource> {
    Some(ImageSource::Base64 {
        media_type: Some(mime(IMAGES, image["format"].as_str()?)?.into()),
        data: image.pointer("/source/bytes")?.as_str()?.into(),
    })
}

fn decode_media(block: &Value, path: impl Display) -> Result<Option<ContentBlock>> {
    if let Some(image) = block.get("image") {
        return Ok(Some(ContentBlock::Image {
            // TODO: represent S3 URLs when ImageSource::Url can retain the format and bucket owner.
            source: inline_image_source(image).unwrap_or_else(|| ImageSource::Raw(block.clone())),
        }));
    }
    for (kind, formats) in [("audio", AUDIO), ("video", VIDEO)] {
        if let Some(media) = block.get(kind) {
            // Keep ambiguous audio formats raw so rebuilding preserves the original format.
            // A filename or extension on MediaSource::Base64 would let it retain that distinction.
            let unique_audio_format =
                |mime: &str| AUDIO.iter().filter(|(_, ty)| *ty == mime).count() == 1;
            let source = match (
                media.pointer("/source/bytes").and_then(Value::as_str),
                media["format"].as_str().and_then(|f| mime(formats, f)),
            ) {
                (Some(data), Some(mime)) if kind != "audio" || unique_audio_format(mime) => {
                    MediaSource::Base64 {
                        media_type: Some(mime.into()),
                        data: data.into(),
                    }
                }
                _ => MediaSource::Raw(block.clone()),
            };
            return Ok(Some(if kind == "audio" {
                ContentBlock::Audio { source }
            } else {
                ContentBlock::Video { source }
            }));
        }
    }
    if let Some(doc) = block.get("document") {
        let name = string_field(&doc["name"], format_args!("{path}.document.name"))?;
        let source = &doc["source"];
        let format = doc["format"]
            .as_str()
            .or_else(|| source.get("text").map(|_| "txt"));
        let citations = doc["citations"]["enabled"].as_bool();
        let context = doc["context"].as_str().map(str::to_owned);
        let location = &source["s3Location"];
        let file = if let Some(url) = location["uri"].as_str() {
            let format = format.or_else(|| {
                url_filename(url)
                    .as_deref()
                    .and_then(supported_document_extension)
            });
            FileSource::FileUrl {
                url: url.to_owned(),
                filename: Some(format.map_or_else(|| name.to_owned(), |f| format!("{name}.{f}"))),
                citations,
                context,
                extensions: location
                    .get("bucketOwner")
                    .map(|owner| file_extensions(FORMAT, json!({"bucket_owner": owner}))),
            }
        } else if let Some((format, mime)) = format.and_then(|f| mime(DOCUMENTS, f).map(|m| (f, m)))
            && let Some(data) = source["bytes"].as_str().map(Cow::Borrowed).or_else(|| {
                source["text"]
                    .as_str()
                    .map(|text| Cow::Owned(STANDARD.encode(text)))
            })
        {
            FileSource::FileData {
                filename: Some(format!("{name}.{format}")),
                citations,
                context,
                data: format!("data:{mime};base64,{data}"),
                extensions: None,
            }
        } else {
            FileSource::Raw(block.clone())
        };
        return Ok(Some(ContentBlock::File { source: file }));
    }
    Ok(None)
}

// Converse's `DocumentBlock.format` is optional. When supplied, it must be one of
// the values listed in https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_DocumentBlock.html
pub(in crate::codecs) fn supported_document_extension(filename: &str) -> Option<&'static str> {
    let (_, ext) = filename.rsplit_once('.')?;
    DOCUMENTS
        .iter()
        .find(|(f, _)| f.eq_ignore_ascii_case(ext))
        .map(|(f, _)| *f)
}

fn document_name(filename: &str, format: &str) -> String {
    // A document title may contain periods without a matching file extension.
    let stem = match filename.rsplit_once('.') {
        Some((stem, ext)) if ext.eq_ignore_ascii_case(format) => stem,
        _ => filename,
    };
    let name: String = stem
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || "-()[]".contains(c) {
                c
            } else {
                ' '
            }
        })
        .collect();
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    if name.is_empty() {
        return "document".into();
    }
    let mut name: String = name.chars().take(200).collect();
    name.truncate(name.trim_end().len());
    name
}

pub(in crate::codecs) fn s3_document(
    url: &str,
    filename: &str,
    format: &str,
    owner: Option<&str>,
) -> Value {
    let mut location = json!({"uri": url});
    if let Some(owner) = owner {
        location["bucketOwner"] = owner.into();
    }
    json!({"document": {
        "name": document_name(filename, format),
        "format": format,
        "source": {"s3Location": location},
    }})
}

fn encode_media(
    block: &ContentBlock,
    path: impl Display,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Value> {
    match block {
        ContentBlock::Image { source } => {
            let image = encode_image(source)?;
            if matches!(
                source,
                ImageSource::Url {
                    detail: Some(_),
                    ..
                }
            ) {
                push_lossy(
                    diagnostics,
                    policy,
                    "Converse does not support image detail levels",
                )?;
            }
            Ok(image)
        }
        ContentBlock::Audio { source } => encode_av("audio", AUDIO, source, path),
        ContentBlock::Video { source } => encode_av("video", VIDEO, source, path),
        ContentBlock::File {
            source: FileSource::Raw(raw),
        } if raw.get("document").is_some() => Ok(raw.clone()),
        ContentBlock::File {
            source: file @ FileSource::FileUrl { .. },
        } => encode_file_url(file, FORMAT, diagnostics, policy),
        ContentBlock::File {
            source:
                FileSource::FileData {
                    data,
                    filename,
                    citations,
                    context,
                    extensions,
                },
        } => {
            openai_file_detail_for_target(extensions.as_ref(), FORMAT, diagnostics, policy)?;
            let filename = filename.as_deref().unwrap_or("document");
            let (format, bytes) = if let Some((mime, data)) = split_base64_data_uri(data) {
                (format_for(DOCUMENTS, mime)?, data)
            } else if !data.starts_with("data:")
                && let Some(format) = supported_document_extension(filename)
            {
                (format, data.as_str())
            } else {
                return Err(unsupported_media_source("document"));
            };
            let mut block = json!({"document": {
                "name": document_name(filename, format),
                "format": format,
            }});
            let document = &mut block["document"];
            // In Converse a request containing a base64 encoded text document
            // with citations enabled will fail.
            if format == "txt" && *citations == Some(true) {
                document["source"]["text"] = decode_base64_text_document(bytes)?.into();
            } else {
                document["source"]["bytes"] = bytes.into();
            }
            encode_document_options(document, *citations, context.as_deref());
            Ok(block)
        }
        ContentBlock::File { .. } => Err(unsupported_media_source("document")),
        _ => unreachable!("expected a media block"),
    }
}

fn encode_image(source: &ImageSource) -> Result<Value> {
    match source {
        ImageSource::Raw(raw) if raw.get("image").is_some() => Ok(raw.clone()),
        ImageSource::Url { url, .. } => inline_image_part(url),
        ImageSource::Base64 {
            media_type: Some(mime),
            data,
        } if !mime.is_empty() && !mime.contains([';', ',']) && !data.contains('%') => {
            inline_image_bytes(mime, data)
        }
        _ => {
            let payload = image_payload(source).ok_or_else(|| unsupported_media_source("image"))?;
            inline_image_part(&payload.url)
        }
    }
}

pub(crate) fn inline_image_part(url: &str) -> Result<Value> {
    let (mime, data) =
        split_base64_data_uri(url).ok_or_else(|| unsupported_media_source("image"))?;
    inline_image_bytes(mime, data)
}

fn inline_image_bytes(mime: &str, data: &str) -> Result<Value> {
    Ok(json!({"image":{"format":format_for(IMAGES, mime)?, "source":{"bytes":data}}}))
}

fn unsupported_media_source(kind: &str) -> TranslationError {
    TranslationError::LossyConversion(format!(
        "Converse requires inline {kind} data or a native S3 source"
    ))
}

fn encode_av(
    kind: &str,
    formats: &[(&str, &str)],
    source: &MediaSource,
    path: impl Display,
) -> Result<Value> {
    let (mime, bytes) = match source {
        MediaSource::Raw(raw) if raw.get(kind).is_some() => return Ok(raw.clone()),
        MediaSource::Raw(raw) if kind == "audio" && raw["type"] == "input_audio" => {
            let data = &raw["input_audio"];
            let format = string_field(
                &data["format"],
                format_args!("{path}.source.data.input_audio.format"),
            )?;
            (
                self::mime(formats, format).ok_or_else(|| unsupported_media_source(kind))?,
                string_field(
                    &data["data"],
                    format_args!("{path}.source.data.input_audio.data"),
                )?,
            )
        }
        MediaSource::Url { url, .. } => {
            split_base64_data_uri(url).ok_or_else(|| unsupported_media_source(kind))?
        }
        MediaSource::Base64 {
            media_type: Some(mime),
            data,
        } => (mime.as_str(), data.as_str()),
        _ => return Err(unsupported_media_source(kind)),
    };
    Ok(json!({(kind):{"format":format_for(formats,mime)?,"source":{"bytes":bytes}}}))
}
