// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{DEFAULT_TEMPERATURE, DEFAULT_TOP_P, MAX_TEMPERATURE};
use crate::codecs::{
    DecodedRequest, DecodedResponse, EncodedRequest, EncodedResponse, FormatCodec, common,
};
use crate::diagnostic::TranslationDiagnostic;
use crate::error::{Result, TranslationError};
use crate::format::{FormatId, WireFormat};
use crate::llm::*;
use crate::policy::{DeterministicIdPolicy, TranslationPolicy};
use crate::util;
use serde_json::{Value, json};
use switchyard_protocol::MAX_IR_TEMPERATURE;

mod blocks;
mod options;

const FORMAT: WireFormat = WireFormat::AnthropicMessages;

struct Conversion<'a> {
    policy: &'a TranslationPolicy,
    diagnostics: Vec<TranslationDiagnostic>,
}

impl<'a> Conversion<'a> {
    fn new(policy: &'a TranslationPolicy) -> Self {
        Self {
            policy,
            diagnostics: Vec::new(),
        }
    }

    fn loss(&mut self, message: impl Into<String>) -> Result<()> {
        util::push_lossy(&mut self.diagnostics, self.policy, message)
    }
}

fn invalid(path: &str, message: impl Into<String>) -> TranslationError {
    TranslationError::InvalidValue {
        path: path.into(),
        message: message.into(),
    }
}

fn string(field: &Value) -> Option<String> {
    field.as_str().map(str::to_owned)
}

pub struct AnthropicMessagesCodec;

impl FormatCodec for AnthropicMessagesCodec {
    fn format(&self) -> FormatId {
        FORMAT.into()
    }

    fn decode_response(&self, body: &Value, policy: &TranslationPolicy) -> Result<DecodedResponse> {
        let fields = util::object(body, "$")?;
        let defaults = TranslationPolicy::default();
        let mut content = Vec::new();
        if let Some(parts) = body["content"].as_array() {
            for (i, part) in parts.iter().enumerate() {
                if let Some(decoded) = blocks::read(part, i + 1, &defaults) {
                    content.push(decoded);
                }
            }
        }
        let stop = match body["stop_reason"].as_str() {
            Some("refusal") => {
                content.push(ContentBlock::Refusal {
                    text: decode_anthropic_refusal(body.get("stop_details")),
                });
                StopReason::ContentFilter
            }
            Some("tool_use") => StopReason::ToolUse,
            Some("max_tokens") => StopReason::MaxTokens,
            None | Some("end_turn") => StopReason::EndTurn,
            _ => StopReason::Unknown,
        };
        blocks::ensure_content(&mut content);
        let response = AggLlmResponse {
            usage: options::read_usage(&body["usage"]),
            id: string(&body["id"]),
            model: string(&body["model"]),
            preservation: util::capture_response_preservation(FORMAT, body, policy),
            extensions: ProviderExtensions {
                fields: common::provider_extensions(
                    fields,
                    &[
                        "usage",
                        "stop_details",
                        "stop_reason",
                        "content",
                        "model",
                        "role",
                        "type",
                        "id",
                    ],
                ),
            },
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                url_citations: vec![],
                stop_reason: Some(stop),
                content,
            }],
        };
        Ok(DecodedResponse {
            diagnostics: vec![],
            response,
        })
    }

    fn encode_response(
        &self,
        response: &AggLlmResponse,
        policy: &TranslationPolicy,
    ) -> Result<EncodedResponse> {
        crate::codecs::responses::validate_response_output(response, FORMAT)?;
        let body = match util::exact_preserved_response(&response.preservation, FORMAT, policy) {
            Some(preserved) => preserved,
            None => {
                let output = response.first_output();
                let mut refusal = None;
                let content = blocks::write_response(
                    output.map_or(&[][..], |o| o.content.as_slice()),
                    &mut refusal,
                )?;
                let stop = match (refusal.is_some(), output.and_then(|o| o.stop_reason)) {
                    (true, _) | (_, Some(StopReason::ContentFilter)) => "refusal",
                    (_, Some(StopReason::ToolUse)) => "tool_use",
                    (_, Some(StopReason::MaxTokens)) => "max_tokens",
                    _ => "end_turn",
                };
                let details = (stop == "refusal")
                    .then(|| json!({"explanation":refusal,"category":null,"type":"refusal"}));
                let message = json!({
                    "type":"message", "role":"assistant", "id":response.id.as_deref().unwrap_or("msg_switchyard"),
                    "model":response.model.as_deref().unwrap_or("unknown"), "content":content,
                    "stop_reason":stop, "stop_sequence":null, "stop_details":details,
                    "usage":options::write_usage(&response.usage)
                });
                util::embed_preservation(message, &response.preservation, policy)
            }
        };
        Ok(EncodedResponse {
            diagnostics: vec![],
            body,
        })
    }

    fn decode_request(&self, body: &Value, policy: &TranslationPolicy) -> Result<DecodedRequest> {
        let fields = util::object(body, "$")?;
        if !body["fallbacks"].is_null() && !body["fallback_credit_token"].is_null() {
            return Err(invalid(
                "$.fallback_credit_token",
                "fallback_credit_token cannot be combined with fallbacks",
            ));
        }
        let mut cx = Conversion::new(policy);
        let max_output_tokens = fields
            .get("max_tokens")
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| invalid("$.max_tokens", "expected a non-negative integer"))
            })
            .transpose()?;
        let format = cx.read_format(body)?;
        let mut request = LlmRequest {
            model: string(&body["model"]).filter(|m| !m.is_empty()),
            output: OutputParams {
                max_output_tokens,
                is_schema_enforced: format.as_ref().map(|_| true),
                response_format: format,
            },
            sampling: SamplingParams {
                top_k: body["top_k"].as_i64(),
                top_p: body["top_p"].as_f64(),
                temperature: body["temperature"]
                    .as_f64()
                    .map(|n| common::scale_temperature(n, MAX_TEMPERATURE, MAX_IR_TEMPERATURE)),
            },
            reasoning: ReasoningParams {
                effort: string(&body["output_config"]["effort"]),
                raw: fields.get("thinking").cloned(),
            },
            stream: body["stream"].as_bool() == Some(true),
            preservation: util::capture_request_preservation(FORMAT, body, policy),
            ..Default::default()
        };
        let system = blocks::read_system(&body["system"])?;
        if !system.is_empty() {
            request.instructions.push(InstructionBlock {
                content: system,
                role: Role::System,
            });
        }
        if let Some(value) = body.get("messages") {
            let items = value
                .as_array()
                .ok_or_else(|| TranslationError::InvalidType {
                    path: "$.messages".into(),
                    expected: "array",
                })?;
            for (index, message) in items.iter().enumerate() {
                if !message.is_object() {
                    cx.loss(format!(
                        "Anthropic message at index {index} is not an object"
                    ))?;
                    continue;
                }
                let role = match message["role"].as_str() {
                    Some("assistant") => Role::Assistant,
                    Some(name) if !common::is_known_role_name(name) => {
                        return Err(TranslationError::unsupported_role(
                            format!("$.messages[{index}].role"),
                            name,
                        ));
                    }
                    _ => Role::User,
                };
                let content = cx.read_message(&message["content"], request.messages.len() + 1)?;
                request.messages.push(Message::new(role, content));
            }
        }
        request.tools = options::read_tools(&body["tools"]);
        request.tool_choice = fields.get("tool_choice").map(options::read_choice);
        let mut extras = common::provider_extensions(
            fields,
            &[
                "system",
                "messages",
                "tools",
                "tool_choice",
                "model",
                "thinking",
                "stream",
                "max_tokens",
                "output_config",
                "output_format",
                "temperature",
                "top_p",
                "top_k",
                "safety_identifier",
            ],
        );
        if let Some(disabled) = body["tool_choice"]["disable_parallel_tool_use"].as_bool() {
            extras.insert("parallel_tool_calls".into(), json!(!disabled));
        }
        extras.insert(ANTHROPIC_REQUEST_KEY.into(), json!(true));
        request.extensions.fields = extras;
        Ok(DecodedRequest {
            request,
            diagnostics: cx.diagnostics,
        })
    }

    fn encode_request(
        &self,
        request: &LlmRequest,
        policy: &TranslationPolicy,
    ) -> Result<EncodedRequest> {
        let mut cx = Conversion::new(policy);
        let body = match util::exact_preserved_request(&request.preservation, FORMAT, policy) {
            Some(preserved) => preserved,
            None => {
                util::validate_request_capabilities(request, &mut cx.diagnostics, policy)?;
                let allowed = common::allowed_function_tools(request)?;
                let (tools, choice) = match &allowed {
                    Some((list, mode)) => (list.as_slice(), Some(mode)),
                    None => (request.tools.as_slice(), request.tool_choice.as_ref()),
                };
                let mut result = json!({});
                if let Some(model) = &request.model {
                    result["model"] = json!(model);
                }
                cx.write_history(request, &mut result)?;
                options::write_tools(
                    &mut result,
                    tools,
                    choice,
                    request
                        .extensions
                        .fields
                        .get("parallel_tool_calls")
                        .and_then(Value::as_bool),
                )?;
                cx.write_settings(request, &mut result)?;
                util::embed_preservation(result, &request.preservation, policy)
            }
        };
        Ok(EncodedRequest {
            diagnostics: cx.diagnostics,
            body,
        })
    }
}

pub(super) fn decode_anthropic_refusal(details: Option<&Value>) -> String {
    ["category", "explanation"]
        .iter()
        .filter_map(|key| details?.get(*key)?.as_str())
        .collect::<Vec<_>>()
        .join(": ")
}
