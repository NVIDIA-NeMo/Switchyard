// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Amazon Bedrock ConverseStream framing and event translation.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use async_stream::try_stream;
use aws_smithy_eventstream::frame::{DecodedFrame, MessageFrameDecoder, write_message_to};
use aws_smithy_types::event_stream;
use futures::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use switchyard_protocol::LlmClientError;

use super::{decode_usage, new_response_id, usage_fields};
use crate::codecs::stream::{StreamCodec, StreamTranslationState};
use crate::format::{FormatId, WireFormat};
use crate::{ContentBlockKind, LlmResponseChunk};

/// Tracks source blocks and destination blocks independently during translation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ConverseStreamState {
    // Track unsupported blocks by index and skip their deltas until the block stops.
    // The streaming IR cannot represent a server-side tool call. A client would
    // interpret a ToolCallDelta for its arguments as a request to run the tool locally.
    opaque_blocks: BTreeSet<usize>,
    // Each reasoning signature belongs to the text from its own source block.
    reasoning_blocks: BTreeMap<usize, usize>,
    // Destination indices still owed a stop, including replayed blocks with no IR equivalent.
    open_blocks: BTreeSet<usize>,
}

/// Streaming codec for the Amazon Bedrock Converse operation.
pub struct AmazonConverseStreamCodec;

impl StreamCodec for AmazonConverseStreamCodec {
    fn format(&self) -> FormatId {
        WireFormat::AmazonConverse.into()
    }

    fn is_terminal_event(&self, event: &Value) -> bool {
        event.get("messageStop").is_some()
    }

    fn sse_done_is_terminal(&self) -> bool {
        false
    }

    fn stamp_streamed_response_model(&self, _: &mut Value, _: &str) {}

    fn decode_event(
        &self,
        state: &mut StreamTranslationState,
        event: &Value,
    ) -> Vec<LlmResponseChunk> {
        let Some((kind, data)) = event.as_object().and_then(|obj| obj.iter().next()) else {
            return vec![LlmResponseChunk::DecodeError {
                message: "expected a Converse event object".into(),
            }];
        };
        let index = data["contentBlockIndex"].as_u64().unwrap_or_default() as usize;
        let chunk = match kind.as_str() {
            "messageStart" => LlmResponseChunk::MessageStart {
                id: Some(new_response_id()),
                model: None,
            },
            "contentBlockStart" => {
                let start = &data["start"];
                let tool = &start["toolUse"];
                if tool.is_object() && tool["type"].as_str().is_none_or(|t| t == "tool_use") {
                    LlmResponseChunk::ToolCallDelta {
                        index,
                        id: tool["toolUseId"].as_str().map(str::to_owned),
                        name: tool["name"].as_str().map(str::to_owned),
                        arguments_delta: None,
                    }
                } else {
                    if start.as_object().is_some_and(|s| !s.is_empty()) {
                        state.converse.opaque_blocks.insert(index);
                    }
                    return vec![];
                }
            }
            "contentBlockDelta" if !state.converse.opaque_blocks.contains(&index) => {
                let delta = &data["delta"];
                if let Some(text) = delta["text"].as_str() {
                    LlmResponseChunk::TextDelta {
                        index,
                        text: text.into(),
                    }
                } else if let Some(text) = delta["reasoningContent"]["text"].as_str() {
                    LlmResponseChunk::ReasoningDelta {
                        index,
                        text: text.into(),
                    }
                } else if let Some(signature) = delta["reasoningContent"]["signature"].as_str() {
                    LlmResponseChunk::ReasoningDetailsDelta {
                        index,
                        text: String::new(),
                        details: vec![
                            json!({"type":"anthropic.signature_delta","signature":signature}),
                        ],
                    }
                } else if let Some(input) = delta["toolUse"]["input"].as_str() {
                    LlmResponseChunk::ToolCallDelta {
                        index,
                        id: None,
                        name: None,
                        arguments_delta: Some(input.into()),
                    }
                } else {
                    return vec![];
                }
            }
            "contentBlockStop" => {
                state.converse.opaque_blocks.remove(&index);
                let Some(kind) = state.decoded_blocks.remove(&index) else {
                    return vec![];
                };
                LlmResponseChunk::ContentBlockStop { kind, index }
            }
            "messageStop" => {
                let reason = data["stopReason"].as_str().map(|reason| {
                    match reason {
                        "content_filtered" | "guardrail_intervened" => "content_filter",
                        other => other,
                    }
                    .to_owned()
                });
                LlmResponseChunk::MessageStop { reason }
            }
            "metadata" => match data.get("usage") {
                Some(usage) => LlmResponseChunk::Usage(decode_usage(usage)),
                None => return vec![],
            },
            kind if kind == "error" || kind.ends_with("Exception") => {
                LlmResponseChunk::StreamError {
                    message: format!(
                        "{}: {}",
                        data["code"].as_str().unwrap_or(kind),
                        data["message"].as_str().unwrap_or("upstream stream error")
                    ),
                }
            }
            _ => return vec![],
        };
        // Only tool calls have a native start. Text and reasoning begin with a delta.
        let block_kind = match chunk {
            LlmResponseChunk::ToolCallDelta { .. } => ContentBlockKind::ToolCall,
            LlmResponseChunk::TextDelta { .. } => ContentBlockKind::Text,
            LlmResponseChunk::ReasoningDelta { .. }
            | LlmResponseChunk::ReasoningDetailsDelta { .. } => ContentBlockKind::Reasoning,
            _ => return vec![chunk],
        };
        state.decoded_blocks.insert(index, block_kind);
        if kind == "contentBlockStart" {
            return vec![
                LlmResponseChunk::ContentBlockStart {
                    kind: block_kind,
                    index,
                },
                chunk,
            ];
        }
        vec![chunk]
    }

    fn encode_event(
        &self,
        state: &mut StreamTranslationState,
        event: LlmResponseChunk,
    ) -> Vec<Value> {
        let mut out = Vec::new();
        if state.errored {
            return out;
        }
        match event {
            LlmResponseChunk::StreamError { message }
            | LlmResponseChunk::DecodeError { message } => {
                fail_message(state, &mut out, &message);
            }
            LlmResponseChunk::Usage(usage) => {
                state.usage = usage;
                state.saw_backend_usage = true;
            }
            _ if state.finished => {}
            LlmResponseChunk::MessageStart { .. } => start_message(state, &mut out),
            // A tool start needs its ID and name. All blocks open on the first usable delta.
            LlmResponseChunk::ContentBlockStart { .. } => {}
            LlmResponseChunk::ContentBlockStop { kind, index } => {
                let destination = match kind {
                    ContentBlockKind::Text if state.text_source_index == Some(index) => {
                        state.text_source_index = None;
                        state.text_block_index.take()
                    }
                    ContentBlockKind::Text => None,
                    ContentBlockKind::Reasoning => state.converse.reasoning_blocks.remove(&index),
                    ContentBlockKind::ToolCall => state
                        .tool_states
                        .get(&index)
                        .and_then(|tool| tool.content_index),
                };
                if let Some(index) = destination
                    && state.converse.open_blocks.remove(&index)
                {
                    out.push(json!({"contentBlockStop":{"contentBlockIndex":index}}));
                }
            }
            LlmResponseChunk::TextDelta { ref text, .. }
            | LlmResponseChunk::RefusalDelta { ref text, .. } => {
                emit_block_delta(state, &mut out, &event, json!({"text":text}));
            }
            LlmResponseChunk::ReasoningDelta { ref text, .. } => {
                emit_block_delta(
                    state,
                    &mut out,
                    &event,
                    json!({"reasoningContent":{"text":text}}),
                );
            }
            LlmResponseChunk::ReasoningDetailsDelta {
                ref details,
                ref text,
                ..
            } => {
                if !text.is_empty() {
                    emit_block_delta(
                        state,
                        &mut out,
                        &event,
                        json!({"reasoningContent":{"text":text}}),
                    );
                }
                for detail in details {
                    if detail["type"] == "anthropic.signature_delta"
                        && let Some(s) = detail["signature"].as_str()
                    {
                        emit_block_delta(
                            state,
                            &mut out,
                            &event,
                            json!({"reasoningContent":{"signature":s}}),
                        );
                    }
                }
            }
            LlmResponseChunk::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            } => {
                start_message(state, &mut out);
                let tool = state.tool_states.entry(index).or_default();
                let content_index = if let Some(index) = tool.content_index {
                    index
                } else {
                    if id.is_some() {
                        tool.id = id;
                    }
                    if name.is_some() {
                        tool.name = name;
                    }
                    let (Some(id), Some(name)) = (&tool.id, &tool.name) else {
                        if let Some(input) = arguments_delta {
                            tool.pending_arguments.push_str(&input);
                        }
                        return out;
                    };
                    let index = state.next_content_index;
                    state.next_content_index += 1;
                    tool.content_index = Some(index);
                    state.converse.open_blocks.insert(index);
                    out.push(json!({"contentBlockStart":{"contentBlockIndex":index,
                        "start":{"toolUse":{"toolUseId":id,"name":name}}}}));
                    if !tool.pending_arguments.is_empty() {
                        let input = std::mem::take(&mut tool.pending_arguments);
                        out.push(delta_event(index, json!({"toolUse":{"input":input}})));
                    }
                    index
                };
                if let Some(input) = arguments_delta {
                    out.push(delta_event(
                        content_index,
                        json!({"toolUse":{"input":input}}),
                    ));
                }
            }
            LlmResponseChunk::MessageStop { reason } => {
                stop_message(state, &mut out, reason.as_deref());
            }
        }
        out
    }

    fn observe_replayed_event(
        &self,
        state: &mut StreamTranslationState,
        raw: &Value,
        normalized: Vec<LlmResponseChunk>,
    ) {
        if let Some(data) = raw
            .get("contentBlockStart")
            .or_else(|| raw.get("contentBlockDelta"))
        {
            let index = data["contentBlockIndex"].as_u64().unwrap_or_default() as usize;
            state.next_content_index = state.next_content_index.max(index + 1);
            state.converse.open_blocks.insert(index);
            if data["start"]["toolUse"].is_object() || data["delta"]["toolUse"].is_object() {
                state.tool_states.entry(index).or_default().content_index = Some(index);
            } else if data["delta"]["text"].is_string() {
                state.text_block_index.get_or_insert(index);
                state.text_source_index = Some(index);
            } else if data["delta"]["reasoningContent"].is_object() {
                state.converse.reasoning_blocks.insert(index, index);
            }
        } else if let Some(index) = raw["contentBlockStop"]["contentBlockIndex"].as_u64() {
            let index = index as usize;
            state.converse.open_blocks.remove(&index);
            if state.text_block_index == Some(index) {
                state.text_block_index = None;
                state.text_source_index = None;
            }
            state.converse.reasoning_blocks.remove(&index);
            state.tool_states.remove(&index);
        }
        state.emitted_message_start |= raw.get("messageStart").is_some();
        state.finished |= self.is_terminal_event(raw);
        if raw.get("metadata").is_some() {
            state.saw_backend_usage = false;
        }
        state.errored |= normalized
            .iter()
            .any(|c| matches!(c, LlmResponseChunk::StreamError { .. }));
    }

    fn finish(&self, state: &mut StreamTranslationState) -> Vec<Value> {
        let mut out = Vec::new();
        if !state.finished && !state.errored {
            stop_message(state, &mut out, None);
        }
        if !state.errored && std::mem::take(&mut state.saw_backend_usage) {
            out.push(json!({"metadata":{"usage":usage_fields(&state.usage)}}));
        }
        out
    }
}

fn start_message(state: &mut StreamTranslationState, out: &mut Vec<Value>) {
    if !state.emitted_message_start {
        out.push(json!({"messageStart":{"role":"assistant"}}));
        state.emitted_message_start = true;
    }
}

fn delta_event(index: usize, body: Value) -> Value {
    let mut event = json!({"contentBlockDelta":{"contentBlockIndex":index}});
    event["contentBlockDelta"]["delta"] = body;
    event
}

fn emit_block_delta(
    state: &mut StreamTranslationState,
    out: &mut Vec<Value>,
    event: &LlmResponseChunk,
    body: Value,
) {
    let open_block = || {
        let index = state.next_content_index;
        state.next_content_index += 1;
        state.converse.open_blocks.insert(index);
        index
    };
    let index = match event {
        LlmResponseChunk::TextDelta { index, .. }
        | LlmResponseChunk::RefusalDelta { index, .. } => {
            state.text_source_index = Some(*index);
            *state.text_block_index.get_or_insert_with(open_block)
        }
        LlmResponseChunk::ReasoningDelta { index, .. }
        | LlmResponseChunk::ReasoningDetailsDelta { index, .. } => *state
            .converse
            .reasoning_blocks
            .entry(*index)
            .or_insert_with(open_block),
        _ => return,
    };
    start_message(state, out);
    out.push(delta_event(index, body));
}

fn stop_message(state: &mut StreamTranslationState, out: &mut Vec<Value>, reason: Option<&str>) {
    start_message(state, out);
    // Sources such as Chat can leave blocks open until message end.
    for index in std::mem::take(&mut state.converse.open_blocks) {
        out.push(json!({"contentBlockStop":{"contentBlockIndex":index}}));
    }
    if state
        .tool_states
        .values()
        .any(|tool| tool.content_index.is_none())
    {
        fail_message(state, out, "Converse tool use requires a tool ID and name");
        return;
    }
    let reason = match reason {
        Some("tool_calls" | "function_call" | "tool_use") => "tool_use",
        Some("length" | "max_tokens") => "max_tokens",
        Some("content_filter" | "content_filtered" | "refusal") => "content_filtered",
        Some("stop_sequence") => "stop_sequence",
        Some("malformed_model_output") => "malformed_model_output",
        Some("malformed_tool_use") => "malformed_tool_use",
        Some("model_context_window_exceeded") => "model_context_window_exceeded",
        _ => "end_turn",
    };
    out.push(json!({"messageStop":{"stopReason":reason}}));
    state.finished = true;
}

fn fail_message(state: &mut StreamTranslationState, out: &mut Vec<Value>, message: &str) {
    state.errored = true;
    out.push(json!({"internalServerException":{"message":message}}));
}

// The frame header names the event (for example, contentBlockDelta).
// Use that name as the JSON key and the frame payload as its value.
pub(crate) fn frame_event(frame: &event_stream::Message) -> Result<Value, LlmClientError> {
    let header = |name: &str| {
        frame
            .headers()
            .iter()
            .find(|h| h.name().as_str() == name)
            .and_then(|h| h.value().as_string().ok())
            .map(|s| s.as_str())
            .ok_or_else(|| {
                LlmClientError::ResponseTranslation(format!(
                    "missing or invalid EventStream {name} header"
                ))
            })
    };
    let message_type = header(":message-type")?;
    let kind = match message_type {
        "event" => header(":event-type")?,
        "exception" => header(":exception-type")?,
        "error" => {
            return Ok(
                json!({"error":{"code":header(":error-code")?, "message":header(":error-message")?}}),
            );
        }
        other => {
            return Err(LlmClientError::ResponseTranslation(format!(
                "unknown EventStream message type {other}"
            )));
        }
    };
    let payload: Value = serde_json::from_slice(frame.payload()).map_err(|err| {
        LlmClientError::ResponseTranslation(format!("invalid {kind} payload: {err}"))
    })?;
    // Modeled Bedrock exceptions use the Exception suffix. An unfamiliar exception
    // still signals failure even if its name follows a different convention.
    if message_type == "exception" && !kind.ends_with("Exception") {
        let mut event = json!({"error":{"code":kind,"message":payload.get("message")}});
        event["error"]["payload"] = payload;
        return Ok(event);
    }
    let mut event = json!({});
    event[kind] = payload;
    Ok(event)
}

/// Reads complete messages from arbitrarily chunked response bytes.
pub(crate) fn decode_frames(
    chunks: impl Stream<Item = Result<Vec<u8>, LlmClientError>> + Send,
) -> impl Stream<Item = Result<event_stream::Message, LlmClientError>> + Send {
    try_stream! {
        futures::pin_mut!(chunks);
        let mut decoder = MessageFrameDecoder::new();
        let mut buffer = VecDeque::new();
        // The decoder can consume the prelude and leave the buffer empty mid-frame.
        let mut incomplete = false;
        while let Some(chunk) = chunks.next().await {
            buffer.extend(chunk?);
            while !buffer.is_empty() {
                match decoder.decode_frame(&mut buffer)
                    .map_err(|err| LlmClientError::ResponseTranslation(err.to_string()))?
                {
                    DecodedFrame::Complete(message) => {
                        incomplete = false;
                        yield message;
                    }
                    DecodedFrame::Incomplete => {
                        incomplete = true;
                        break;
                    }
                }
            }
        }
        if incomplete {
            Err(LlmClientError::ResponseTranslation("truncated AWS EventStream frame".into()))?;
        }
    }
}

/// Encodes one named Converse JSON event or upstream exception as an AWS EventStream frame.
/// For example, `{"messageStop":{"stopReason":"end_turn"}}` puts `messageStop` in
/// the `:event-type` header and only `{"stopReason":"end_turn"}` in the payload.
pub fn encode_frame(event: &Value) -> Result<Vec<u8>, LlmClientError> {
    use event_stream::{Header, HeaderValue, Message};

    let (kind, data) = event
        .as_object()
        .filter(|object| object.len() == 1)
        .and_then(|object| object.iter().next())
        .ok_or_else(|| {
            LlmClientError::ResponseTranslation("expected one named Converse event".into())
        })?;
    let error_field = |name: &str| {
        data[name].as_str().ok_or_else(|| {
            LlmClientError::ResponseTranslation(format!("missing or invalid Converse error {name}"))
        })
    };
    let string_header = |name: &'static str, value: &str| {
        Header::new(name, HeaderValue::String(value.to_owned().into()))
    };
    let message = if kind == "error" && data.get("payload").is_none() {
        Message::new_from_parts(
            vec![
                Header::new(":message-type", HeaderValue::String("error".into())),
                string_header(":error-code", error_field("code")?),
                string_header(":error-message", error_field("message")?),
            ],
            Vec::new(),
        )
    } else {
        let (message_type, type_header, name, body) = match kind.as_str() {
            // frame_event retains an unfamiliar exception under error.code and error.payload.
            "error" => (
                "exception",
                ":exception-type",
                error_field("code")?,
                &data["payload"],
            ),
            name if name.ends_with("Exception") => ("exception", ":exception-type", name, data),
            name => ("event", ":event-type", name, data),
        };
        let payload = serde_json::to_vec(body)
            .map_err(|err| LlmClientError::ResponseTranslation(err.to_string()))?;
        Message::new_from_parts(
            vec![
                Header::new(":message-type", HeaderValue::String(message_type.into())),
                string_header(type_header, name),
                Header::new(
                    ":content-type",
                    HeaderValue::String("application/json".into()),
                ),
            ],
            payload,
        )
    };
    let mut bytes = Vec::new();
    write_message_to(&message, &mut bytes)
        .map_err(|err| LlmClientError::ResponseTranslation(err.to_string()))?;
    Ok(bytes)
}
