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

use super::{decode_usage, usage_fields};
use crate::LlmResponseChunk;
use crate::codecs::stream::{StreamCodec, StreamTranslationState};
use crate::format::{FormatId, WireFormat};

/// Converse event boundaries can differ from IR chunk boundaries. On decode, a
/// `contentBlockStop` closes a block without producing an IR chunk. On encode,
/// several tool-call chunks can supply the ID and name needed for one `contentBlockStart`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ConverseStreamState {
    // Track unsupported blocks by index and skip their deltas until the block stops.
    // The streaming IR cannot represent a server-side tool call. A client would
    // interpret a ToolCallDelta for its arguments as a request to run the tool locally.
    opaque_blocks: BTreeSet<usize>,
    active: Option<Block>,
    tools: BTreeMap<usize, PendingTool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
enum Block {
    Text(usize),
    Reasoning(usize),
    Tool(usize),
    Opaque,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct PendingTool {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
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
                id: None,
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
                return vec![];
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
            LlmResponseChunk::TextDelta { index, text } => {
                emit_block_delta(state, &mut out, Block::Text(index), json!({"text":text}));
            }
            LlmResponseChunk::ReasoningDelta { index, text } => {
                emit_block_delta(
                    state,
                    &mut out,
                    Block::Reasoning(index),
                    json!({"reasoningContent":{"text":text}}),
                );
            }
            LlmResponseChunk::ReasoningDetailsDelta {
                index,
                details,
                text,
            } => {
                if !text.is_empty() {
                    emit_block_delta(
                        state,
                        &mut out,
                        Block::Reasoning(index),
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
                            Block::Reasoning(index),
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
                if state.converse.active == Some(Block::Tool(index)) {
                    if let Some(input) = arguments_delta {
                        out.push(delta_event(
                            state.next_content_index,
                            json!({"toolUse":{"input":input}}),
                        ));
                    }
                } else {
                    let tool = state.converse.tools.entry(index).or_default();
                    if let Some(id) = id {
                        tool.id = Some(id);
                    }
                    if let Some(name) = name {
                        tool.name = Some(name);
                    }
                    if let Some(input) = arguments_delta {
                        tool.arguments.push_str(&input);
                    }
                    // Converse clients consume one complete block at a time. Hold interleaved
                    // calls until the active one closes, and wait for Chat's final tool name.
                    if !matches!(state.converse.active, Some(Block::Tool(_))) {
                        start_next_tool(state, &mut out);
                    }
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
            state.next_content_index = index;
            state.converse.active = Some(
                if data["start"]["toolUse"].is_object() || data["delta"]["toolUse"].is_object() {
                    Block::Tool(index)
                } else if data["delta"]["text"].is_string() {
                    Block::Text(index)
                } else if data["delta"]["reasoningContent"].is_object() {
                    Block::Reasoning(index)
                } else {
                    Block::Opaque
                },
            );
        } else if let Some(index) = raw["contentBlockStop"]["contentBlockIndex"].as_u64() {
            state.next_content_index = index as usize + 1;
            state.converse.active = None;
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
    json!({"contentBlockDelta":{"contentBlockIndex":index,"delta":body}})
}

fn close_block(state: &mut StreamTranslationState, out: &mut Vec<Value>) {
    if state.converse.active.take().is_some() {
        out.push(json!({"contentBlockStop":{"contentBlockIndex":state.next_content_index}}));
        state.next_content_index += 1;
    }
}

fn start_next_tool(state: &mut StreamTranslationState, out: &mut Vec<Value>) -> bool {
    let Some(entry) = state.converse.tools.first_entry() else {
        return false;
    };
    let tool = entry.get();
    let (Some(id), Some(name)) = (&tool.id, &tool.name) else {
        return false;
    };
    let start = json!({"toolUse":{"toolUseId":id,"name":name}});
    let (index, tool) = entry.remove_entry();
    close_block(state, out);
    state.converse.active = Some(Block::Tool(index));
    out.push(
        json!({"contentBlockStart":{"contentBlockIndex":state.next_content_index,"start":start}}),
    );
    if !tool.arguments.is_empty() {
        out.push(delta_event(
            state.next_content_index,
            json!({"toolUse":{"input":tool.arguments}}),
        ));
    }
    true
}

fn close_blocks(state: &mut StreamTranslationState, out: &mut Vec<Value>) {
    close_block(state, out);
    while start_next_tool(state, out) {
        close_block(state, out);
    }
}

fn emit_block_delta(
    state: &mut StreamTranslationState,
    out: &mut Vec<Value>,
    block: Block,
    body: Value,
) {
    start_message(state, out);
    if state.converse.active != Some(block) {
        // Chat may still owe us a tool name when another text delta arrives.
        close_blocks(state, out);
        state.converse.active = Some(block);
    }
    out.push(delta_event(state.next_content_index, body));
}

fn stop_message(state: &mut StreamTranslationState, out: &mut Vec<Value>, reason: Option<&str>) {
    start_message(state, out);
    close_blocks(state, out);
    if !state.converse.tools.is_empty() {
        fail_message(state, out, "Converse tool use requires a tool ID and name");
        return;
    }
    let reason = match reason {
        Some("tool_calls" | "function_call" | "tool_use") => "tool_use",
        Some("length" | "max_tokens") => "max_tokens",
        Some("content_filter" | "content_filtered" | "refusal") => "content_filtered",
        Some("stop_sequence") => "stop_sequence",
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
        return Ok(
            json!({"error":{"code":kind,"message":payload.get("message"),"payload":payload}}),
        );
    }
    Ok(json!({(kind):payload}))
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

/// Encodes a message with its typed headers, payload, and checksums.
#[expect(dead_code, reason = "reserved for transport-level output framing")]
pub(crate) fn encode_frame(message: &event_stream::Message) -> Result<Vec<u8>, LlmClientError> {
    let mut bytes = Vec::new();
    write_message_to(message, &mut bytes)
        .map_err(|err| LlmClientError::ResponseTranslation(err.to_string()))?;
    Ok(bytes)
}
