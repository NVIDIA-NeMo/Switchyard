// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared streaming codec contracts, registry, and stream state.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::codecs::anthropic::AnthropicMessagesStreamCodec;
use crate::codecs::converse::{AmazonConverseStreamCodec, stream::ConverseStreamState};
use crate::codecs::openai_chat::OpenAiChatStreamCodec;
use crate::codecs::responses::OpenAiResponsesStreamCodec;
use crate::error::{Result, TranslationError};
use crate::format::{FormatId, WireFormat};
use crate::llm::Usage;
use crate::{ContentBlockKind, LlmResponseChunk};

/// Mutable state accumulated while translating one streaming response.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StreamTranslationState {
    pub source: Option<FormatId>,
    pub target: Option<FormatId>,
    /// Model name observed on the source provider stream.
    pub model: Option<String>,
    /// Message/response ID observed on the source provider stream.
    pub message_id: Option<String>,
    /// Model that served the call, exposed to the client in place of the id the
    /// source stream reported. `None` falls back to [`Self::model`].
    pub target_model: Option<String>,
    /// Optional message/response ID the target stream should expose to the client.
    pub target_message_id: Option<String>,
    pub saw_message_start: bool,
    pub emitted_message_start: bool,
    pub finished: bool,
    /// Set once an in-band error event was emitted; the encoder then emits nothing further.
    pub errored: bool,
    pub usage: Usage,
    #[serde(default)]
    pub(crate) chat_totals: crate::usage::UsageTotals,

    #[serde(default)]
    pub(crate) converse: ConverseStreamState,
    pub(crate) output_tokens_seen: u64,
    pub(crate) saw_backend_usage: bool,
    pub(crate) stop_reason: Option<String>,
    pub(crate) emitted_message_delta: bool,

    pub(crate) next_content_index: usize,
    /// Anthropic and Converse stop events carry only the block index. The decoder
    /// remembers the kind from the start or first delta so it can include both
    /// the kind and index in `ContentBlockStop`.
    #[serde(default)]
    pub(crate) decoded_blocks: BTreeMap<usize, ContentBlockKind>,
    #[serde(default)]
    pub(crate) text_source_index: Option<usize>,
    pub(crate) text_block_index: Option<usize>,
    pub(crate) emitted_content_block: bool,
    pub(crate) tool_states: BTreeMap<usize, StreamToolState>,
    #[serde(default)]
    pub(crate) pending_chat_tool_names: BTreeMap<usize, String>,
    /// Choices that decoded a refusal, including an empty refusal string.
    #[serde(default)]
    pub(crate) chat_refusal_choices: std::collections::BTreeSet<usize>,
    #[serde(default)]
    pub(crate) active_anthropic_tool: Option<usize>,
    /// Anthropic's TypeScript SDK reports the most recently opened block on
    /// `content_block_stop`. Queue parallel tools in arrival order so each
    /// block closes before the next opens and the SDK reports the correct tool.
    #[serde(default)]
    pub(crate) deferred_anthropic_tools: std::collections::VecDeque<usize>,
    /// Empty initial inputs remain placeholders until their blocks close without arguments.
    #[serde(default)]
    pub(crate) empty_anthropic_tool_inputs: std::collections::BTreeSet<usize>,
    /// Reasoning text observed while DECODING, per output index, so a completed item
    /// that repeats already-streamed text is not decoded twice.
    pub(crate) decoded_reasoning: BTreeMap<usize, String>,
    /// Output indexes whose encrypted reasoning payload was already decoded.
    pub(crate) decoded_reasoning_encrypted: std::collections::BTreeSet<usize>,
    /// Set once a tool call was observed while DECODING, so a terminal event that names no
    /// stop reason can still report tool use.
    pub(crate) decoded_tool_call: bool,
    /// Streamed text prefixes by Responses output index and content index.
    #[serde(default)]
    pub(crate) decoded_response_text: BTreeMap<usize, BTreeMap<usize, DecodedPrefix>>,

    pub(crate) response_created: bool,
    pub(crate) response_text_started: bool,
    pub(crate) response_text_output_index: Option<usize>,
    pub(crate) response_text: String,
    /// The Responses encoder keeps completed items in output index order because
    /// `response.completed` must include the full output, even for items already
    /// sent in `response.output_item.done`.
    #[serde(default)]
    pub(crate) response_completed_items: BTreeMap<usize, Value>,
    /// Reasoning items being ENCODED, keyed by source content index. A response can carry
    /// several reasoning items (GPT-5 emits one ahead of each tool call); each becomes its
    /// own output item so none of their encrypted payloads is lost.
    pub(crate) response_reasoning: BTreeMap<usize, ResponseReasoningState>,
    /// Positions of ID-only reasoning announcements in the queued Responses chunks,
    /// keyed by source index. The encrypted payload can supply a different ID.
    #[serde(default)]
    pub(crate) pending_response_ids: BTreeMap<usize, usize>,
    #[serde(default)]
    pub(crate) pending_response_chunks: Vec<LlmResponseChunk>,
    /// Source indexes whose provider reasoning item id was already announced while DECODING.
    pub(crate) decoded_reasoning_ids: std::collections::BTreeSet<usize>,
    pub(crate) next_response_output_index: usize,
    pub(crate) response_sequence_number: u64,
    pub(crate) next_chat_tool_index: usize,

    pub(crate) reasoning_block_index: Option<usize>,
    /// Source content index associated with the open Anthropic thinking block.
    #[serde(default)]
    pub(crate) anthropic_reasoning_source_index: Option<usize>,
    pub(crate) reasoning_block_started: bool,
    #[serde(default)]
    pub(crate) anthropic_signature_emitted: bool,
}

// One Responses reasoning output item under construction by the encoder.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ResponseReasoningState {
    /// Set once the item's `added` event was emitted.
    pub(crate) started: bool,
    /// Set once the item's summary part opened, which happens on the first text delta. An
    /// encrypted-only item never opens one, so it never has to close one either.
    pub(crate) summary_started: bool,
    pub(crate) output_index: Option<usize>,
    /// Provider item id the encrypted reasoning was issued under. Used as the emitted item id
    /// so the client's replay verifies upstream; `None` falls back to a synthesized id.
    pub(crate) item_id: Option<String>,
    pub(crate) text: String,
    /// Opaque `encrypted_content` carried by a Responses reasoning item. Kept verbatim so
    /// the emitted item stays replayable by the client even when no plaintext streamed.
    pub(crate) encrypted: Option<String>,
    #[serde(default)]
    pub(crate) anthropic_signature: Option<String>,
    /// Summary text held back while the item's provider id is still unknown. The item opens
    /// once that id arrives, or once later output shows none is coming.
    #[serde(default)]
    pub(crate) pending_text: String,
}

/// Check a Responses snapshot without keeping a copy of the text or arguments already sent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct DecodedPrefix {
    pub(crate) bytes: usize,
    pub(crate) checksum: u64,
}

// Tracks an in-progress streamed tool call across provider-specific deltas.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct StreamToolState {
    pub(crate) id: Option<String>,
    pub(crate) name: Option<String>,
    pub(crate) arguments: String,
    /// Arguments observed while DECODING the source stream.
    ///
    /// Separate from `arguments`, which encoders accumulate. A decoder that
    /// deduplicates against `arguments` only works when one state performs
    /// both halves of the translation; when a caller buffers a stream with its
    /// own state and encodes later, the field is empty and the duplicate is
    /// emitted.
    pub(crate) decoded_arguments: DecodedPrefix,
    #[serde(default)]
    pub(crate) has_decoded_identity: bool,
    /// True when the source announced a `custom_tool_call`. The decoder then reads the call's
    /// input only from the completed item, because some providers also stream argument deltas
    /// whose JSON does not match that input.
    #[serde(default)]
    pub(crate) decoded_custom_call: bool,
    pub(crate) pending_arguments: String,
    pub(crate) started: bool,
    /// A deferred call may finish while another Anthropic tool is still streaming.
    #[serde(default)]
    pub(crate) block_stopped: bool,
    pub(crate) content_index: Option<usize>,
    /// Position in the OpenAI Chat `tool_calls` array, assigned when ENCODING. Chat numbers
    /// tool calls on their own, while Anthropic and Responses index the whole content array,
    /// so the source index cannot be reused.
    pub(crate) chat_tool_index: Option<usize>,
    pub(crate) response_output_index: Option<usize>,
    pub(crate) response_item_id: Option<String>,
}

impl StreamTranslationState {
    /// Creates stream state with source and target formats already attached.
    pub fn new(source: impl Into<FormatId>, target: impl Into<FormatId>) -> Self {
        Self {
            source: Some(source.into()),
            target: Some(target.into()),
            ..Self::default()
        }
    }
}

/// Codec contract for one provider streaming event format.
pub trait StreamCodec: Send + Sync {
    /// Returns the stream format handled by this codec.
    fn format(&self) -> FormatId;

    /// Returns whether a JSON event establishes stream completion.
    fn is_terminal_event(&self, event: &Value) -> bool;

    /// Returns whether decoding stops after yielding a terminal JSON event.
    ///
    /// The default keeps reading so codecs can emit trailing events, such as usage.
    fn stops_at_terminal_event(&self) -> bool {
        false
    }

    /// Returns whether the SSE `[DONE]` marker establishes stream completion.
    ///
    /// The marker ends consumption even when this returns `false`; a terminal JSON event
    /// must then have been observed to avoid a premature-EOF error.
    fn sse_done_is_terminal(&self) -> bool;

    /// Overrides the model reported by an encoded or preserved event.
    ///
    /// Called only when a served model was supplied, including for events emitted by `finish`.
    fn stamp_streamed_response_model(&self, event: &mut Value, served_model: &str);

    /// Decodes one provider event into zero or more neutral events.
    fn decode_event(
        &self,
        state: &mut StreamTranslationState,
        event: &Value,
    ) -> Vec<LlmResponseChunk>;

    /// Emits buffered source chunks and any missing stop event after confirmed completion.
    fn finish_decoding(&self, _state: &mut StreamTranslationState) -> Vec<LlmResponseChunk> {
        Vec::new()
    }

    /// Encodes one neutral event into zero or more provider events.
    fn encode_event(
        &self,
        state: &mut StreamTranslationState,
        event: LlmResponseChunk,
    ) -> Vec<Value>;

    /// Advances encoder state after an exact same-format event replay.
    ///
    /// Exact replay returns the preserved provider JSON instead of the JSON emitted by
    /// [`Self::encode_event`]. The encoder must nevertheless observe the normalized chunks so
    /// [`Self::finish`] can close an incomplete stream without duplicating an already replayed
    /// terminal event. Codecs whose terminal state cannot be inferred from `MessageStop` alone
    /// may override this hook and inspect `raw`.
    fn observe_replayed_event(
        &self,
        state: &mut StreamTranslationState,
        _raw: &Value,
        normalized: Vec<LlmResponseChunk>,
    ) {
        observe_replayed_chunks(self, state, normalized);
    }

    /// Emits any terminal provider events needed after the source stream ends.
    ///
    /// This is intentionally required on every codec. Some target formats
    /// need explicit terminal events after the source closes (for example,
    /// Anthropic ``message_delta``/``message_stop`` or Responses
    /// ``response.completed``). Formats that have no source-close work should
    /// return an empty vector explicitly so the no-op behavior is a conscious
    /// codec-level choice.
    fn finish(&self, state: &mut StreamTranslationState) -> Vec<Value>;
}

// Advances normalized state without emitting a second copy of replayed provider events.
pub(crate) fn observe_replayed_chunks<C: StreamCodec + ?Sized>(
    codec: &C,
    state: &mut StreamTranslationState,
    normalized: Vec<LlmResponseChunk>,
) {
    let replayed_terminal = normalized
        .iter()
        .any(|chunk| matches!(chunk, LlmResponseChunk::MessageStop { .. }));
    for chunk in normalized {
        drop(codec.encode_event(state, chunk));
    }
    if replayed_terminal {
        state.finished = true;
    }
}

/// Registry mapping stream wire formats to stream codecs.
#[derive(Default)]
pub struct StreamCodecRegistry {
    codecs: BTreeMap<FormatId, Arc<dyn StreamCodec>>,
}

impl StreamCodecRegistry {
    /// Creates an empty stream codec registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a registry populated with built-in stream codecs.
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        registry.register(OpenAiChatStreamCodec);
        registry.register(AmazonConverseStreamCodec);
        registry.register(AnthropicMessagesStreamCodec);
        registry.register(OpenAiResponsesStreamCodec);
        registry
    }

    /// Registers or replaces a stream codec for its declared format.
    pub fn register(&mut self, codec: impl StreamCodec + 'static) {
        self.codecs.insert(codec.format(), Arc::new(codec));
    }

    pub(crate) fn stops_at(&self, frame: &crate::ProviderStreamEvent) -> bool {
        self.codecs.get(frame.source()).is_some_and(|codec| {
            codec.stops_at_terminal_event() && codec.is_terminal_event(frame.raw())
        })
    }

    /// Looks up a stream codec by format identifier.
    pub fn codec(&self, format: impl Into<FormatId>) -> Result<Arc<dyn StreamCodec>> {
        let format = format.into();
        self.codecs.get(&format).cloned().ok_or_else(|| {
            TranslationError::Other(format!("no stream codec registered for {format}"))
        })
    }
}

/// Decodes one provider stream event with the built-in codec registry.
pub fn decode_stream_event(
    state: &mut StreamTranslationState,
    source: impl Into<FormatId>,
    event: &Value,
) -> Vec<LlmResponseChunk> {
    let source = source.into();
    StreamCodecRegistry::with_builtins()
        .codec(source)
        .map(|codec| codec.decode_event(state, event))
        .unwrap_or_else(|error| {
            // A missing codec is a translation-side failure, not something the
            // upstream sent, so it decodes to `DecodeError` rather than `StreamError`.
            vec![LlmResponseChunk::DecodeError {
                message: error.to_string(),
            }]
        })
}

pub(crate) fn encode_response_stream_event(
    state: &mut StreamTranslationState,
    target_codec: &dyn StreamCodec,
    target: &FormatId,
    event: crate::LlmResponseStreamEvent,
) -> Vec<Value> {
    if state.errored {
        return Vec::new();
    }
    let (preservation, normalized) = event.into_parts();
    if let Some(preservation) = preservation {
        let (source, raw) = preservation.into_parts();
        if let Err(error) = super::responses::validate_stream_output(&source, target, &raw) {
            return target_codec.encode_event(
                state,
                LlmResponseChunk::DecodeError {
                    message: error.to_string(),
                },
            );
        }
        // Invalid protocol data must become an error frame, not be replayed as ordinary data.
        let has_decode_error = normalized
            .iter()
            .any(|chunk| matches!(chunk, LlmResponseChunk::DecodeError { .. }));
        if &source == target && !has_decode_error {
            // Exact replay bypasses the target encoder's emitted JSON, but the encoder must
            // still observe every normalized chunk. Otherwise `finish` starts from empty state:
            // a clean EOF after a nonterminal provider event can omit or synthesize malformed
            // terminal events, while a replayed terminal can be emitted twice.
            target_codec.observe_replayed_event(state, &raw, normalized);
            return vec![raw];
        }
        state.source = Some(source);
    }

    // The Responses encoder needs the refusal reason before it handles the
    // explanation carried by the preceding text delta in the same event.
    if target.as_str() == WireFormat::OpenAiResponses.as_str()
        && let [
            ..,
            LlmResponseChunk::TextDelta { .. },
            LlmResponseChunk::MessageStop {
                reason: Some(reason),
            },
        ] = normalized.as_slice()
        && reason == "refusal"
    {
        state.stop_reason = Some(reason.clone());
    }
    normalized
        .into_iter()
        .flat_map(|chunk| target_codec.encode_event(state, chunk))
        .collect()
}

/// Encodes one neutral stream event with the built-in codec registry.
pub fn encode_stream_event(
    state: &mut StreamTranslationState,
    target: impl Into<FormatId>,
    event: LlmResponseChunk,
) -> Vec<Value> {
    StreamCodecRegistry::with_builtins()
        .codec(target)
        .map(|codec| codec.encode_event(state, event))
        .unwrap_or_else(|error| vec![json!({"error": {"message": error.to_string()}})])
}

// Records source-provider identity carried by decoded stream events.
pub(crate) fn record_source_identity(
    state: &mut StreamTranslationState,
    id: Option<String>,
    model: Option<String>,
) {
    if id.is_some() {
        state.message_id = id;
    }
    if model.is_some() {
        state.model = model;
    }
}

// Returns the served model when supplied, otherwise the upstream model.
pub(crate) fn target_model_or_source_model(state: &StreamTranslationState) -> String {
    state
        .target_model
        .clone()
        .or_else(|| state.model.clone())
        .unwrap_or_else(|| "unknown".to_string())
}

// Returns the target/client ID when supplied, otherwise the upstream ID.
pub(crate) fn target_message_id_or_source_message_id(
    state: &StreamTranslationState,
) -> Option<&str> {
    state
        .target_message_id
        .as_deref()
        .or(state.message_id.as_deref())
}

// Checks whether the current source format matches a built-in format.
pub(crate) fn state_source_is(state: &StreamTranslationState, format: WireFormat) -> bool {
    let format_id: FormatId = format.into();
    match &state.source {
        Some(source) => source == &format_id,
        None => false,
    }
}

// Reads a non-empty string field from an event object.
pub(crate) fn string_field(object: &Map<String, Value>, key: &str) -> Option<String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}
