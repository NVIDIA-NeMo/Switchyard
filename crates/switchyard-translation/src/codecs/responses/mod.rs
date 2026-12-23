// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenAI Responses buffered and streaming codecs.

mod buffered;
mod stream;

pub use buffered::OpenAiResponsesCodec;
pub(crate) use buffered::decode_responses_usage;
pub use stream::OpenAiResponsesStreamCodec;

// Temperature range: 0.0..=2.0.
// https://developers.openai.com/api/reference/resources/responses/methods/create
pub(crate) const MAX_TEMPERATURE: f64 = 2.0;

pub(crate) fn is_native_output(kind: &str) -> bool {
    matches!(
        kind,
        "apply_patch_call" | "shell_call" | "computer_call" | "image_generation_call"
    )
}

// Server-hosted tool activity items that belong in Responses IR and replay but do not
// require client-side execution on cross-format translation.
pub(crate) fn is_hosted_output(kind: &str) -> bool {
    matches!(
        kind,
        "web_search_call"
            | "file_search_call"
            | "code_interpreter_call"
            | "mcp_call"
            | "mcp_list_tools"
    )
}

pub(crate) fn is_passthrough_output(kind: &str) -> bool {
    is_native_output(kind) || is_hosted_output(kind)
}

pub(crate) fn is_hosted_output_block(provider: &crate::FormatId, raw: &serde_json::Value) -> bool {
    provider.as_str() == crate::WireFormat::OpenAiResponses.as_str()
        && raw["type"].as_str().is_some_and(is_hosted_output)
}

pub(crate) fn validate_response_output(
    response: &crate::AggLlmResponse,
    target: crate::WireFormat,
) -> crate::Result<()> {
    for block in response.outputs.iter().flat_map(|output| &output.content) {
        if let crate::ContentBlock::Unknown { provider, raw } = block
            && provider.as_str() == crate::WireFormat::OpenAiResponses.as_str()
            && raw["type"].as_str().is_some_and(is_native_output)
        {
            return Err(crate::TranslationError::UnsupportedTranslation {
                from: provider.clone(),
                to: target.into(),
            });
        }
    }
    Ok(())
}

// Native outputs have no neutral streaming representation; inspect them before discarding raw events.
pub(crate) fn validate_stream_output(
    source: &crate::FormatId,
    target: &crate::FormatId,
    event: &serde_json::Value,
) -> crate::Result<()> {
    if source.as_str() == crate::WireFormat::OpenAiResponses.as_str() && source != target {
        let mut items = event
            .get("item")
            .into_iter()
            .chain(event["response"]["output"].as_array().into_iter().flatten());
        if items.any(|item| item["type"].as_str().is_some_and(is_native_output)) {
            return Err(crate::TranslationError::UnsupportedTranslation {
                from: source.clone(),
                to: target.clone(),
            });
        }
    }
    Ok(())
}

// This is a transport envelope, not encryption. Keep it distinct from native OpenAI
// ciphertext, and retain the original text because the signature covers that text.
const ANTHROPIC_THINKING_PREFIX: &str = "switchyard:anthropic-thinking:v1:";

fn encode_anthropic_thinking(text: &str, signature: &str) -> String {
    format!(
        "{ANTHROPIC_THINKING_PREFIX}{}",
        serde_json::json!([text, signature])
    )
}

fn decode_anthropic_thinking(payload: &str) -> Option<(String, String)> {
    serde_json::from_str(payload.strip_prefix(ANTHROPIC_THINKING_PREFIX)?).ok()
}

/// Returns true when a Responses `encrypted_content` value holds Anthropic thinking that
/// Switchyard packed for a Responses client, rather than ciphertext from an OpenAI provider.
/// Only Switchyard can read this value, so an OpenAI provider cannot decrypt it.
pub fn is_anthropic_thinking_envelope(encrypted_content: &str) -> bool {
    encrypted_content.starts_with(ANTHROPIC_THINKING_PREFIX)
}
