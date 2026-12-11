// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Usage extraction independent of response content validation.

use serde_json::Value;

use crate::{Usage, WireFormat, codecs};

/// Merges cumulative provider snapshots without adding previously observed token counts.
#[derive(Default)]
pub struct UsageAccumulator {
    usage: Usage,
    aggregate_input_tokens: Option<u64>,
    explicit_total_tokens: Option<u64>,
}

impl UsageAccumulator {
    /// Returns all known normalized usage, retaining explicit zeroes and sparse fields.
    pub fn usage(&self) -> &Usage {
        &self.usage
    }

    /// Observes raw billing independently of semantic content and reports whether any is known.
    pub fn observe(&mut self, body: &Value, format: WireFormat) -> bool {
        let Some(raw) = raw_usage(body, format) else {
            return false;
        };
        let snapshot = extract_usage(body, format);
        if snapshot == Usage::default() {
            return false;
        }
        let aggregate = match format {
            WireFormat::OpenAiChat => raw.get("prompt_tokens"),
            WireFormat::OpenAiResponses => {
                raw.get("input_tokens").or_else(|| raw.get("prompt_tokens"))
            }
            _ => None,
        }
        .and_then(Value::as_u64);
        if aggregate.is_some() {
            self.aggregate_input_tokens = aggregate;
        }
        let total_field = if format == WireFormat::AmazonConverse {
            "totalTokens"
        } else {
            "total_tokens"
        };
        if let Some(total) = raw.get(total_field).and_then(Value::as_u64) {
            self.explicit_total_tokens = Some(total);
        }
        let has_counts = snapshot.input_tokens.is_some()
            || snapshot.output_tokens.is_some()
            || snapshot.cache.is_some();
        self.usage.provider_cost = snapshot.provider_cost.or(self.usage.provider_cost);
        self.usage.cost_details = snapshot.cost_details.or(self.usage.cost_details);
        self.usage.input_tokens = snapshot.input_tokens.or(self.usage.input_tokens);
        self.usage.output_tokens = snapshot.output_tokens.or(self.usage.output_tokens);
        self.usage.total_tokens = snapshot.total_tokens.or(self.usage.total_tokens);
        self.usage.reasoning_tokens = snapshot.reasoning_tokens.or(self.usage.reasoning_tokens);
        if let Some(cache) = snapshot.cache {
            let current = self.usage.cache.get_or_insert_with(Default::default);
            if cache.cached_input_tokens.is_some() {
                current.cached_input_tokens = cache.cached_input_tokens;
            }
            if cache.cache_creation_input_tokens.is_some() {
                current.cache_creation_input_tokens = cache.cache_creation_input_tokens;
            }
            if cache.cache_creation_1h_input_tokens.is_some() {
                current.cache_creation_1h_input_tokens = cache.cache_creation_1h_input_tokens;
            }
        }
        if let Some(aggregate) = self.aggregate_input_tokens {
            self.usage.input_tokens = Some(
                aggregate
                    .saturating_sub(self.usage.cached_input_tokens().unwrap_or(0))
                    .saturating_sub(self.usage.cache_creation_input_tokens().unwrap_or(0)),
            );
            if has_counts && self.explicit_total_tokens.is_none() {
                self.usage.total_tokens = self
                    .usage
                    .output_tokens
                    .and_then(|output| aggregate.checked_add(output));
            }
        } else if has_counts
            && format == WireFormat::AnthropicMessages
            && self.explicit_total_tokens.is_none()
        {
            self.usage.total_tokens = self
                .usage
                .input_tokens
                .zip(self.usage.output_tokens)
                .and_then(|(input, output)| {
                    input
                        .checked_add(self.usage.cached_input_tokens().unwrap_or(0))?
                        .checked_add(self.usage.cache_creation_input_tokens().unwrap_or(0))?
                        .checked_add(output)
                });
        }
        if let Some(total) = self.explicit_total_tokens {
            self.usage.total_tokens = Some(total);
        }
        true
    }
}

/// Returns whether a provider event identifies its usage snapshot as final.
pub fn is_final_usage_event(body: &Value, format: WireFormat) -> bool {
    match format {
        WireFormat::OpenAiChat => body
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty),
        WireFormat::OpenAiResponses => matches!(
            body.get("type")
                .or_else(|| body.get("event"))
                .and_then(Value::as_str),
            Some("response.completed" | "response.failed" | "response.incomplete")
        ),
        WireFormat::AnthropicMessages => {
            body.get("type").and_then(Value::as_str) == Some("message_delta")
        }
        WireFormat::AmazonConverse => body.pointer("/metadata/usage").is_some(),
    }
}

// Provider envelopes differ between buffered responses and their streaming events.
fn raw_usage(body: &Value, format: WireFormat) -> Option<&Value> {
    body.get("usage").or_else(|| match format {
        WireFormat::OpenAiResponses => body.pointer("/response/usage"),
        WireFormat::AnthropicMessages => body.pointer("/message/usage"),
        WireFormat::AmazonConverse => body.pointer("/metadata/usage"),
        WireFormat::OpenAiChat => None,
    })
}

/// Extracts normalized billing evidence from a response body or preserved stream event.
///
/// Content and error fields are not validated. Absent or invalid usage fields remain unknown;
/// OpenAI input counts exclude the separately reported cache reads and writes.
pub fn extract_usage(body: &Value, format: WireFormat) -> Usage {
    match format {
        WireFormat::OpenAiChat => codecs::openai_chat::decode_openai_usage(body.get("usage")),
        WireFormat::OpenAiResponses => {
            codecs::responses::decode_responses_usage(body.get("usage").or_else(|| {
                body.get("response")
                    .and_then(|response| response.get("usage"))
            }))
        }
        WireFormat::AnthropicMessages => codecs::anthropic::decode_anthropic_usage(
            body.get("usage")
                .or_else(|| body.get("message").and_then(|message| message.get("usage"))),
        ),
        WireFormat::AmazonConverse => body
            .get("usage")
            .or_else(|| {
                body.get("metadata")
                    .and_then(|metadata| metadata.get("usage"))
            })
            .map(codecs::converse::decode_usage)
            .unwrap_or_default(),
    }
}
