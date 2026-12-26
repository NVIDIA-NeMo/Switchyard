// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Usage extraction independent of response content validation.

use serde_json::Value;

use crate::{Usage, WireFormat, codecs};

/// Merges cumulative snapshots from one provider response without adding token counts twice.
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
        let snapshot = decode_usage(raw, format);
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
        self.observe_usage(snapshot);
        if let Some(aggregate) = self.aggregate_input_tokens {
            self.usage.input_tokens = Some(uncached_input_tokens(
                aggregate,
                self.usage.cached_input_tokens(),
                self.usage.cache_creation_input_tokens(),
            ));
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
            self.usage.total_tokens = anthropic_total(&self.usage);
        }
        if let Some(total) = self.explicit_total_tokens {
            self.usage.total_tokens = Some(total);
        }
        true
    }

    /// Merges normalized snapshots, preserving missing fields and explicit zeroes.
    pub fn observe_usage(&mut self, snapshot: Usage) {
        self.usage.provider_cost = snapshot
            .provider_cost
            .filter(|cost| cost.is_finite() && *cost >= 0.0)
            .or(self.usage.provider_cost);
        if let Some(cost) = snapshot.upstream_inference_cost() {
            self.usage.set_upstream_inference_cost(cost);
        }
        self.usage.input_tokens = snapshot.input_tokens.or(self.usage.input_tokens);
        self.usage.output_tokens = snapshot.output_tokens.or(self.usage.output_tokens);
        self.usage.total_tokens = snapshot.total_tokens.or(self.usage.total_tokens);
        self.usage.reasoning_tokens = snapshot.reasoning_tokens.or(self.usage.reasoning_tokens);
        match (&mut self.usage.cache, snapshot.cache) {
            (Some(current), Some(cache)) => {
                current.cached_input_tokens =
                    cache.cached_input_tokens.or(current.cached_input_tokens);
                current.cache_creation_input_tokens = cache
                    .cache_creation_input_tokens
                    .or(current.cache_creation_input_tokens);
                current.cache_creation_1h_input_tokens = cache
                    .cache_creation_1h_input_tokens
                    .or(current.cache_creation_1h_input_tokens);
            }
            (current @ None, cache) => *current = cache,
            _ => {}
        }
    }

    /// Returns the merged usage, consuming this accumulator.
    pub fn into_usage(self) -> Usage {
        self.usage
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
    raw_usage(body, format)
        .map(|raw| decode_usage(raw, format))
        .unwrap_or_default()
}

fn decode_usage(raw: &Value, format: WireFormat) -> Usage {
    match format {
        WireFormat::OpenAiChat => codecs::openai_chat::decode_openai_usage(Some(raw)),
        WireFormat::OpenAiResponses => codecs::responses::decode_responses_usage(Some(raw)),
        WireFormat::AnthropicMessages => codecs::anthropic::decode_anthropic_usage(Some(raw)),
        WireFormat::AmazonConverse => codecs::converse::decode_usage(raw),
    }
}

/// OpenAI includes cache reads and writes in its input count.
pub fn uncached_input_tokens(input: u64, cached: Option<u64>, created: Option<u64>) -> u64 {
    input
        .saturating_sub(cached.unwrap_or(0))
        .saturating_sub(created.unwrap_or(0))
}

pub(crate) fn anthropic_total(usage: &Usage) -> Option<u64> {
    usage
        .input_tokens?
        .checked_add(usage.cached_input_tokens().unwrap_or(0))?
        .checked_add(usage.cache_creation_input_tokens().unwrap_or(0))?
        .checked_add(usage.output_tokens?)
}

/// System One reports uncached input and cache counts separately.
pub fn extract_system_one_usage(body: &Value) -> Usage {
    let Some(value) = body.get("usage").and_then(Value::as_object) else {
        return Usage::default();
    };
    let mut cache = Usage::cache_details(
        value.get("cached_input_tokens").and_then(Value::as_u64),
        value
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64),
    );
    if let Some(tokens) = value
        .get("cache_creation_1h_input_tokens")
        .and_then(Value::as_u64)
    {
        cache
            .get_or_insert_with(Default::default)
            .cache_creation_1h_input_tokens = Some(tokens);
    }
    Usage {
        provider_cost: value
            .get("provider_cost")
            .and_then(codecs::common::valid_cost)
            .or_else(|| codecs::common::provider_cost(value)),
        cost_details: codecs::common::cost_details(value),
        input_tokens: value.get("input_tokens").and_then(Value::as_u64),
        cache,
        output_tokens: value.get("output_tokens").and_then(Value::as_u64),
        total_tokens: value.get("total_tokens").and_then(Value::as_u64),
        reasoning_tokens: value.get("reasoning_tokens").and_then(Value::as_u64),
    }
}
