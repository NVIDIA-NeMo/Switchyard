// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Extracts and merges usage counts without validating response content.

use serde_json::Value;

use crate::codecs::stream::StreamCodec;
use crate::{Usage, WireFormat, codecs};

#[derive(Default)]
pub(crate) struct DecodedUsage {
    pub(crate) usage: Usage,
    pub(crate) aggregate_input_tokens: Option<u64>,
    pub(crate) explicit_total_tokens: Option<u64>,
}

/// Merges `snapshot` into `target`, keeping prior values when fields are missing.
pub(crate) fn merge_usage(target: &mut Usage, snapshot: Usage) {
    let valid = |cost: &f64| codecs::common::is_valid_cost(*cost);
    target.provider_cost = snapshot
        .provider_cost
        .filter(valid)
        .or(target.provider_cost);
    if let Some(cost) = snapshot.upstream_inference_cost().filter(valid) {
        target.set_upstream_inference_cost(cost);
    }
    target.input_tokens = snapshot.input_tokens.or(target.input_tokens);
    target.output_tokens = snapshot.output_tokens.or(target.output_tokens);
    target.total_tokens = snapshot.total_tokens.or(target.total_tokens);
    target.reasoning_tokens = snapshot.reasoning_tokens.or(target.reasoning_tokens);
    match (&mut target.cache, snapshot.cache) {
        (Some(cur), Some(new)) => {
            cur.cached_input_tokens = new.cached_input_tokens.or(cur.cached_input_tokens);
            cur.cache_creation_input_tokens = new
                .cache_creation_input_tokens
                .or(cur.cache_creation_input_tokens);
            cur.cache_creation_1h_input_tokens = new
                .cache_creation_1h_input_tokens
                .or(cur.cache_creation_1h_input_tokens);
        }
        (cur @ None, new) => *cur = new,
        _ => {}
    }
}

/// Merges cumulative usage snapshots from one response without double counting.
#[derive(Default)]
pub struct UsageAccumulator {
    usage: Usage,
    totals: UsageTotals,
}

/// Keep the provider's totals separate from counts derived from earlier chunks.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct UsageTotals {
    aggregate_input_tokens: Option<u64>,
    explicit_total_tokens: Option<u64>,
}

impl UsageAccumulator {
    pub fn usage(&self) -> &Usage {
        &self.usage
    }
    pub fn observe_usage(&mut self, snapshot: Usage) {
        merge_usage(&mut self.usage, snapshot);
    }
    pub fn into_usage(self) -> Usage {
        self.usage
    }

    /// Reads raw usage from `body` and returns `true` when `body` contains any usage field.
    pub fn observe(&mut self, body: &Value, format: WireFormat) -> bool {
        let Some(raw) = raw_usage(body, format) else {
            return false;
        };
        let decoded = decode_usage(raw, format);
        if decoded.usage == Usage::default() {
            return false;
        }
        self.totals.merge(&mut self.usage, decoded, format);
        true
    }
}

impl UsageTotals {
    pub(crate) fn merge(&mut self, usage: &mut Usage, decoded: DecodedUsage, format: WireFormat) {
        self.aggregate_input_tokens = decoded
            .aggregate_input_tokens
            .or(self.aggregate_input_tokens);
        self.explicit_total_tokens = decoded.explicit_total_tokens.or(self.explicit_total_tokens);
        merge_usage(usage, decoded.usage);
        // Cache counts may arrive after the prompt total. Subtract them only once.
        if let Some(input) = self.aggregate_input_tokens {
            usage.input_tokens = Some(uncached_input_tokens(
                input,
                usage.cached_input_tokens(),
                usage.cache_creation_input_tokens(),
            ));
        }
        usage.total_tokens =
            self.explicit_total_tokens
                .or_else(|| match self.aggregate_input_tokens {
                    Some(input) => input.checked_add(usage.output_tokens?),
                    None if format == WireFormat::AnthropicMessages => anthropic_total(usage),
                    None => usage.total_tokens,
                });
    }
}

/// Returns whether `body` is a terminal event carrying final usage for `format`.
pub fn is_final_usage_event(body: &Value, format: WireFormat) -> bool {
    match format {
        WireFormat::OpenAiChat => body
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty),
        WireFormat::OpenAiResponses => {
            codecs::responses::OpenAiResponsesStreamCodec.is_terminal_event(body)
        }
        WireFormat::AnthropicMessages => {
            body.get("type").and_then(Value::as_str) == Some("message_delta")
        }
        WireFormat::AmazonConverse => body.pointer("/metadata/usage").is_some(),
    }
}

fn raw_usage(body: &Value, format: WireFormat) -> Option<&Value> {
    body.get("usage").or_else(|| match format {
        WireFormat::OpenAiResponses => body.pointer("/response/usage"),
        WireFormat::AnthropicMessages => body.pointer("/message/usage"),
        WireFormat::AmazonConverse => body.pointer("/metadata/usage"),
        WireFormat::OpenAiChat => None,
    })
}

/// Extracts usage from a response body or stream event without validating content.
pub fn extract_usage(body: &Value, format: WireFormat) -> Usage {
    raw_usage(body, format).map_or_else(Usage::default, |raw| decode_usage(raw, format).usage)
}

fn decode_usage(raw: &Value, format: WireFormat) -> DecodedUsage {
    match format {
        WireFormat::OpenAiChat => codecs::openai_chat::OpenAiChatCodec::decode_usage_snapshot(raw),
        WireFormat::OpenAiResponses => {
            codecs::responses::OpenAiResponsesCodec::decode_usage_snapshot(raw)
        }
        WireFormat::AnthropicMessages => {
            codecs::anthropic::AnthropicMessagesCodec::decode_usage_snapshot(raw)
        }
        WireFormat::AmazonConverse => {
            let usage = codecs::converse::decode_usage(raw);
            DecodedUsage {
                explicit_total_tokens: usage.total_tokens,
                usage,
                aggregate_input_tokens: None,
            }
        }
    }
}

/// Subtracts cached and cache-write tokens from an OpenAI aggregate input count.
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

/// Extracts usage from a System One payload where uncached and cache counts are separate.
pub fn extract_system_one_usage(body: &Value) -> Usage {
    let Some(obj) = body.get("usage").and_then(Value::as_object) else {
        return Usage::default();
    };
    let u64_field = |k| obj.get(k).and_then(Value::as_u64);
    let mut cache = Usage::cache_details(
        u64_field("cached_input_tokens"),
        u64_field("cache_creation_input_tokens"),
    );
    if let Some(tokens) = u64_field("cache_creation_1h_input_tokens") {
        cache
            .get_or_insert_with(Default::default)
            .cache_creation_1h_input_tokens = Some(tokens);
    }
    Usage {
        provider_cost: obj
            .get("provider_cost")
            .and_then(codecs::common::valid_cost)
            .or_else(|| codecs::common::provider_cost(obj)),
        cost_details: codecs::common::cost_details(obj),
        input_tokens: u64_field("input_tokens"),
        cache,
        output_tokens: u64_field("output_tokens"),
        total_tokens: u64_field("total_tokens"),
        reasoning_tokens: u64_field("reasoning_tokens"),
    }
}
