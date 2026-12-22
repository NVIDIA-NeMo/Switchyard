// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Buffered and streaming translation for Amazon Bedrock Converse (2023-09-30).

use serde_json::{Value, json};

use crate::Usage;

mod buffered;
pub(crate) mod stream;
pub use stream::{AmazonConverseStreamCodec, encode_frame};

pub use buffered::{
    AmazonConverseCodec, decode_request, decode_response, encode_request, encode_response,
};
pub(super) use buffered::{inline_image_part, s3_document, supported_document_extension};

pub(crate) const CONVERSE_NATIVE_FIELDS_KEY: &str = "switchyard_converse_fields";

// Temperature range: 0.0..=1.0.
// https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InferenceConfiguration.html#bedrock-Type-runtime_InferenceConfiguration-temperature
pub(crate) const MAX_TEMPERATURE: f64 = 1.0;

// https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InferenceConfiguration.html
const MAX_STOP_SEQUENCES: usize = 2_500;

// Converse omits a response ID, so assign one to each decoded response.
fn new_response_id() -> String {
    format!("converse_id_{}", uuid::Uuid::now_v7())
}

fn usage_fields(usage: &Usage) -> Value {
    let read = usage.cached_input_tokens();
    let written = usage.cache_creation_input_tokens();
    let mut wire = json!({
        "inputTokens":usage.input_tokens.unwrap_or(0),
        "outputTokens":usage.output_tokens.unwrap_or(0),
        "totalTokens":crate::codecs::common::total_tokens(usage).unwrap_or(0),
    });
    if let Some(read) = read {
        wire["cacheReadInputTokens"] = read.into();
    }
    if let Some(written) = written {
        wire["cacheWriteInputTokens"] = written.into();
    }
    if let Some(hour) = usage
        .cache
        .as_ref()
        .and_then(|cache| cache.cache_creation_1h_input_tokens)
    {
        let mut details = vec![json!({"ttl":"1h", "inputTokens":hour})];
        if let Some(short) = written
            .and_then(|total| total.checked_sub(hour))
            .filter(|short| *short > 0)
        {
            details.push(json!({"ttl":"5m", "inputTokens":short}));
        }
        wire["cacheDetails"] = details.into();
    }
    wire
}

fn decode_usage(value: &Value) -> Usage {
    let cache_details = value["cacheDetails"].as_array();
    let cache_writes = value["cacheWriteInputTokens"].as_u64().or_else(|| {
        cache_details.map(|details| {
            details
                .iter()
                .filter_map(|detail| detail["inputTokens"].as_u64())
                .fold(0_u64, u64::saturating_add)
        })
    });
    let mut cache = Usage::cache_details(value["cacheReadInputTokens"].as_u64(), cache_writes);
    if let Some(tokens) = cache_details
        .and_then(|details| details.iter().find(|entry| entry["ttl"] == "1h"))
        .and_then(|entry| entry["inputTokens"].as_u64())
    {
        cache
            .get_or_insert_with(Default::default)
            .cache_creation_1h_input_tokens = Some(tokens);
    }
    Usage {
        input_tokens: value["inputTokens"].as_u64(),
        output_tokens: value["outputTokens"].as_u64(),
        total_tokens: value["totalTokens"].as_u64(),
        cache,
        ..Default::default()
    }
}
