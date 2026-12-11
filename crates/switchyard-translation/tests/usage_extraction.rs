// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Billing evidence remains available when semantic response decoding cannot succeed.

use serde_json::json;
use switchyard_translation::{
    CostDetails, Usage, UsageAccumulator, WireFormat, extract_usage, is_final_usage_event,
};

#[test]
fn raw_error_usage_uses_the_same_cache_exclusive_openai_normalization() {
    let chat = extract_usage(
        &json!({"error": {"message": "charged failure"}, "usage": {
            "prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107,
            "prompt_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20},
            "cost": 0.0, "cost_details": {"upstream_inference_cost": 0.012}
        }}),
        WireFormat::OpenAiChat,
    );
    let responses = extract_usage(
        &json!({"type": "response.failed", "response": {
            "error": {"message": "charged failure"}, "usage": {
                "input_tokens": 100, "output_tokens": 7, "total_tokens": 107,
                "input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20},
                "cost": 0.0, "cost_details": {"upstream_inference_cost": 0.012}
            }
        }}),
        WireFormat::OpenAiResponses,
    );
    assert_eq!(chat, responses);
    assert_eq!(chat.input_tokens, Some(50));
    assert_eq!(chat.cached_input_tokens(), Some(30));
    assert_eq!(chat.cache_creation_input_tokens(), Some(20));
    assert_eq!(chat.output_tokens, Some(7));
    assert_eq!(chat.total_tokens, Some(107));
    assert_eq!(chat.provider_cost, Some(0.0));
    assert_eq!(chat.upstream_inference_cost(), Some(0.012));
}

#[test]
fn initial_anthropic_usage_is_available_before_the_stream_finishes() {
    let usage = extract_usage(
        &json!({"type": "message_start", "message": {"usage": {
            "input_tokens": 10, "output_tokens": 0,
            "cache_read_input_tokens": 30, "cache_creation_input_tokens": 20,
            "cache_creation": {"ephemeral_1h_input_tokens": 15}, "cost": 0.0
        }}}),
        WireFormat::AnthropicMessages,
    );
    assert_eq!(usage.input_tokens, Some(10));
    assert_eq!(usage.cached_input_tokens(), Some(30));
    assert_eq!(usage.cache_creation_input_tokens(), Some(20));
    assert_eq!(
        usage
            .cache
            .as_ref()
            .and_then(|cache| cache.cache_creation_1h_input_tokens),
        Some(15)
    );
    assert_eq!(usage.output_tokens, Some(0));
    assert_eq!(usage.total_tokens, Some(60));
    assert_eq!(usage.provider_cost, Some(0.0));
}

#[test]
fn missing_fields_remain_unknown_and_invalid_cost_is_not_a_charge() {
    for format in [
        WireFormat::OpenAiChat,
        WireFormat::OpenAiResponses,
        WireFormat::AnthropicMessages,
        WireFormat::AmazonConverse,
    ] {
        assert_eq!(
            extract_usage(&json!({"error": "failed"}), format),
            Usage::default()
        );
    }
    let usage = extract_usage(
        &json!({"usage": {"input_tokens": 0, "cost": -1.0}}),
        WireFormat::OpenAiResponses,
    );
    assert_eq!(usage.input_tokens, Some(0));
    assert_eq!(usage.output_tokens, None);
    assert_eq!(usage.provider_cost, None);
}

#[test]
fn converse_metadata_usage_keeps_separate_cache_counts() {
    let usage = extract_usage(
        &json!({"metadata": {"usage": {
            "inputTokens": 10, "outputTokens": 2, "totalTokens": 62,
            "cacheReadInputTokens": 30, "cacheWriteInputTokens": 20
        }}}),
        WireFormat::AmazonConverse,
    );
    assert_eq!(usage.input_tokens, Some(10));
    assert_eq!(usage.cached_input_tokens(), Some(30));
    assert_eq!(usage.cache_creation_input_tokens(), Some(20));
}

#[test]
fn overflowing_totals_stay_unknown_without_losing_reported_counts() {
    for (format, body) in [
        (
            WireFormat::OpenAiChat,
            json!({"usage": {"prompt_tokens": u64::MAX, "completion_tokens": 1}}),
        ),
        (
            WireFormat::OpenAiResponses,
            json!({"usage": {"input_tokens": u64::MAX, "output_tokens": 1}}),
        ),
        (
            WireFormat::AnthropicMessages,
            json!({"usage": {"input_tokens": u64::MAX, "output_tokens": 1}}),
        ),
        (
            WireFormat::AmazonConverse,
            json!({"usage": {"inputTokens": u64::MAX, "outputTokens": 1}}),
        ),
    ] {
        let usage = extract_usage(&body, format);
        assert_eq!(usage.input_tokens, Some(u64::MAX));
        assert_eq!(usage.output_tokens, Some(1));
        assert_eq!(usage.total_tokens, None);
    }
}

#[test]
fn sparse_snapshots_keep_cache_normalization_explicit_totals_and_checked_sums() {
    let mut usage = UsageAccumulator::default();
    assert!(usage.observe(
        &json!({"usage": {"input_tokens": 100, "total_tokens": 0, "cost": 0.0}}),
        WireFormat::OpenAiResponses
    ));
    assert!(usage.observe(&json!({"response": {"usage": {"output_tokens": 2, "input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20}}}}), WireFormat::OpenAiResponses));
    assert_eq!(usage.usage().input_tokens, Some(50));
    assert_eq!(usage.usage().total_tokens, Some(0));
    assert_eq!(usage.usage().provider_cost, Some(0.0));
    for format in [WireFormat::OpenAiResponses, WireFormat::AnthropicMessages] {
        let mut usage = UsageAccumulator::default();
        usage.observe(&json!({"usage": {"input_tokens": u64::MAX}}), format);
        usage.observe(&json!({"usage": {"output_tokens": 1}}), format);
        assert_eq!(usage.usage().input_tokens, Some(u64::MAX));
        assert_eq!(usage.usage().output_tokens, Some(1));
        assert_eq!(usage.usage().total_tokens, None);
    }
    assert!(!is_final_usage_event(
        &json!({"type":"message_start"}),
        WireFormat::AnthropicMessages
    ));
    assert!(is_final_usage_event(
        &json!({"type":"response.failed"}),
        WireFormat::OpenAiResponses
    ));
}

#[test]
fn normalized_snapshots_preserve_missing_details_and_explicit_zeroes() {
    let mut usage = UsageAccumulator::default();
    usage.observe_usage(Usage {
        input_tokens: Some(10),
        provider_cost: Some(0.4),
        cost_details: Some(CostDetails {
            upstream_inference_cost: Some(0.2),
        }),
        cache: Usage::cache_details(Some(3), Some(2)),
        ..Usage::default()
    });
    usage.observe_usage(Usage {
        input_tokens: Some(0),
        provider_cost: Some(0.0),
        cost_details: Some(CostDetails::default()),
        cache: Usage::cache_details(None, Some(0)),
        ..Usage::default()
    });
    let usage = usage.into_usage();
    assert_eq!(usage.input_tokens, Some(0));
    assert_eq!(usage.provider_cost, Some(0.0));
    assert_eq!(usage.upstream_inference_cost(), Some(0.2));
    assert_eq!(usage.cached_input_tokens(), Some(3));
    assert_eq!(usage.cache_creation_input_tokens(), Some(0));
    assert_eq!(usage.output_tokens, None);
}

#[test]
fn invalid_converse_details_preserve_known_counts_but_explicit_zero_replaces_them() {
    let mut usage = UsageAccumulator::default();
    usage.observe(
        &json!({"usage": {"cacheWriteInputTokens": 20}}),
        WireFormat::AmazonConverse,
    );
    usage.observe(
        &json!({"metadata": {"usage": {"cacheDetails": [
            {"ttl": "1h", "inputTokens": "unknown"}
        ]}}}),
        WireFormat::AmazonConverse,
    );
    assert_eq!(usage.usage().cache_creation_input_tokens(), Some(20));
    usage.observe(
        &json!({"usage": {"cacheDetails": [{"ttl": "1h", "inputTokens": 0}]}}),
        WireFormat::AmazonConverse,
    );
    assert_eq!(usage.usage().cache_creation_input_tokens(), Some(0));
}
