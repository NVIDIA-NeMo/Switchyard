// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Usage extraction works even when response decoding fails.

use serde_json::json;
use switchyard_translation::{
    CostDetails, Usage, UsageAccumulator, WireFormat, extract_system_one_usage, extract_usage,
    is_final_usage_event,
};

#[test]
fn extract_usage_handles_all_formats_and_fail_closed_cases() {
    let chat = extract_usage(
        &json!({"error": {"message": "fail"}, "usage": {
            "prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107,
            "prompt_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20},
            "cost": 0.0, "cost_details": {"upstream_inference_cost": 0.012}
        }}),
        WireFormat::OpenAiChat,
    );
    let responses = extract_usage(
        &json!({"type": "response.failed", "response": {"usage": {
            "input_tokens": 100, "output_tokens": 7, "total_tokens": 107,
            "input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20},
            "cost": 0.0, "cost_details": {"upstream_inference_cost": 0.012}
        }}}),
        WireFormat::OpenAiResponses,
    );
    assert_eq!(chat, responses);
    assert_eq!(
        (
            chat.input_tokens,
            chat.cached_input_tokens(),
            chat.cache_creation_input_tokens(),
            chat.output_tokens,
            chat.total_tokens,
            chat.provider_cost,
            chat.upstream_inference_cost()
        ),
        (
            Some(50),
            Some(30),
            Some(20),
            Some(7),
            Some(107),
            Some(0.0),
            Some(0.012)
        )
    );

    let anthropic = extract_usage(
        &json!({"type": "message_start", "message": {"usage": {"input_tokens": 10, "output_tokens": 0, "cache_read_input_tokens": 30, "cache_creation_input_tokens": 20, "cache_creation": {"ephemeral_1h_input_tokens": 15}, "cost": 0.0}}}),
        WireFormat::AnthropicMessages,
    );
    assert_eq!(
        (
            anthropic.input_tokens,
            anthropic.cached_input_tokens(),
            anthropic.cache_creation_input_tokens(),
            anthropic
                .cache
                .as_ref()
                .and_then(|c| c.cache_creation_1h_input_tokens),
            anthropic.output_tokens,
            anthropic.total_tokens,
            anthropic.provider_cost
        ),
        (
            Some(10),
            Some(30),
            Some(20),
            Some(15),
            Some(0),
            Some(60),
            Some(0.0)
        )
    );

    let converse = extract_usage(
        &json!({"metadata": {"usage": {"inputTokens": 10, "outputTokens": 2, "totalTokens": 62, "cacheReadInputTokens": 30, "cacheWriteInputTokens": 20}}}),
        WireFormat::AmazonConverse,
    );
    assert_eq!(
        (
            converse.input_tokens,
            converse.cached_input_tokens(),
            converse.cache_creation_input_tokens()
        ),
        (Some(10), Some(30), Some(20))
    );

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
    let bad_cost = extract_usage(
        &json!({"usage": {"input_tokens": 0, "cost": -1.0}}),
        WireFormat::OpenAiResponses,
    );
    assert_eq!(
        (
            bad_cost.input_tokens,
            bad_cost.output_tokens,
            bad_cost.provider_cost
        ),
        (Some(0), None, None)
    );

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
    ] {
        let u = extract_usage(&body, format);
        assert_eq!(
            (u.input_tokens, u.output_tokens, u.total_tokens),
            (Some(u64::MAX), Some(1), None)
        );
    }
}

#[test]
fn accumulator_merges_sparse_normalized_and_converse_snapshots() {
    let mut resp = UsageAccumulator::default();
    assert!(resp.observe(
        &json!({"usage": {"input_tokens": 100, "total_tokens": 0, "cost": 0.0}}),
        WireFormat::OpenAiResponses
    ));
    assert!(resp.observe(&json!({"response": {"usage": {"output_tokens": 2, "input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20}}}}), WireFormat::OpenAiResponses));
    assert_eq!(
        (
            resp.usage().input_tokens,
            resp.usage().total_tokens,
            resp.usage().provider_cost
        ),
        (Some(50), Some(0), Some(0.0))
    );

    let mut chat = UsageAccumulator::default();
    assert!(chat.observe(
        &json!({"usage": {"prompt_tokens": 100}}),
        WireFormat::OpenAiChat
    ));
    assert!(chat.observe(&json!({"usage": {"completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20}}}), WireFormat::OpenAiChat));
    assert_eq!(
        chat.into_usage(),
        extract_usage(
            &json!({"usage": {"prompt_tokens": 100, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20}}}),
            WireFormat::OpenAiChat
        )
    );

    let mut norm = UsageAccumulator::default();
    norm.observe_usage(Usage {
        input_tokens: Some(10),
        provider_cost: Some(0.4),
        cost_details: Some(CostDetails {
            upstream_inference_cost: Some(0.2),
        }),
        cache: Usage::cache_details(Some(3), Some(2)),
        ..Usage::default()
    });
    norm.observe_usage(Usage {
        input_tokens: Some(0),
        provider_cost: Some(0.0),
        cost_details: Some(CostDetails {
            upstream_inference_cost: Some(-0.5),
        }),
        cache: Usage::cache_details(None, Some(0)),
        ..Usage::default()
    });
    let u = norm.into_usage();
    assert_eq!(
        (
            u.input_tokens,
            u.output_tokens,
            u.provider_cost,
            u.upstream_inference_cost(),
            u.cached_input_tokens(),
            u.cache_creation_input_tokens()
        ),
        (Some(0), None, Some(0.0), Some(0.2), Some(3), Some(0))
    );

    let mut conv = UsageAccumulator::default();
    conv.observe(
        &json!({"usage": {"cacheWriteInputTokens": 20}}),
        WireFormat::AmazonConverse,
    );
    conv.observe(&json!({"metadata": {"usage": {"cacheDetails": [{"ttl": "1h", "inputTokens": "unknown"}]}}}), WireFormat::AmazonConverse);
    assert_eq!(conv.usage().cache_creation_input_tokens(), Some(20));
    conv.observe(
        &json!({"usage": {"cacheDetails": [{"ttl": "1h", "inputTokens": 0}]}}),
        WireFormat::AmazonConverse,
    );
    assert_eq!(conv.usage().cache_creation_input_tokens(), Some(0));
}

#[test]
fn final_usage_event_detection_covers_all_formats() {
    for (format, body, expected) in [
        (WireFormat::OpenAiChat, json!({"choices": []}), true),
        (
            WireFormat::OpenAiChat,
            json!({"choices": [{"delta": {"content": "hi"}}]}),
            false,
        ),
        (
            WireFormat::OpenAiResponses,
            json!({"type": "response.completed"}),
            true,
        ),
        (
            WireFormat::OpenAiResponses,
            json!({"type": "response.failed"}),
            true,
        ),
        (
            WireFormat::OpenAiResponses,
            json!({"type": "response.incomplete"}),
            true,
        ),
        (
            WireFormat::OpenAiResponses,
            json!({"type": "response.created"}),
            false,
        ),
        (
            WireFormat::AnthropicMessages,
            json!({"type": "message_delta"}),
            true,
        ),
        (
            WireFormat::AnthropicMessages,
            json!({"type": "message_start"}),
            false,
        ),
        (
            WireFormat::AmazonConverse,
            json!({"metadata": {"usage": {"inputTokens": 1}}}),
            true,
        ),
        (
            WireFormat::AmazonConverse,
            json!({"contentBlockDelta": {}}),
            false,
        ),
    ] {
        assert_eq!(is_final_usage_event(&body, format), expected, "{format:?}");
    }
}

#[test]
fn system_one_usage_preserves_cache_and_cost_fields() {
    assert_eq!(extract_system_one_usage(&json!({})), Usage::default());
    let u = extract_system_one_usage(
        &json!({"usage": {"input_tokens": 50, "cached_input_tokens": 30, "cache_creation_input_tokens": 20, "cache_creation_1h_input_tokens": 15, "output_tokens": 7, "total_tokens": 107, "reasoning_tokens": 4, "provider_cost": 0.05, "cost": 0.99, "cost_details": {"upstream_inference_cost": 0.012}}}),
    );
    assert_eq!(
        (
            u.input_tokens,
            u.cached_input_tokens(),
            u.cache_creation_input_tokens(),
            u.cache
                .as_ref()
                .and_then(|c| c.cache_creation_1h_input_tokens),
            u.output_tokens,
            u.total_tokens,
            u.reasoning_tokens,
            u.provider_cost,
            u.upstream_inference_cost()
        ),
        (
            Some(50),
            Some(30),
            Some(20),
            Some(15),
            Some(7),
            Some(107),
            Some(4),
            Some(0.05),
            Some(0.012)
        )
    );
    assert_eq!(
        extract_system_one_usage(&json!({"usage": {"provider_cost": -1.0, "cost": 0.0}}))
            .provider_cost,
        Some(0.0)
    );
}
