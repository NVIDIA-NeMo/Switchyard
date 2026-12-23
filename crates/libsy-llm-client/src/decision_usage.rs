// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared response collection for observed buffered decision attempts.

use reqwest::{Request, StatusCode, header::HeaderMap};
use serde_json::Value;
use switchyard_protocol::Usage;

use crate::{Result, attempt_usage::AttemptUsageGuard, client::convert_reqwest_error, metrics};

/// Retains header and complete JSON usage even if a later body read fails.
pub(crate) async fn send_decision_request(
    client: &reqwest::Client,
    request: Request,
    attempt: &mut AttemptUsageGuard,
    extract_usage: fn(&Value) -> Usage,
) -> Result<(StatusCode, HeaderMap, Vec<u8>)> {
    if let Some(body) = request.body().and_then(reqwest::Body::as_bytes) {
        crate::payload_capture::record("request", || String::from_utf8_lossy(body));
    }
    let mut response = client
        .execute(request)
        .await
        .inspect_err(|_| metrics::record_upstream_attempt(None))
        .map_err(convert_reqwest_error)?;
    let status = response.status();
    let headers = std::mem::take(response.headers_mut());
    attempt.set_status(status.as_u16());
    attempt.capture_headers(&headers);
    let enabled = attempt.is_enabled();
    let body = collect_response_body(response, enabled, |value, is_final| {
        attempt.observe_usage(extract_usage(value), is_final);
    })
    .await
    .inspect_err(|_| metrics::record_upstream_attempt(None))
    .map_err(convert_reqwest_error)?;
    metrics::record_upstream_attempt(Some(status.as_u16()));
    Ok((status, headers, body))
}

/// Retains complete JSON billing before a truncated body or response deadline discards it.
pub(crate) async fn collect_response_body(
    mut response: reqwest::Response,
    enabled: bool,
    mut observe: impl FnMut(&Value, bool),
) -> std::result::Result<Vec<u8>, reqwest::Error> {
    if !enabled {
        return response.bytes().await.map(|body| body.to_vec());
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        body.extend_from_slice(&chunk);
        if chunk.iter().rev().find(|byte| !byte.is_ascii_whitespace()) == Some(&b'}')
            && let Ok(value) = serde_json::from_slice::<Value>(&body)
        {
            observe(&value, false);
        }
    }
    if let Ok(value) = serde_json::from_slice::<Value>(&body) {
        observe(&value, true);
    }
    Ok(body)
}

/// System One already uses the normalized usage shape rather than aggregate OpenAI counts.
pub(crate) fn system_one_usage(body: &Value) -> Usage {
    let Some(value) = body.get("usage") else {
        return Usage::default();
    };
    let provider_cost = ["provider_cost", "cost"].into_iter().find_map(|field| {
        value
            .get(field)
            .and_then(Value::as_f64)
            .filter(|cost| cost.is_finite() && *cost >= 0.0)
    });
    let cost_details = value
        .pointer("/cost_details/upstream_inference_cost")
        .and_then(Value::as_f64)
        .filter(|cost| cost.is_finite() && *cost >= 0.0)
        .map(|cost| switchyard_protocol::CostDetails {
            upstream_inference_cost: Some(cost),
        });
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
        provider_cost,
        cost_details,
        input_tokens: value.get("input_tokens").and_then(Value::as_u64),
        cache,
        output_tokens: value.get("output_tokens").and_then(Value::as_u64),
        total_tokens: value.get("total_tokens").and_then(Value::as_u64),
        reasoning_tokens: value.get("reasoning_tokens").and_then(Value::as_u64),
    }
}

/// OpenAI Decisions uses the same aggregate input and cache detail shape as Responses.
pub(crate) fn openai_decision_usage(body: &Value) -> Usage {
    switchyard_translation::extract_usage(body, switchyard_translation::WireFormat::OpenAiResponses)
}
