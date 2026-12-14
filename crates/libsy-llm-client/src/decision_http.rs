// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retain billing evidence independently of HTTP status and decision validation.

use serde_json::Value;
use switchyard_protocol::{DecisionResponse, Usage};

use crate::client::convert_reqwest_error;
use crate::{LlmClientError, Result, metrics};

pub(crate) async fn finish(
    mut response: reqwest::Response,
    api_key: &str,
    error_usage: &mut Option<Usage>,
    parse_usage: fn(&Value) -> Usage,
    decode: impl FnOnce(&[u8]) -> Result<DecisionResponse>,
) -> Result<DecisionResponse> {
    let status = response.status();
    let headers = std::mem::take(response.headers_mut());
    let header_cost = headers
        .get("x-litellm-response-cost")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|usd| usd.is_finite() && *usd >= 0.0);
    let body = response.bytes().await.map_err(|error| {
        metrics::record_upstream_attempt(None);
        *error_usage = header_cost.map(|usd| Usage {
            provider_cost: Some(usd),
            ..Usage::default()
        });
        convert_reqwest_error(error)
    })?;
    metrics::record_upstream_attempt(Some(status.as_u16()));
    let json = serde_json::from_slice::<Value>(&body).ok();
    let wire = json.as_ref().and_then(|body| body.get("usage"));
    let body_cost = wire.and_then(|usage| {
        ["provider_cost", "cost"].iter().find_map(|key| {
            usage[*key]
                .as_f64()
                .filter(|usd| usd.is_finite() && *usd >= 0.0)
        })
    });
    let mut result = if status.is_success() {
        crate::payload_capture::record("response", || String::from_utf8_lossy(&body));
        decode(&body)
    } else {
        Err(LlmClientError::UpstreamHttp {
            status,
            body: String::from_utf8_lossy(&body).replace(api_key, "[REDACTED]"),
            headers: Box::new(headers),
        })
    };
    if let Ok(decision) = &mut result {
        decision.usage.provider_cost = decision
            .usage
            .provider_cost
            .filter(|usd| usd.is_finite() && *usd >= 0.0)
            .or(body_cost)
            .or(header_cost);
    } else {
        let mut usage = wire.map(parse_usage).unwrap_or_default();
        usage.provider_cost = body_cost.or(header_cost);
        if usage != Usage::default() {
            *error_usage = Some(usage);
        }
    }
    result
}
