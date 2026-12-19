// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Forwards a System One body through a passthrough route's targets, in order.

use axum::extract::State;
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use axum::{Extension, Json};
use reqwest::Url;
use serde_json::{Value, json};
use std::time::Instant;
use tracing::Instrument;

use switchyard_protocol::{Metadata, Request};
use switchyard_runner::require_target_labels;

use crate::{ActiveDeployment, ServerState, error_response};

const REQUIRED_LABELS_HEADER: &str = "x-switchyard-required-labels";

/// Posts `body` to each passthrough target until one accepts it.
pub(super) async fn proxy(
    State(state): State<ServerState>,
    Extension(deployment): Extension<ActiveDeployment>,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let span = crate::observability::request_span(&headers);
    proxy_inner(state, deployment, headers, body)
        .instrument(span)
        .await
}

async fn proxy_inner(
    state: ServerState,
    deployment: ActiveDeployment,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(mut body) = match body {
        Ok(body) if body.0.is_object() => body,
        Ok(_) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "request body must be a JSON object",
                "invalid_request_error",
                "invalid_body",
            );
        }
        Err(error) => {
            return error_response(
                error.status(),
                format!("Request body must be valid JSON: {error}"),
                "invalid_request_error",
                "invalid_body",
            );
        }
    };
    if body.get("state").is_none() || body.get("questions").is_none() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "request body must include state and questions",
            "invalid_request_error",
            "invalid_body",
        );
    }
    let Some(route_model) = body.get("model").and_then(Value::as_str).map(str::trim) else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "request body must include a non-empty string model",
            "invalid_request_error",
            "invalid_body",
        );
    };
    if route_model.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "request body must include a non-empty string model",
            "invalid_request_error",
            "invalid_body",
        );
    }
    let runner = deployment.runner;
    let Some(route) = runner.route(route_model) else {
        return error_response(
            StatusCode::NOT_FOUND,
            format!("No route registered for model {route_model}"),
            "model_not_found",
            "model_not_found",
        );
    };
    let request = match system_one_request(route_model, &headers) {
        Ok(request) => request,
        Err(message) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                message,
                "invalid_request_error",
                "invalid_request_error",
            );
        }
    };
    let hops = match route.system_one_hops(&request) {
        Ok(hops) => hops,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                error.to_string(),
                "invalid_request_error",
                "invalid_request_error",
            );
        }
    };
    tracing::Span::current().record("switchyard.route", route_model);
    let caller_authorization = headers.get(AUTHORIZATION).cloned();
    let route_deadline = Instant::now() + hops[0].timeout;
    let mut last_failure: Option<Response> = None;
    for hop in &hops {
        let remaining = route_deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let Some(url) = system_one_endpoint(&hop.base_url) else {
            last_failure = Some(error_response(
                StatusCode::BAD_GATEWAY,
                format!(
                    "target {} has a base_url that is not an absolute HTTP URL",
                    hop.model
                ),
                "api_error",
                "api_error",
            ));
            continue;
        };
        if cleartext_remote(&url) && (hop.bearer.is_some() || caller_authorization.is_some()) {
            last_failure = Some(error_response(
                StatusCode::BAD_GATEWAY,
                format!(
                    "target {} cannot send a credential to a non-loopback host over plain HTTP",
                    hop.model
                ),
                "api_error",
                "api_error",
            ));
            continue;
        }
        body["model"] = json!(hop.model.as_str());
        let mut request = state.fallback_http.post(url).json(&body);
        if let Some(bearer) = &hop.bearer {
            request = request.bearer_auth(bearer);
        } else if let Some(authorization) = &caller_authorization {
            request = request.header(AUTHORIZATION, authorization);
        }
        let remaining = route_deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let response = match request.timeout(remaining.min(hop.timeout)).send().await {
            Ok(response) => response,
            Err(error) => {
                last_failure = Some(error_response(
                    StatusCode::BAD_GATEWAY,
                    format!(
                        "system one upstream {} is unreachable: {}",
                        hop.model,
                        error.without_url()
                    ),
                    "api_error",
                    "api_error",
                ));
                continue;
            }
        };
        let status = response.status();
        let content_type = response.headers().get(CONTENT_TYPE).cloned();
        let bytes = match response.bytes().await {
            Ok(bytes) => bytes,
            Err(error) => {
                last_failure = Some(error_response(
                    StatusCode::BAD_GATEWAY,
                    format!(
                        "system one upstream {} closed before the body: {}",
                        hop.model,
                        error.without_url()
                    ),
                    "api_error",
                    "api_error",
                ));
                continue;
            }
        };
        let http_status = StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        if status.is_success() {
            tracing::Span::current().record("switchyard.model", hop.model.as_str());
            return upstream_response(http_status, content_type, bytes.to_vec());
        }
        let failure = upstream_response(http_status, content_type, bytes.to_vec());
        if is_failover_status(status) {
            last_failure = Some(failure);
            continue;
        }
        return failure;
    }
    last_failure.unwrap_or_else(|| {
        error_response(
            StatusCode::BAD_GATEWAY,
            "system one route produced no upstream response",
            "api_error",
            "api_error",
        )
    })
}

/// 403, 408, 429, and any 5xx are reasons to try the next target.
fn is_failover_status(status: reqwest::StatusCode) -> bool {
    matches!(
        status,
        reqwest::StatusCode::FORBIDDEN
            | reqwest::StatusCode::REQUEST_TIMEOUT
            | reqwest::StatusCode::TOO_MANY_REQUESTS
    ) || status.is_server_error()
}

/// Host assessment for this call. The JSON body is not a source of labels.
fn system_one_request(route_model: &str, headers: &HeaderMap) -> Result<Request, String> {
    let mut request = Request::default();
    request.llm_request.model = Some(route_model.to_owned());
    request.metadata = Some(Metadata::from_headers(headers));
    if let Some(labels) = required_labels(headers)? {
        require_target_labels(&mut request, labels).map_err(|error| error.to_string())?;
    }
    Ok(request)
}

/// `None` means the host sent no assessment. `Some` empty means an explicit empty assessment.
fn required_labels(headers: &HeaderMap) -> Result<Option<Vec<String>>, String> {
    let Some(value) = headers.get(REQUIRED_LABELS_HEADER) else {
        return Ok(None);
    };
    let value = value
        .to_str()
        .map_err(|_| "x-switchyard-required-labels must be UTF-8".to_owned())?;
    let labels: Vec<String> = value
        .split(',')
        .map(str::trim)
        .filter(|label| !label.is_empty())
        .map(str::to_owned)
        .collect();
    Ok(Some(labels))
}

/// A credential on plain HTTP is limited to a loopback host.
fn cleartext_remote(url: &Url) -> bool {
    if url.scheme() != "http" {
        return false;
    }
    match url.host() {
        Some(url::Host::Domain(domain)) => !domain.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(address)) => !address.is_loopback(),
        Some(url::Host::Ipv6(address)) => !address.is_loopback(),
        None => true,
    }
}

fn system_one_endpoint(base_url: &str) -> Option<Url> {
    let mut url = Url::parse(base_url).ok()?;
    if !matches!(url.scheme(), "http" | "https") {
        return None;
    }
    let mut path = url.path().trim_end_matches('/').to_string();
    if path.ends_with("/v1") {
        path.push_str("/systemone");
    } else {
        path.push_str("/v1/systemone");
    }
    url.set_path(&path);
    Some(url)
}

fn upstream_response(
    status: StatusCode,
    content_type: Option<HeaderValue>,
    body: Vec<u8>,
) -> Response {
    let mut response = Response::new(axum::body::Body::from(body));
    *response.status_mut() = status;
    if let Some(content_type) = content_type {
        response.headers_mut().insert(CONTENT_TYPE, content_type);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::cleartext_remote;
    use reqwest::Url;

    #[test]
    fn ipv6_loopback_can_carry_a_credential_over_plain_http() {
        let loopback = Url::parse("http://[::1]:8000/v1").unwrap();
        assert!(!cleartext_remote(&loopback));
        let remote = Url::parse("http://[2001:db8::1]/v1").unwrap();
        assert!(cleartext_remote(&remote));
    }
}
