// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Forwards a System One body through a passthrough route's targets, in order.

use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use axum::{Extension, Json};
use serde_json::Value;
use tracing::Instrument;

use switchyard_protocol::{Metadata, Request};
use switchyard_runner::{SystemOneClock, SystemOneProxyResponse};

/// Production clock backed by the process monotonic clock.
struct RealSystemOneClock;

impl SystemOneClock for RealSystemOneClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn sleep<'a>(&'a self, duration: Duration) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(tokio::time::sleep(duration))
    }
}

use crate::{ActiveDeployment, ServerState, error_response, runner_error};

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
    _state: ServerState,
    deployment: ActiveDeployment,
    headers: HeaderMap,
    body: std::result::Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(body) = match body {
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
    let request = system_one_request(route_model, &headers);
    let caller_authorization = headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok());
    tracing::Span::current().record("switchyard.route", route_model);
    match route
        .proxy_system_one(&request, body, caller_authorization, &RealSystemOneClock)
        .await
    {
        Ok(response) => {
            if let Some(model) = &response.model
                && (200..300).contains(&response.status)
            {
                tracing::Span::current().record("switchyard.model", model.as_str());
            }
            upstream_response(response)
        }
        Err(error) => runner_error(error),
    }
}

/// Builds the in-process request. Public headers are not a source of host labels.
fn system_one_request(route_model: &str, headers: &HeaderMap) -> Request {
    let mut request = Request::default();
    request.llm_request.model = Some(route_model.to_owned());
    request.metadata = Some(Metadata::from_headers(headers));
    request
}

fn upstream_response(response: SystemOneProxyResponse) -> Response {
    let status = StatusCode::from_u16(response.status).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut http = Response::new(axum::body::Body::from(response.body));
    *http.status_mut() = status;
    if let Some(content_type) = response.content_type
        && let Ok(value) = HeaderValue::from_str(&content_type)
    {
        http.headers_mut().insert(CONTENT_TYPE, value);
    }
    http
}
