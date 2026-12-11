// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP request paths, errors, and response framing for the Bedrock Converse endpoints.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::rejection::{JsonRejection, PathRejection};
use axum::extract::{Path, Request, State};
use axum::handler::Handler;
use axum::http::{HeaderMap, StatusCode, header::CONTENT_TYPE};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use futures_util::StreamExt;
use serde_json::{Value, json};
use switchyard_translation::codecs::converse::encode_frame;
use switchyard_translation::{LlmStreamError, RawEventStream, WireFormat};

use crate::redaction::Redactor;
use crate::{ActiveDeployment, InferenceEndpoint, RequestStart, ServerState};

// Axum wildcards must end a route. Select the Converse operation before reading the
// body so other model operations can still reach the standalone fallback proxy.
// Only the final segment names the operation. A route ID may contain literal or encoded slashes.
pub(crate) async fn dispatch(
    State(state): State<ServerState>,
    request: Request,
    next: Next,
) -> Response {
    if !matches!(
        request.uri().path().rsplit('/').next(),
        Some("converse" | "converse-stream")
    ) {
        return next.run(request).await;
    }
    if request.method() != http::Method::POST {
        return (
            StatusCode::METHOD_NOT_ALLOWED,
            [(http::header::ALLOW, "POST")],
        )
            .into_response();
    }
    handler.call(request, state).await
}

async fn handler(
    State(state): State<ServerState>,
    Extension(deployment): Extension<ActiveDeployment>,
    Extension(started): Extension<RequestStart>,
    // Boto3 URL-encodes the model ID. Axum decodes the wildcard capture once.
    path: Result<Path<String>, PathRejection>,
    headers: HeaderMap,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let Ok(Path(path)) = path else {
        return invalid_model();
    };
    let Some((model, operation)) = path.rsplit_once('/') else {
        return invalid_model();
    };
    if model.starts_with("arn:") || model.trim().is_empty() {
        return invalid_model();
    }
    crate::handle_endpoint(
        state,
        deployment,
        started,
        headers,
        body,
        InferenceEndpoint::Converse {
            model: model.to_owned(),
            streaming: operation == "converse-stream",
        },
    )
    .await
}

fn invalid_model() -> Response {
    crate::render_error_response(
        crate::invalid_request_error(
            "Converse requires a nonempty route ID. ARN model IDs are unsupported.",
        ),
        WireFormat::AmazonConverse,
    )
}

pub(crate) fn error_type(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST
        | StatusCode::PAYLOAD_TOO_LARGE
        | StatusCode::UNSUPPORTED_MEDIA_TYPE
        | StatusCode::UNPROCESSABLE_ENTITY => "ValidationException",
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => "AccessDeniedException",
        StatusCode::NOT_FOUND => "ResourceNotFoundException",
        StatusCode::TOO_MANY_REQUESTS => "ThrottlingException",
        StatusCode::FAILED_DEPENDENCY => "ModelErrorException",
        StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT => "ModelTimeoutException",
        StatusCode::SERVICE_UNAVAILABLE => "ServiceUnavailableException",
        _ => "InternalServerException",
    }
}

pub(crate) fn stream_response(mut events: RawEventStream, redactor: Arc<Redactor>) -> Response {
    let frames = async_stream::stream! {
        while let Some(item) = events.next().await {
            let failed = item.is_err();
            let event = match item {
                Ok(event) => event,
                Err(LlmStreamError::Upstream(event)) => {
                    let event_type = event.pointer("/error/code")
                        .and_then(Value::as_str)
                        .or_else(|| event.as_object()?.keys().next().map(String::as_str))
                        .unwrap_or("error");
                    tracing::warn!(
                        event_type = %redactor.text(event_type.to_owned()),
                        "Converse stream ended with an upstream exception"
                    );
                    event
                }
                Err(LlmStreamError::Client(error)) => {
                    let summary = switchyard_runner::stream_error_summary(&error, None);
                    tracing::warn!(
                        error.kind = summary.kind.as_str(),
                        error.upstream_status = summary.upstream_status,
                        "Converse stream failed"
                    );
                    json!({"internalServerException": {"message": error.to_string()}})
                }
            };
            match encode_frame(&redactor.value(event)) {
                Ok(bytes) => yield Ok(bytes),
                Err(error) => {
                    let message = redactor.text(error.to_string());
                    tracing::warn!(error = %message, "Unable to frame Converse event");
                    yield encode_frame(&json!({"internalServerException": {"message": message}}));
                    break;
                }
            }
            if failed { break; }
        }
    };
    (
        [(CONTENT_TYPE, "application/vnd.amazon.eventstream")],
        Body::from_stream(frames),
    )
        .into_response()
}
