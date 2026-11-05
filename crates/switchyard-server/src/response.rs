// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Response encoding glue for libsy server endpoints.

use std::error::Error;
use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::response::{IntoResponse, Response as HttpResponse};
use switchyard_protocol::{LlmResponse, ProviderExtensions, Response as AlgorithmResponse};
use switchyard_translation::{WireFormat, encode_stream_with_extensions};

use crate::sse::frame_stream;
use switchyard_llm_client::observed_translation;

type BoxError = Box<dyn Error + Send + Sync>;

/// Encodes a libsy response into the endpoint's wire format, reporting
/// `served_model` as the response model so the body names the model that
/// answered rather than the route the caller addressed.
pub(crate) fn into_http_response(
    response: AlgorithmResponse,
    target_format: WireFormat,
    served_model: Option<String>,
    request_extensions: ProviderExtensions,
    redactor: Arc<crate::redaction::Redactor>,
    started: Instant,
) -> Result<HttpResponse, BoxError> {
    match response.llm_response {
        LlmResponse::Agg(response) => {
            let body = observed_translation::encode_response(
                &response,
                target_format,
                served_model.as_deref(),
                &request_extensions,
            )?;
            Ok(Json(body).into_response())
        }
        LlmResponse::Stream(stream) => {
            let observed_model = served_model
                .clone()
                .unwrap_or_else(|| "unknown".to_string());
            let events = encode_stream_with_extensions(
                stream,
                target_format,
                served_model,
                &request_extensions,
            )?;
            Ok(frame_stream(
                events,
                target_format,
                redactor,
                Some((started, observed_model)),
            )
            .into_response())
        }
    }
}
