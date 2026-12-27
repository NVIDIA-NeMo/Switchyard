// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dispatches decision HTTP requests and reports per-attempt usage.

use std::time::Duration;

use reqwest::{Url, header::HeaderValue};
use serde::de::DeserializeOwned;
use serde_json::Value;
use switchyard_observability::UsageStats;
use switchyard_protocol::{CallPurpose, CallUsageContext, DecisionRequest, DecisionResponse};

use crate::attempt_usage::{AttemptUsageGuard, UsageFormat, read_response_body};
use crate::{LlmClientError, Result, client::convert_reqwest_error, metrics};

pub(crate) type DecisionDecoder =
    fn(DecisionRequest, &[u8], Option<serde_json::Result<Value>>) -> Result<DecisionResponse>;

pub(crate) fn decode_json<T: DeserializeOwned>(
    body: &[u8],
    parsed: Option<serde_json::Result<Value>>,
) -> Result<T> {
    match parsed {
        Some(Ok(value)) => serde_json::from_value(value),
        Some(Err(error)) => Err(error),
        None => serde_json::from_slice(body),
    }
    .map_err(|source| LlmClientError::InvalidResponse {
        source: Box::new(source),
    })
}

pub(crate) struct DecisionEndpoint {
    pub(crate) usage: UsageStats,
    client: reqwest::Client,
    url: Url,
    api_key: Option<String>,
    format: UsageFormat,
    name: &'static str,
}

impl DecisionEndpoint {
    pub(crate) fn new(
        url: Url,
        api_key: Option<String>,
        timeout: Duration,
        format: UsageFormat,
        name: &'static str,
    ) -> Result<Self> {
        if let Some(api_key) = &api_key
            && HeaderValue::try_from(format!("Bearer {api_key}")).is_err()
        {
            return Err(LlmClientError::Configuration {
                message: format!("{name} API key is not a valid HTTP header value"),
            });
        }
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(convert_reqwest_error)?;
        Ok(Self {
            usage: Default::default(),
            client,
            url,
            api_key,
            format,
            name,
        })
    }

    pub(crate) async fn call(
        &self,
        request: DecisionRequest,
        context: Option<CallUsageContext>,
        encoded: Value,
        decode: DecisionDecoder,
    ) -> Result<DecisionResponse> {
        let mut builder = self.client.post(self.url.clone());
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key);
        }
        let outgoing = builder
            .json(&encoded)
            .build()
            .map_err(convert_reqwest_error)?;
        drop(encoded);
        if let Some(body) = outgoing.body().and_then(reqwest::Body::as_bytes) {
            crate::payload_capture::record("request", || String::from_utf8_lossy(body));
        }
        let mut attempt = context
            .or_else(|| {
                self.usage
                    .call(request.model.as_ref()?, CallPurpose::Decision)
            })
            .map(|context| AttemptUsageGuard::dispatched(context, false, self.format));
        let result = self.send(outgoing, attempt.as_mut(), request, decode).await;
        if let Some(mut attempt) = attempt {
            attempt.finish_ok(result.is_ok());
        }
        result
    }

    async fn send(
        &self,
        request: reqwest::Request,
        mut attempt: Option<&mut AttemptUsageGuard>,
        decision_request: DecisionRequest,
        decode: DecisionDecoder,
    ) -> Result<DecisionResponse> {
        let failure = |error| {
            metrics::record_upstream_attempt(None);
            convert_reqwest_error(error)
        };
        let mut response = self.client.execute(request).await.map_err(failure)?;
        let status = response.status();
        if let Some(guard) = &mut attempt {
            guard.capture_response(&response);
        }
        let headers = std::mem::take(response.headers_mut());
        let (body, parsed) = read_response_body(response, attempt)
            .await
            .map_err(failure)?;
        metrics::record_upstream_attempt(Some(status.as_u16()));
        if !status.is_success() {
            let text = String::from_utf8_lossy(&body);
            let body = match &self.api_key {
                Some(key) => text.replace(key, "[REDACTED]"),
                None => text.into_owned(),
            };
            return Err(LlmClientError::UpstreamHttp {
                status,
                body,
                headers: Box::new(headers),
            });
        }
        crate::payload_capture::record("response", || String::from_utf8_lossy(&body));
        tracing::trace!(body = %String::from_utf8_lossy(&body), "{} decision response", self.name);
        decode(decision_request, &body, parsed)
    }
}
