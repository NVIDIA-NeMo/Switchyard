// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passthrough System One hops: selection, deadline, retries, and failover.

use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant};

use reqwest::Url;
use serde_json::{Value, json};
use switchyard_llm_client::{
    SystemOnePassthroughClient, SystemOnePassthroughRequest, extra_header_carries_credential,
};
use switchyard_protocol::Request;

use crate::{Route, RunnerError, SystemOneHop};

const INITIAL_RETRY_DELAY: Duration = Duration::from_millis(250);
const MAX_RETRY_BACKOFF: Duration = Duration::from_secs(2);

/// Clock used for the shared System One deadline and retry waits.
pub trait SystemOneClock: Send + Sync {
    /// Current time on this clock.
    fn now(&self) -> Instant;

    /// Waits for `duration` on this clock.
    fn sleep<'a>(&'a self, duration: Duration) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>;
}

/// One System One reply ready for the HTTP adapter.
pub struct SystemOneProxyResponse {
    /// Status returned to the caller.
    pub status: u16,
    /// Content type returned to the caller, when the upstream named one.
    pub content_type: Option<String>,
    /// Body returned to the caller.
    pub body: Vec<u8>,
    /// Provider model that produced this reply, when a hop succeeded.
    pub model: Option<String>,
}

pub(crate) async fn proxy_system_one(
    route: &Route,
    client: &SystemOnePassthroughClient,
    request: &Request,
    mut body: Value,
    caller_authorization: Option<&str>,
    clock: &dyn SystemOneClock,
) -> Result<SystemOneProxyResponse, RunnerError> {
    let hops = route.system_one_hops(request)?;
    let route_deadline = clock.now() + hops[0].timeout;
    let mut last_failure: Option<SystemOneProxyResponse> = None;
    for hop in &hops {
        if remaining(clock, route_deadline).is_zero() {
            break;
        }
        let Some(url) = system_one_endpoint(&hop.base_url) else {
            last_failure = Some(gateway_failure(format!(
                "target {} has a base_url that is not an absolute HTTP URL",
                hop.model
            )));
            continue;
        };
        let authorization = hop_authorization(hop, caller_authorization);
        let sends_credential = hop.bearer.is_some()
            || authorization.is_some()
            || hop
                .extra_headers
                .keys()
                .any(|name| extra_header_carries_credential(name));
        if cleartext_remote(&url) && sends_credential {
            last_failure = Some(gateway_failure(format!(
                "target {} cannot send a credential to a non-loopback host over plain HTTP",
                hop.model
            )));
            continue;
        }
        body["model"] = json!(hop.model.as_str());
        let mut retries_used = 0_u32;
        loop {
            let remaining = remaining(clock, route_deadline);
            if remaining.is_zero() {
                break;
            }
            match client
                .post(SystemOnePassthroughRequest {
                    endpoint: url.clone(),
                    body: body.clone(),
                    bearer: hop.bearer.clone(),
                    authorization: authorization.clone(),
                    extra_headers: hop.extra_headers.clone(),
                    timeout: remaining.min(hop.timeout),
                })
                .await
            {
                Ok(response) => {
                    let proxy = SystemOneProxyResponse {
                        status: response.status,
                        content_type: response.content_type,
                        body: response.body,
                        model: Some(hop.model.as_str().to_string()),
                    };
                    if (200..300).contains(&response.status) {
                        if !response.body_complete {
                            return Ok(gateway_failure(format!(
                                "system one upstream {} returned success with an incomplete body",
                                hop.model
                            )));
                        }
                        return Ok(proxy);
                    }
                    if is_retryable_status(response.status)
                        && retries_used < hop.max_retries
                        && retry_same_hop(clock, route_deadline, retries_used).await
                    {
                        retries_used += 1;
                        last_failure = Some(proxy);
                        continue;
                    }
                    if is_failover_status(response.status, hop.fallback_on_rate_limit) {
                        last_failure = Some(proxy);
                        break;
                    }
                    return Ok(proxy);
                }
                Err(error) => {
                    last_failure = Some(gateway_failure(format!(
                        "system one upstream {} is unreachable: {error}",
                        hop.model
                    )));
                    if retries_used < hop.max_retries
                        && retry_same_hop(clock, route_deadline, retries_used).await
                    {
                        retries_used += 1;
                        continue;
                    }
                    break;
                }
            }
        }
        if remaining(clock, route_deadline).is_zero() {
            break;
        }
    }
    Ok(last_failure.unwrap_or_else(|| {
        gateway_failure("system one route produced no upstream response".to_string())
    }))
}

fn hop_authorization(hop: &SystemOneHop, caller_authorization: Option<&str>) -> Option<String> {
    if hop.bearer.is_some() {
        None
    } else if hop.forward_auth {
        caller_authorization.map(str::to_string)
    } else {
        None
    }
}

fn remaining(clock: &dyn SystemOneClock, deadline: Instant) -> Duration {
    deadline.saturating_duration_since(clock.now())
}

async fn retry_same_hop(
    clock: &dyn SystemOneClock,
    route_deadline: Instant,
    retries_used: u32,
) -> bool {
    let delay = retry_delay(u64::from(retries_used));
    if remaining(clock, route_deadline) <= delay {
        return false;
    }
    clock.sleep(delay).await;
    true
}

fn retry_delay(retry_number: u64) -> Duration {
    let multiplier = 1_u32 << retry_number.min(3);
    INITIAL_RETRY_DELAY
        .saturating_mul(multiplier)
        .min(MAX_RETRY_BACKOFF)
}

fn is_retryable_status(status: u16) -> bool {
    matches!(status, 408 | 429 | 500..=599)
}

fn is_failover_status(status: u16, fallback_on_rate_limit: bool) -> bool {
    matches!(status, 403 | 408)
        || (status == 429 && fallback_on_rate_limit)
        || (500..=599).contains(&status)
}

fn gateway_failure(message: String) -> SystemOneProxyResponse {
    SystemOneProxyResponse {
        status: 502,
        content_type: Some("application/json".to_string()),
        body: serde_json::to_vec(&json!({
            "error": {
                "message": message,
                "type": "api_error",
                "code": "api_error"
            }
        }))
        .unwrap_or_else(|_| message.into_bytes()),
        model: None,
    }
}

/// A credential on plain HTTP is limited to a loopback host.
pub(crate) fn cleartext_remote(url: &Url) -> bool {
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
