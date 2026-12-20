// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde_json::json;
use switchyard_protocol::Request;
use switchyard_runner::{Runner, SystemOneClock};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request as MockRequest, ResponseTemplate};

struct FakeClock {
    now: Mutex<Instant>,
}

impl FakeClock {
    fn new() -> Self {
        Self {
            now: Mutex::new(Instant::now()),
        }
    }

    fn advance(&self, duration: Duration) {
        *self.now.lock() += duration;
    }
}

impl SystemOneClock for FakeClock {
    fn now(&self) -> Instant {
        *self.now.lock()
    }

    fn sleep<'a>(&'a self, duration: Duration) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        self.advance(duration);
        Box::pin(async {})
    }
}

#[tokio::test]
async fn system_one_deadline_uses_the_injected_clock() -> Result<(), Box<dyn std::error::Error>> {
    let first = MockServer::start().await;
    let second = MockServer::start().await;
    let clock = Arc::new(FakeClock::new());
    let advancing = Arc::clone(&clock);
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(move |_: &MockRequest| {
            advancing.advance(Duration::from_millis(80));
            ResponseTemplate::new(429)
        })
        .mount(&first)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ok": true})))
        .expect(0)
        .mount(&second)
        .await;
    let source = format!(
        r#"
schema_version = 1

[llm_clients.first]
format = "openai_chat"
base_url = "{}/v1"
timeout_ms = 80
max_retries = 0

[llm_clients.second]
format = "openai_chat"
base_url = "{}/v1"
timeout_ms = 80
max_retries = 0

[targets.perplexity]
id = "perplexity/pplx-decider"
llm_client = "first"

[targets.jev]
id = "typesafe/jev"
llm_client = "second"

[routes.deciders]
id = "router/deciders"
type = "passthrough"
target = "perplexity"
fallbacks = ["jev"]
"#,
        first.uri(),
        second.uri()
    );
    let runner = Runner::from_toml(&source)?;
    let route = runner.route("router/deciders").expect("route");
    let mut request = Request::default();
    request.llm_request.model = Some("router/deciders".to_string());
    let response = route
        .proxy_system_one(
            &request,
            json!({
                "model": "router/deciders",
                "state": "refund",
                "questions": {"billing": {"type": "noul", "instructions": "billing?"}}
            }),
            None,
            clock.as_ref(),
        )
        .await?;
    assert_eq!(response.status, 429);
    Ok(())
}
