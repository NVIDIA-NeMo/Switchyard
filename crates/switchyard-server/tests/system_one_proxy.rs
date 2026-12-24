// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! System One passthrough proxy: the first upstream refusal tries the next target.

use std::error::Error;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{Request, StatusCode};
use axum::routing::post;
use axum::{Json, Router};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use switchyard_runner::Runner;
use switchyard_server::{ServerState, build_switchyard_router};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use tower::ServiceExt;

type TestError = Box<dyn Error + Send + Sync>;

#[derive(Clone)]
struct Hits {
    calls: Arc<Mutex<Vec<Call>>>,
    first_status: StatusCode,
    first_delay: Duration,
}

struct Call {
    model: String,
    authorization: Option<String>,
    extra_header: Option<String>,
}

async fn record(
    State(hits): State<Hits>,
    headers: axum::http::HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let authorization = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    let extra_header = headers
        .get("x-inference-priority")
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    hits.calls.lock().await.push(Call {
        model: model.clone(),
        authorization,
        extra_header,
    });
    if model == "perplexity/pplx-decider" {
        if !hits.first_delay.is_zero() {
            tokio::time::sleep(hits.first_delay).await;
        }
        return (hits.first_status, Json(json!({"error": "refused"})));
    }
    (
        StatusCode::OK,
        Json(json!({
            "model": model,
            "answers": {"billing": {"type": "noul", "noul": 0.9}},
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })),
    )
}

async fn listen(hits: Hits) -> Result<String, TestError> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let app = Router::new()
        .route("/v1/systemone", post(record))
        .with_state(hits);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(format!("http://{address}/v1"))
}

/// Sends `status` and then closes before the promised body arrives.
async fn listen_truncated(status: StatusCode, hits: Hits) -> Result<String, TestError> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let hits = hits.clone();
            tokio::spawn(async move {
                let mut buf = vec![0_u8; 4096];
                let _ = stream.read(&mut buf).await;
                hits.calls.lock().await.push(Call {
                    model: "truncated".to_string(),
                    authorization: None,
                    extra_header: None,
                });
                let reason = status.canonical_reason().unwrap_or("Unknown");
                let response = format!(
                    "HTTP/1.1 {} {reason}\r\nContent-Type: application/json\r\nContent-Length: 64\r\nConnection: close\r\n\r\n{{",
                    status.as_u16()
                );
                let _ = stream.write_all(response.as_bytes()).await;
                let _ = stream.shutdown().await;
            });
        }
    });
    Ok(format!("http://{address}/v1"))
}

/// `PATH` is a non-secret variable that already exists, so these tests do not write the environment.
fn configured_bearer() -> Result<String, TestError> {
    Ok(format!("Bearer {}", std::env::var("PATH")?))
}

fn route_source(first: &str, second: &str, timeout_ms: Option<u64>) -> String {
    let timeout = timeout_ms
        .map(|timeout_ms| format!("timeout_ms = {timeout_ms}\n"))
        .unwrap_or_default();
    format!(
        r#"
schema_version = 1

[llm_clients.first]
format = "openai_chat"
base_url = "{first}"
{timeout}api_key_env = "PATH"
max_retries = 0

[llm_clients.second]
format = "openai_chat"
base_url = "{second}"
{timeout}api_key_env = "PATH"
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
"#
    )
}

fn keyless_route_source(first: &str, second: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.first]
format = "openai_chat"
base_url = "{first}"
timeout_ms = 5000
max_retries = 0

[llm_clients.second]
format = "openai_chat"
base_url = "{second}"
timeout_ms = 5000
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
"#
    )
}

fn forwarding_route_source(first: &str, second: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.first]
format = "openai_chat"
base_url = "{first}"
timeout_ms = 5000
forward_auth = true
max_retries = 0

[llm_clients.second]
format = "openai_chat"
base_url = "{second}"
timeout_ms = 5000
forward_auth = true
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
"#
    )
}

#[tokio::test]
async fn system_one_route_tries_the_next_target_after_429() -> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::TOO_MANY_REQUESTS,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let bearer = configured_bearer()?;
    let source = route_source(&first, &second, Some(5_000));
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "router/deciders",
                        "state": "refund",
                        "questions": {"billing": {"type": "noul", "instructions": "billing?"}}
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await?.to_bytes();
    let payload: Value = serde_json::from_slice(&bytes)?;
    assert_eq!(payload["model"], "typesafe/jev");
    let calls = hits.calls.lock().await;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].model, "perplexity/pplx-decider");
    assert_eq!(calls[1].model, "typesafe/jev");
    assert_eq!(calls[0].authorization.as_deref(), Some(bearer.as_str()));
    assert_eq!(calls[1].authorization.as_deref(), Some(bearer.as_str()));
    Ok(())
}

fn no_rate_limit_fallback_source(first: &str, second: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.first]
format = "openai_chat"
base_url = "{first}"
timeout_ms = 5000
api_key_env = "PATH"
max_retries = 0
fallback_on_rate_limit = false

[llm_clients.second]
format = "openai_chat"
base_url = "{second}"
timeout_ms = 5000
api_key_env = "PATH"
max_retries = 0
fallback_on_rate_limit = false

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
"#
    )
}

#[tokio::test]
async fn system_one_route_returns_429_when_fallback_on_rate_limit_is_false() -> Result<(), TestError>
{
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::TOO_MANY_REQUESTS,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = no_rate_limit_fallback_source(&first, &second);
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let calls = hits.calls.lock().await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].model, "perplexity/pplx-decider");
    Ok(())
}

#[tokio::test]
async fn system_one_route_sends_no_credential_when_the_client_has_no_key() -> Result<(), TestError>
{
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::TOO_MANY_REQUESTS,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = keyless_route_source(&first, &second);
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("authorization", "Bearer caller-secret")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let calls = hits.calls.lock().await;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].authorization, None);
    assert_eq!(calls[1].authorization, None);
    Ok(())
}

#[tokio::test]
async fn system_one_route_forwards_the_caller_header_when_forward_auth_is_set()
-> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::TOO_MANY_REQUESTS,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = forwarding_route_source(&first, &second);
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("authorization", "Bearer caller-secret")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let calls = hits.calls.lock().await;
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[0].authorization.as_deref(),
        Some("Bearer caller-secret")
    );
    assert_eq!(
        calls[1].authorization.as_deref(),
        Some("Bearer caller-secret")
    );
    Ok(())
}

#[tokio::test]
async fn system_one_route_returns_a_client_error_without_the_next_target() -> Result<(), TestError>
{
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::BAD_REQUEST,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = route_source(&first, &second, Some(5_000));
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "router/deciders",
                        "state": "refund",
                        "questions": {"billing": {"type": "noul", "instructions": "billing?"}}
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(hits.calls.lock().await.len(), 1);
    Ok(())
}

#[tokio::test]
async fn system_one_route_keeps_a_terminal_status_when_the_body_read_fails() -> Result<(), TestError>
{
    let first_hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::UNAUTHORIZED,
        first_delay: Duration::ZERO,
    };
    let second_hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::OK,
        first_delay: Duration::ZERO,
    };
    let first = listen_truncated(StatusCode::UNAUTHORIZED, first_hits.clone()).await?;
    let second = listen(second_hits.clone()).await?;
    let source = route_source(&first, &second, Some(5_000));
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(first_hits.calls.lock().await.len(), 1);
    assert_eq!(second_hits.calls.lock().await.len(), 0);
    Ok(())
}

#[tokio::test]
async fn system_one_route_returns_502_when_a_success_body_read_fails() -> Result<(), TestError> {
    let first_hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::OK,
        first_delay: Duration::ZERO,
    };
    let second_hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::OK,
        first_delay: Duration::ZERO,
    };
    let first = listen_truncated(StatusCode::OK, first_hits.clone()).await?;
    let second = listen(second_hits.clone()).await?;
    let source = route_source(&first, &second, Some(5_000));
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(first_hits.calls.lock().await.len(), 1);
    assert_eq!(second_hits.calls.lock().await.len(), 0);
    Ok(())
}

#[test]
fn system_one_route_refuses_a_target_with_no_timeout() {
    let error = match Runner::from_toml(&route_source(
        "http://127.0.0.1:9/v1",
        "http://127.0.0.1:9/v1",
        None,
    )) {
        Err(error) => error,
        Ok(_) => panic!("a passthrough target without timeout_ms must fail at load"),
    };
    assert!(error.to_string().contains("requires timeout_ms"), "{error}");
}

#[tokio::test]
async fn system_one_route_skips_the_next_target_after_the_deadline() -> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::OK,
        first_delay: Duration::from_millis(500),
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = route_source(&first, &second, Some(80));
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "router/deciders",
                        "state": "refund",
                        "questions": {"billing": {"type": "noul", "instructions": "billing?"}}
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(hits.calls.lock().await.len(), 1);
    Ok(())
}

#[tokio::test]
async fn system_one_route_skips_a_cleartext_remote_credential() -> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::OK,
        first_delay: Duration::ZERO,
    };
    let second = listen(hits.clone()).await?;
    let source = route_source("http://example.test/v1", &second, Some(5_000));
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "router/deciders",
                        "state": "refund",
                        "questions": {"billing": {"type": "noul", "instructions": "billing?"}}
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let calls = hits.calls.lock().await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].model, "typesafe/jev");
    Ok(())
}

#[tokio::test]
async fn system_one_route_refuses_explicit_target_requirements() -> Result<(), TestError> {
    let source = format!(
        "{}\n[routes.deciders.eligibility]\nrequire_explicit_requirements = true\n",
        route_source(
            "http://127.0.0.1:9/v1",
            "http://127.0.0.1:9/v1",
            Some(5_000)
        )
    );
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "router/deciders",
                        "state": "refund",
                        "questions": {"billing": {"type": "noul", "instructions": "billing?"}}
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = response.into_body().collect().await?.to_bytes();
    let payload = String::from_utf8(bytes.to_vec())?;
    assert!(
        payload.contains("explicit target requirements"),
        "{payload}"
    );
    Ok(())
}

#[tokio::test]
async fn system_one_route_refuses_task_scoped_eligibility() -> Result<(), TestError> {
    let source = format!(
        "{}\n[routes.deciders.eligibility]\nscope = \"task\"\n",
        route_source(
            "http://127.0.0.1:9/v1",
            "http://127.0.0.1:9/v1",
            Some(5_000)
        )
    );
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "router/deciders",
                        "state": "refund",
                        "questions": {"billing": {"type": "noul", "instructions": "billing?"}}
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = response.into_body().collect().await?.to_bytes();
    let payload = String::from_utf8(bytes.to_vec())?;
    assert!(payload.contains("valid task id"), "{payload}");
    Ok(())
}

fn labeled_source(first: &str, second: &str) -> String {
    format!(
        r#"{base}
[targets.approved_perplexity]
id = "approved/perplexity"
llm_client = "first"
labels = ["private"]

[targets.approved_jev]
id = "approved/jev"
llm_client = "second"
labels = ["private"]

[routes.deciders.eligibility]
require_explicit_requirements = true

[routes.deciders.eligibility.target_alternatives]
perplexity = ["approved_perplexity"]
jev = ["approved_jev"]
"#,
        base = route_source(first, second, Some(5_000))
    )
}

fn system_one_body() -> Vec<u8> {
    serde_json::to_vec(&json!({
        "model": "router/deciders",
        "state": "refund",
        "questions": {"billing": {"type": "noul", "instructions": "billing?"}}
    }))
    .unwrap()
}

#[tokio::test]
async fn system_one_route_ignores_required_labels_on_the_public_request() -> Result<(), TestError> {
    let source = labeled_source("http://127.0.0.1:9/v1", "http://127.0.0.1:9/v1");
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("x-switchyard-required-labels", "private")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = response.into_body().collect().await?.to_bytes();
    let payload = String::from_utf8(bytes.to_vec())?;
    assert!(
        payload.contains("explicit target requirements"),
        "{payload}"
    );
    Ok(())
}

#[tokio::test]
async fn system_one_route_ignores_labels_carried_in_the_body() -> Result<(), TestError> {
    let source = labeled_source("http://127.0.0.1:9/v1", "http://127.0.0.1:9/v1");
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model": "router/deciders",
                        "state": "refund",
                        "questions": {"billing": {"type": "noul", "instructions": "billing?"}},
                        "metadata": {"switchyard.internal.required_target_labels": "[\"private\"]"}
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = response.into_body().collect().await?.to_bytes();
    let payload = String::from_utf8(bytes.to_vec())?;
    assert!(
        payload.contains("explicit target requirements"),
        "{payload}"
    );
    Ok(())
}

#[tokio::test]
async fn system_one_route_accepts_a_task_id_header() -> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::OK,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = format!(
        "{}\n[routes.deciders.eligibility]\nscope = \"task\"\n",
        route_source(&first, &second, Some(5_000))
    );
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("x-switchyard-task-id", "task-1")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let calls = hits.calls.lock().await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].model, "perplexity/pplx-decider");
    Ok(())
}

fn extra_header_route_source(first: &str, second: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.first]
format = "openai_chat"
base_url = "{first}"
timeout_ms = 5000
max_retries = 0
api_key_env = "PATH"
extra_headers = {{ X-Inference-Priority = "batch" }}

[llm_clients.second]
format = "openai_chat"
base_url = "{second}"
timeout_ms = 5000
max_retries = 0
api_key_env = "PATH"
extra_headers = {{ X-Inference-Priority = "batch" }}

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
"#
    )
}

fn retry_route_source(first: &str, second: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.first]
format = "openai_chat"
base_url = "{first}"
timeout_ms = 5000
max_retries = 1
api_key_env = "PATH"

[llm_clients.second]
format = "openai_chat"
base_url = "{second}"
timeout_ms = 5000
max_retries = 0
api_key_env = "PATH"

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
"#
    )
}

async fn echo_secret(
    State(hits): State<Hits>,
    headers: axum::http::HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, String) {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let authorization = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    hits.calls.lock().await.push(Call {
        model,
        authorization: authorization.clone(),
        extra_header: None,
    });
    (
        StatusCode::BAD_REQUEST,
        format!("upstream saw {}", authorization.unwrap_or_default()),
    )
}

async fn listen_echo(hits: Hits) -> Result<String, TestError> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let app = Router::new()
        .route("/v1/systemone", post(echo_secret))
        .with_state(hits);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(format!("http://{address}/v1"))
}

#[tokio::test]
async fn system_one_route_sends_the_client_extra_headers() -> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::OK,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = extra_header_route_source(&first, &second);
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let calls = hits.calls.lock().await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].extra_header.as_deref(), Some("batch"));
    Ok(())
}

#[tokio::test]
async fn system_one_route_retries_the_same_target_before_failover() -> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::TOO_MANY_REQUESTS,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = retry_route_source(&first, &second);
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let calls = hits.calls.lock().await;
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0].model, "perplexity/pplx-decider");
    assert_eq!(calls[1].model, "perplexity/pplx-decider");
    assert_eq!(calls[2].model, "typesafe/jev");
    Ok(())
}

#[tokio::test]
async fn system_one_route_redacts_the_credential_the_hop_sent() -> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::BAD_REQUEST,
        first_delay: Duration::ZERO,
    };
    let first = listen_echo(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = route_source(&first, &second, Some(5_000));
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = response.into_body().collect().await?.to_bytes();
    let payload = String::from_utf8(bytes.to_vec())?;
    let secret = std::env::var("PATH")?;
    assert!(!payload.contains(&secret), "{payload}");
    assert!(payload.contains("[REDACTED]"), "{payload}");
    Ok(())
}

#[tokio::test]
async fn system_one_route_records_an_upstream_attempt_per_hop() -> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::TOO_MANY_REQUESTS,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = route_source(&first, &second, Some(5_000));
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let metrics = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await?;
    let bytes = metrics.into_body().collect().await?.to_bytes();
    let payload = String::from_utf8(bytes.to_vec())?;
    assert!(
        payload.contains("switchyard_upstream_attempts_total{code=\"429\""),
        "{payload}"
    );
    assert!(
        payload.contains("switchyard_upstream_attempts_total{code=\"200\""),
        "{payload}"
    );
    Ok(())
}

fn extra_api_key_route_source(first: &str, second: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.first]
format = "openai_chat"
base_url = "{first}"
timeout_ms = 5000
max_retries = 0
extra_headers = {{ X-Api-Key = "extra-secret-key" }}

[llm_clients.second]
format = "openai_chat"
base_url = "{second}"
timeout_ms = 5000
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
"#
    )
}

async fn echo_extra_api_key(
    State(hits): State<Hits>,
    headers: axum::http::HeaderMap,
    Json(body): Json<Value>,
) -> (StatusCode, String) {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let api_key = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
        .map(str::to_string);
    hits.calls.lock().await.push(Call {
        model,
        authorization: None,
        extra_header: api_key.clone(),
    });
    (
        StatusCode::BAD_REQUEST,
        format!("upstream saw {}", api_key.unwrap_or_default()),
    )
}

async fn listen_echo_extra_api_key(hits: Hits) -> Result<String, TestError> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let app = Router::new()
        .route("/v1/systemone", post(echo_extra_api_key))
        .with_state(hits);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(format!("http://{address}/v1"))
}

#[tokio::test]
async fn system_one_route_redacts_a_credential_from_extra_headers() -> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::BAD_REQUEST,
        first_delay: Duration::ZERO,
    };
    let first = listen_echo_extra_api_key(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = extra_api_key_route_source(&first, &second);
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = response.into_body().collect().await?.to_bytes();
    let payload = String::from_utf8(bytes.to_vec())?;
    assert!(!payload.contains("extra-secret-key"), "{payload}");
    assert!(payload.contains("[REDACTED]"), "{payload}");
    let calls = hits.calls.lock().await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].extra_header.as_deref(), Some("extra-secret-key"));
    Ok(())
}

fn extra_authorization_cleartext_source(second: &str) -> String {
    format!(
        r#"
schema_version = 1

[llm_clients.first]
format = "anthropic_messages"
base_url = "http://example.test"
timeout_ms = 5000
max_retries = 0
extra_headers = {{ Authorization = "Bearer extra-secret-key" }}

[llm_clients.second]
format = "openai_chat"
base_url = "{second}"
timeout_ms = 5000
max_retries = 0
api_key_env = "PATH"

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
"#
    )
}

#[tokio::test]
async fn system_one_route_skips_a_cleartext_remote_extra_header_credential() -> Result<(), TestError>
{
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::OK,
        first_delay: Duration::ZERO,
    };
    let second = listen(hits.clone()).await?;
    let source = extra_authorization_cleartext_source(&second);
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    let calls = hits.calls.lock().await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].model, "typesafe/jev");
    Ok(())
}

#[tokio::test]
async fn system_one_route_returns_uncompressed_json() -> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::TOO_MANY_REQUESTS,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = extra_header_route_source(&first, &second);
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner).map_err(|error| error.to_string())?,
    );
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response
            .headers()
            .get(axum::http::header::CONTENT_ENCODING)
            .is_none()
    );
    let bytes = response.into_body().collect().await?.to_bytes();
    let payload: Value = serde_json::from_slice(&bytes)?;
    assert_eq!(payload["model"], "typesafe/jev");
    Ok(())
}

#[tokio::test]
async fn system_one_route_requires_switchyard_api_key_when_the_server_key_is_set()
-> Result<(), TestError> {
    let hits = Hits {
        calls: Arc::default(),
        first_status: StatusCode::OK,
        first_delay: Duration::ZERO,
    };
    let first = listen(hits.clone()).await?;
    let second = listen(hits.clone()).await?;
    let source = keyless_route_source(&first, &second);
    let runner = Runner::from_toml(&source).map_err(|error| error.to_string())?;
    let app = build_switchyard_router(
        ServerState::from_runner(runner)
            .map_err(|error| error.to_string())?
            .with_server_api_key("server-secret")
            .map_err(|error| error.to_string())?,
    );
    let unauthorized = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);
    let authorization_is_not_the_server_key = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("authorization", "Bearer server-secret")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(
        authorization_is_not_the_server_key.status(),
        StatusCode::UNAUTHORIZED
    );
    let x_api_key_is_not_the_server_key = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("x-api-key", "server-secret")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(
        x_api_key_is_not_the_server_key.status(),
        StatusCode::UNAUTHORIZED
    );
    let health = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await?;
    assert_eq!(health.status(), StatusCode::OK);
    let authorized = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/systemone")
                .header("content-type", "application/json")
                .header("x-switchyard-api-key", "server-secret")
                .body(Body::from(system_one_body()))
                .unwrap(),
        )
        .await?;
    assert_eq!(authorized.status(), StatusCode::OK);
    Ok(())
}
