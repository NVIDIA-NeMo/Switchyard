// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native decision adapters report billing independently of response validation.

use std::sync::Arc;

use parking_lot::Mutex;
use std::time::Duration;

use serde_json::{Value, json};
use switchyard_llm_client::{LlmClientError, OpenAiDecisionClient, SystemOneClient};
use switchyard_protocol::{
    AttemptOutcome, AttemptUsage, CallPurpose, CallUsageContext, DecisionRequest,
    RequestUsageContext, RoutedDecisionClient,
};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug)]
enum Adapter {
    SystemOne,
    OpenAi,
}

impl Adapter {
    fn client(
        self,
        url: &str,
    ) -> Result<Box<dyn RoutedDecisionClient>, Box<dyn std::error::Error>> {
        Ok(match self {
            Self::SystemOne => Box::new(SystemOneClient::new(
                url.parse()?,
                "test-key".into(),
                Duration::from_secs(2),
            )?),
            Self::OpenAi => Box::new(OpenAiDecisionClient::new(
                url.parse()?,
                "test-key".into(),
                Duration::from_secs(2),
            )?),
        })
    }

    fn body(self, cost: Option<f64>) -> Value {
        let mut body = match self {
            Self::SystemOne => json!({
                "model": "provider-judge", "answers": {"q": {"type": "noul", "noul": 0.7}},
                "usage": {"input_tokens": 30, "cached_input_tokens": 10,
                    "cache_creation_input_tokens": 2, "output_tokens": 3, "total_tokens": 45}
            }),
            Self::OpenAi => json!({
                "model": "provider-judge", "answers": [
                    {"name": "q", "type": "predicate", "probability": 0.7}
                ],
                "usage": {"input_tokens": 42, "output_tokens": 3, "total_tokens": 45,
                    "input_tokens_details": {"cached_tokens": 10, "cache_write_tokens": 2},
                    "output_tokens_details": {"reasoning_tokens": 1}}
            }),
        };
        if let Some(cost) = cost {
            let field = match self {
                Self::SystemOne => "provider_cost",
                Self::OpenAi => "cost",
            };
            body["usage"][field] = json!(cost);
        }
        body
    }
}

fn request() -> DecisionRequest {
    serde_json::from_value(json!({
        "model": "provider-judge", "input": "evaluate",
        "questions": {"q": {"instructions": "Is it safe?", "kind": {"type": "boolean", "data": {}}}}
    }))
    .expect("valid decision request")
}

fn observer() -> (CallUsageContext, Arc<Mutex<Vec<AttemptUsage>>>) {
    let records = Arc::new(Mutex::new(Vec::new()));
    let output = Arc::clone(&records);
    let context = RequestUsageContext::new(Arc::new(move |record| {
        output.lock().push(record);
    }))
    .call(
        "configured-target".into(),
        "provider-judge".into(),
        CallPurpose::Decision,
    );
    (context, records)
}

// Body charges, including zero, take precedence over the gateway's fallback charge.
#[tokio::test]
async fn both_adapters_report_success_and_charged_failures_once() -> TestResult {
    let server = MockServer::start().await;
    for adapter in [Adapter::SystemOne, Adapter::OpenAi] {
        for (status, body_cost, invalid_answer, invalid_primary_cost) in [
            (200, Some(0.0), false, false),
            (200, Some(0.0), false, true),
            (200, None, false, false),
            (503, Some(0.023), false, false),
            (200, Some(0.023), true, false),
        ] {
            server.reset().await;
            let mut body = adapter.body(body_cost);
            if invalid_answer {
                body["answers"] = json!(null);
            }
            if invalid_primary_cost {
                body["usage"]["provider_cost"] = json!(-1.0);
                body["usage"]["cost"] = json!(0.0);
            }
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(status)
                        .insert_header("x-litellm-response-cost", "0.09")
                        .set_body_json(body),
                )
                .expect(1)
                .mount(&server)
                .await;
            let client = adapter.client(&server.uri())?;
            let (context, records) = observer();
            let result = client
                .call_with_usage_observer(request(), Some(context.clone()))
                .await;
            server.verify().await;
            let expected = if status == 200 && !invalid_answer {
                assert!(result.is_ok(), "{adapter:?}: {result:?}");
                AttemptOutcome::Success
            } else {
                assert!(result.is_err());
                AttemptOutcome::Error
            };
            let records = records.lock();
            assert_eq!(records.len(), 1, "{adapter:?}");
            let record = &records[0];
            assert_eq!(record.request_id, context.request_id);
            assert_eq!(record.logical_call_id, context.logical_call_id);
            assert!(!record.attempt_id.is_empty());
            assert_eq!(
                record.target.as_ref().map(|target| target.as_str()),
                Some("configured-target")
            );
            assert_eq!(record.provider_model.as_str(), "provider-judge");
            assert_eq!(record.purpose, CallPurpose::Decision);
            assert_eq!(record.outcome, expected);
            assert_eq!(record.status_code, Some(status));
            assert!(record.usage_final);
            let usage = record.usage.as_ref().expect("reported billing evidence");
            assert_eq!(usage.provider_cost, Some(body_cost.unwrap_or(0.09)));
            assert_eq!(usage.input_tokens, Some(30));
            assert_eq!(usage.cached_input_tokens(), Some(10));
            assert_eq!(usage.cache_creation_input_tokens(), Some(2));
            assert_eq!(usage.output_tokens, Some(3));
        }
    }
    Ok(())
}

// Encoding failures do not dispatch and therefore do not produce attempt reports.
#[tokio::test]
async fn both_adapters_skip_reports_for_local_request_errors() -> TestResult {
    let server = MockServer::start().await;
    for adapter in [Adapter::SystemOne, Adapter::OpenAi] {
        let client = adapter.client(&server.uri())?;
        let (context, records) = observer();
        let mut request = request();
        request.model = None;
        assert!(matches!(
            client
                .call_with_usage_observer(request, Some(context))
                .await,
            Err(LlmClientError::InvalidRequest { .. })
        ));
        assert!(records.lock().is_empty());
    }
    assert!(server.received_requests().await.unwrap().is_empty());
    Ok(())
}

// A failed provider attempt without billing evidence remains unknown rather than free.
#[tokio::test]
async fn both_adapters_preserve_unknown_usage_on_http_errors() -> TestResult {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(503).set_body_json(json!({"error": "unavailable"})))
        .expect(2)
        .mount(&server)
        .await;
    for adapter in [Adapter::SystemOne, Adapter::OpenAi] {
        let client = adapter.client(&server.uri())?;
        let (context, records) = observer();
        assert!(matches!(
            client
                .call_with_usage_observer(request(), Some(context))
                .await,
            Err(LlmClientError::UpstreamHttp { .. })
        ));
        let records = records.lock();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].outcome, AttemptOutcome::Error);
        assert_eq!(records[0].status_code, Some(503));
        assert_eq!(records[0].usage, None);
        assert!(!records[0].usage_final);
    }
    server.verify().await;
    Ok(())
}

// Dropping a dispatched future reports cancellation once even before response headers arrive.
#[tokio::test]
async fn both_adapters_report_cancelled_calls_once() -> TestResult {
    let server = MockServer::start().await;
    for adapter in [Adapter::SystemOne, Adapter::OpenAi] {
        server.reset().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(1))
                    .set_body_json(adapter.body(Some(0.023))),
            )
            .expect(1)
            .mount(&server)
            .await;
        let client = adapter.client(&server.uri())?;
        let (context, records) = observer();
        assert!(
            tokio::time::timeout(
                Duration::from_millis(100),
                client.call_with_usage_observer(request(), Some(context)),
            )
            .await
            .is_err()
        );
        server.verify().await;
        let records = records.lock();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].outcome, AttemptOutcome::Cancelled);
        assert_eq!(records[0].status_code, None);
        assert_eq!(records[0].usage, None);
        assert!(!records[0].usage_final);
    }
    Ok(())
}

// A complete JSON prefix can contain charges even when the HTTP body is truncated afterward.
#[tokio::test]
async fn both_adapters_retain_usage_and_headers_on_body_read_errors() -> TestResult {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    for adapter in [Adapter::SystemOne, Adapter::OpenAi] {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}", listener.local_addr()?);
        let body = adapter.body(Some(0.0)).to_string();
        let server = std::thread::spawn(move || -> std::io::Result<()> {
            let (mut socket, _) = listener.accept()?;
            {
                let mut reader = BufReader::new(&mut socket);
                let mut content_length = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line)?;
                    if line == "\r\n" {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("content-length")
                    {
                        content_length = value.trim().parse().expect("valid request length");
                    }
                }
                reader.read_exact(&mut vec![0_u8; content_length])?;
            }
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nx-litellm-response-cost: 0.4\r\n\r\n{}",
                body.len() + 100,
                body
            )?;
            socket.flush()
        });
        let client = adapter.client(&url)?;
        let (context, records) = observer();
        assert!(
            client
                .call_with_usage_observer(request(), Some(context))
                .await
                .is_err()
        );
        server.join().expect("response server completed")?;
        let records = records.lock();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].outcome, AttemptOutcome::Error);
        assert_eq!(records[0].status_code, Some(200));
        assert!(!records[0].usage_final);
        let usage = records[0].usage.as_ref().expect("partial billing evidence");
        assert_eq!(usage.provider_cost, Some(0.0));
        assert_eq!(usage.input_tokens, Some(30));
    }
    Ok(())
}
