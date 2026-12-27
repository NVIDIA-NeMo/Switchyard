// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures_util::StreamExt;
use switchyard_llm_client::{ClientRouter, RunObservation};
use switchyard_protocol::{
    LlmClientError, LlmResponse, ModelId, Request, Response, RoutedLlmClient, text_request,
    text_response,
};
use switchyard_runner::{AlgorithmSpec, ModelCapabilities, Route};

struct StubClient(Option<Arc<AtomicUsize>>);

#[async_trait]
impl RoutedLlmClient for StubClient {
    async fn call(&self, request: Request) -> Result<Response, LlmClientError> {
        let llm_response = match &self.0 {
            Some(polls) => {
                let polls = Arc::clone(polls);
                LlmResponse::Stream(
                    futures_util::stream::poll_fn(move |_| {
                        polls.fetch_add(1, Ordering::SeqCst);
                        std::task::Poll::Ready(None)
                    })
                    .boxed(),
                )
            }
            None => LlmResponse::Agg(text_response(request.llm_request.model, "ok")),
        };
        Ok(Response {
            llm_response,
            metadata: None,
            upstream_headers: Default::default(),
        })
    }
}

fn plugin_route(client: StubClient) -> Route {
    let spec = AlgorithmSpec::Passthrough {
        target: "semantic-target".into(),
        subagents: None,
    };
    let targets = BTreeMap::from([("semantic-target".into(), ModelId::from("semantic-target"))]);
    let (algorithm, models) = spec
        .build_with_runtime_models("switchyard", &targets)
        .unwrap();
    Route::new(
        algorithm,
        ClientRouter::single(Arc::new(client)),
        None,
        ModelCapabilities::default(),
        None,
        None,
        Vec::new(),
        models,
    )
}

#[test]
fn runtime_model_builder_rejects_unknown_target() {
    let spec = AlgorithmSpec::Passthrough {
        target: "missing".into(),
        subagents: None,
    };
    let err = spec
        .build_with_runtime_models("embedded", &BTreeMap::new())
        .err()
        .unwrap();
    assert_eq!(
        err.to_string(),
        "route embedded references unknown target missing"
    );
}

#[tokio::test]
async fn route_executes_and_returns_unpolled_stream() {
    let obs = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&obs);
    let observer: switchyard_llm_client::RunObserver =
        Arc::new(move |o| sink.lock().unwrap().push(o));
    let out = plugin_route(StubClient(None))
        .execute(
            Request {
                llm_request: text_request(Some("upstream".into()), "hello"),
                ..Request::default()
            },
            Some(observer),
        )
        .await
        .unwrap();
    assert_eq!(out.selected_model, "semantic-target");
    assert_eq!(
        out.response.llm_response.as_agg().unwrap().model.as_deref(),
        Some("semantic-target")
    );
    {
        let obs = obs.lock().unwrap();
        assert!(
            obs.iter()
                .any(|o| matches!(o, RunObservation::AnswerCall(_)))
        );
        assert!(
            obs.iter()
                .any(|o| matches!(o, RunObservation::RoutingOverhead(_)))
        );
    }

    let polls = Arc::new(AtomicUsize::new(0));
    let stream_out = plugin_route(StubClient(Some(Arc::clone(&polls))))
        .execute(
            Request {
                llm_request: text_request(None, "hello"),
                ..Request::default()
            },
            None,
        )
        .await
        .unwrap();
    assert!(matches!(
        stream_out.response.llm_response,
        LlmResponse::Stream(_)
    ));
    assert_eq!(polls.load(Ordering::SeqCst), 0);
}

#[test]
fn prefill_router_config_preserves_target_order_and_overrides() {
    let AlgorithmSpec::PrefillRouter {
        targets,
        checkpoint,
        device,
        cache_dir,
        max_length,
        batch_size,
    } = toml::from_str(
        "type = 'prefill_router'\ntargets = ['fast', 'strong']\ncheckpoint = '/models/router.pt'\n\
         device = 'cuda:1'\nmax_length = 4096\nbatch_size = 8\n",
    )
    .unwrap()
    else {
        panic!("expected prefill router config");
    };
    assert_eq!(targets, ["fast", "strong"]);
    assert_eq!(checkpoint.to_string_lossy(), "/models/router.pt");
    assert_eq!(
        (device.as_deref(), cache_dir, max_length, batch_size),
        (Some("cuda:1"), None, Some(4096), Some(8))
    );
}
