// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures_util::StreamExt;
use switchyard_llm_client::{ClientRouter, RunObservation};
use switchyard_protocol::{
    AggLlmResponse, ContentBlock, DecisionAnswer, DecisionRequest, DecisionResponse, DecisionValue,
    LlmClientError, LlmResponse, ModelId, Probability, Request, Response, ResponseOutput, Role,
    RoutedDecisionClient, RoutedLlmClient, StopReason, Tool, ToolCall, ToolDefinition,
    text_request, text_response,
};
use switchyard_runner::{AlgorithmSpec, ModelCapabilities, Route};

struct StubClient;

#[async_trait]
impl RoutedLlmClient for StubClient {
    async fn call(&self, request: Request) -> Result<Response, LlmClientError> {
        Ok(Response {
            llm_response: LlmResponse::Agg(text_response(
                request.llm_request.model.clone(),
                "plugin response",
            )),
            metadata: None,
            upstream_headers: Default::default(),
        })
    }
}

fn plugin_route(client: Arc<dyn RoutedLlmClient>) -> Route {
    let spec = AlgorithmSpec::Passthrough {
        target: "semantic-target".to_string(),
        subagents: None,
    };
    let targets = BTreeMap::from([(
        "semantic-target".to_string(),
        ModelId::from("semantic-target"),
    )]);
    let (algorithm, models) = spec
        .build_with_runtime_models("switchyard", &targets)
        .expect("identity target map should build");
    let clients = ClientRouter::new(
        BTreeMap::from([(ModelId::from("semantic-target"), client)])
            .into_iter()
            .collect(),
    );
    Route::new(
        algorithm,
        clients,
        None,
        ModelCapabilities::default(),
        None,
        None,
        Vec::new(),
        models,
    )
}

#[test]
fn runtime_model_builder_rejects_an_unknown_target() {
    // Embedding hosts do not get DeploymentConfig's target prevalidation.
    let spec = AlgorithmSpec::Passthrough {
        target: "missing".to_string(),
        subagents: None,
    };
    let error = match spec.build_with_runtime_models("embedded", &BTreeMap::new()) {
        Ok(_) => panic!("unknown target should fail"),
        Err(error) => error,
    };

    assert_eq!(
        error.to_string(),
        "route embedded references unknown target missing"
    );
}

#[tokio::test]
async fn plugin_shaped_route_executes_without_runner_model_or_toml() {
    let route = plugin_route(Arc::new(StubClient));
    let observations = Arc::new(Mutex::new(Vec::new()));
    let observer = {
        let observations = Arc::clone(&observations);
        Arc::new(move |observation| observations.lock().unwrap().push(observation))
    };
    let request = Request {
        llm_request: text_request(Some("arbitrary-upstream-model".to_string()), "hello"),
        ..Request::default()
    };
    let output = route
        .execute(request, Some(observer))
        .await
        .expect("route should execute");

    assert_eq!(output.selected_model, "semantic-target");
    assert_eq!(
        output
            .response
            .llm_response
            .as_agg()
            .unwrap()
            .model
            .as_deref(),
        Some("semantic-target")
    );
    assert!(
        observations
            .lock()
            .unwrap()
            .iter()
            .any(|observation| { matches!(observation, RunObservation::AnswerCall(_)) })
    );
    assert!(
        observations
            .lock()
            .unwrap()
            .iter()
            .any(|observation| { matches!(observation, RunObservation::RoutingOverhead(_)) })
    );
}

struct LazyStreamClient {
    polls: Arc<AtomicUsize>,
}

#[async_trait]
impl RoutedLlmClient for LazyStreamClient {
    async fn call(&self, _request: Request) -> Result<Response, LlmClientError> {
        let polls = Arc::clone(&self.polls);
        let stream = futures_util::stream::poll_fn(move |_| {
            polls.fetch_add(1, Ordering::SeqCst);
            std::task::Poll::Ready(None)
        })
        .boxed();
        Ok(Response {
            llm_response: LlmResponse::Stream(stream),
            metadata: None,
            upstream_headers: Default::default(),
        })
    }
}

#[tokio::test]
async fn route_returns_stream_without_polling_it() {
    let polls = Arc::new(AtomicUsize::new(0));
    let route = plugin_route(Arc::new(LazyStreamClient {
        polls: Arc::clone(&polls),
    }));
    let request = Request {
        llm_request: text_request(None, "hello"),
        ..Request::default()
    };

    let output = route
        .execute(request, None)
        .await
        .expect("stream handle should be returned");

    assert!(matches!(
        output.response.llm_response,
        LlmResponse::Stream(_)
    ));
    assert_eq!(polls.load(Ordering::SeqCst), 0);
}

// Preserve checkpoint target order and explicit TOML overrides.
#[test]
fn prefill_router_config_preserves_target_order_and_overrides() {
    let spec: AlgorithmSpec = toml::from_str(
        r#"
type = "prefill_router"
targets = ["fast", "strong"]
checkpoint = "/models/router.pt"
device = "cuda:1"
max_length = 4096
batch_size = 8
"#,
    )
    .expect("prefill router config should parse");

    let AlgorithmSpec::PrefillRouter {
        targets,
        checkpoint,
        device,
        cache_dir,
        max_length,
        batch_size,
    } = spec
    else {
        panic!("expected prefill router config");
    };
    assert_eq!(targets, ["fast", "strong"]);
    assert_eq!(checkpoint.to_string_lossy(), "/models/router.pt");
    assert_eq!(device.as_deref(), Some("cuda:1"));
    assert_eq!(cache_dir, None);
    assert_eq!(max_length, Some(4096));
    assert_eq!(batch_size, Some(8));
}

/// The `bash` commands shown as candidates A and B in a verifier comparison.
fn compared_commands(comparison: &str) -> (String, String) {
    let command = |label: &str| {
        let heading = format!("## CANDIDATE {label}\ntool: bash\ncommand: ");
        let (_, rest) = comparison.split_once(&heading).expect("candidate heading");
        rest.lines().next().unwrap().to_string()
    };
    (command("A"), command("B"))
}

/// Answers generator calls with one `bash` command per sample, and verifier calls with
/// a verdict that prefers `pytest -q`.
struct SampledActionsClient {
    samples: AtomicUsize,
}

#[async_trait]
impl RoutedLlmClient for SampledActionsClient {
    async fn call(&self, request: Request) -> Result<Response, LlmClientError> {
        let request = request.llm_request;
        let agg = if request.model.as_deref() == Some("verifier") {
            assert!(request.tools.is_empty());
            let (a, b) = compared_commands(&request.messages[0].text_content("").unwrap());
            let (score_a, score_b, winner) = match (a.as_str(), b.as_str()) {
                ("pytest -q", _) => (9, 2, "A"),
                (_, "pytest -q") => (2, 9, "B"),
                _ => (4, 4, "TIE"),
            };
            text_response(
                request.model,
                format!(
                    r#"{{"reasoning":"The test run checks the fix.","scores":{{"A":{score_a},"B":{score_b}}},"winner":"{winner}"}}"#
                ),
            )
        } else {
            let commands = ["ls", "pytest -q", "pwd"];
            let command = commands[self.samples.fetch_add(1, Ordering::SeqCst)];
            AggLlmResponse {
                model: request.model,
                outputs: vec![ResponseOutput {
                    role: Role::Assistant,
                    content: vec![ContentBlock::ToolCall(ToolCall {
                        id: format!("call-{command}"),
                        name: "bash".into(),
                        arguments: serde_json::json!({"command": command}),
                    })],
                    url_citations: Vec::new(),
                    stop_reason: Some(StopReason::ToolUse),
                }],
                ..AggLlmResponse::default()
            }
        };
        Ok(Response {
            llm_response: LlmResponse::Agg(agg),
            metadata: None,
            upstream_headers: Default::default(),
        })
    }
}

struct PreferTestRunDecision;

#[async_trait]
impl RoutedDecisionClient for PreferTestRunDecision {
    async fn call(&self, request: DecisionRequest) -> Result<DecisionResponse, LlmClientError> {
        assert_eq!(
            request.model.as_ref().map(ModelId::as_str),
            Some("verifier")
        );
        let (a, b) = compared_commands(request.input["comparison"].as_str().unwrap());
        let p_a = match (a.as_str(), b.as_str()) {
            ("pytest -q", _) => 0.9,
            (_, "pytest -q") => 0.1,
            _ => 0.5,
        };
        Ok(DecisionResponse {
            id: None,
            model: request.model,
            answers: BTreeMap::from([(
                "decision".to_string(),
                DecisionAnswer {
                    value: DecisionValue::Choice {
                        selected: if p_a >= 0.5 { "A" } else { "B" }.to_string(),
                        probabilities: Some(BTreeMap::from([
                            ("A".to_string(), Probability(p_a)),
                            ("B".to_string(), Probability(1.0 - p_a)),
                        ])),
                    },
                    provider_confidence: None,
                },
            )]),
            usage: Default::default(),
        })
    }
}

// The verifier kind is a configuration choice: an LLM target or a decision target.
#[tokio::test]
async fn best_of_n_actions_returns_the_action_either_verifier_kind_prefers() {
    for verifier_mode in ["score", "decision"] {
        let spec: AlgorithmSpec = toml::from_str(&format!(
            r#"
type = "best_of_n_actions"
generator_target = "executor"
verifier_target = "judge"
verifier_mode = "{verifier_mode}"
num_candidates = 3
"#
        ))
        .expect("best_of_n_actions config should parse");
        let targets = BTreeMap::from([
            ("executor".to_string(), ModelId::from("generator")),
            ("judge".to_string(), ModelId::from("verifier")),
        ]);
        let (algorithm, models) = spec
            .build_with_runtime_models("sampled", &targets)
            .expect("route should build");
        let llm_client: Arc<dyn RoutedLlmClient> = Arc::new(SampledActionsClient {
            samples: AtomicUsize::new(0),
        });
        let mut llm_clients = HashMap::from([(ModelId::from("generator"), llm_client.clone())]);
        let mut decision_clients: HashMap<ModelId, Arc<dyn RoutedDecisionClient>> = HashMap::new();
        if verifier_mode == "decision" {
            decision_clients.insert(ModelId::from("verifier"), Arc::new(PreferTestRunDecision));
        } else {
            llm_clients.insert(ModelId::from("verifier"), llm_client);
        }
        let clients = ClientRouter::new_with_decision_clients(
            llm_clients,
            decision_clients,
            HashMap::new(),
            None,
            &[ModelId::from("generator")],
        );
        let route = Route::new(
            algorithm,
            clients,
            None,
            ModelCapabilities::default(),
            None,
            None,
            Vec::new(),
            models,
        );
        let mut request = Request {
            llm_request: text_request(Some("switchyard/sampled".to_string()), "fix the tests"),
            ..Request::default()
        };
        request
            .llm_request
            .tools
            .push(Tool::Function(ToolDefinition {
                name: "bash".into(),
                description: None,
                parameters: serde_json::json!({"type": "object"}),
                strict: None,
            }));

        let output = route
            .execute(request, None)
            .await
            .expect("route should execute");

        assert_eq!(output.selected_model, "generator");
        let agg = output.response.llm_response.as_agg().unwrap();
        let ContentBlock::ToolCall(call) = &agg.outputs[0].content[0] else {
            panic!("selected response has no tool call");
        };
        assert_eq!(call.arguments["command"], "pytest -q", "{verifier_mode}");
    }
}
