// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicUsize, Ordering};

use futures::{StreamExt, TryStreamExt, stream};
use parking_lot::Mutex;
use switchyard_protocol::{
    AggLlmResponse, DecisionAnswer, DecisionResponse, DecisionValue, LlmResponse, LlmResponseChunk,
    LlmResponseStreamEvent, Metadata, Probability, Response, ResponseOutput, StopReason, ToolCall,
    ToolDefinition, completion_text, text_request,
};
use tokio::sync::{Barrier, Notify};

use super::*;
use crate::core::testing::reply;
use crate::{Call, RoutingOutcome, RuntimeModels, drive};

fn algorithm(num_candidates: usize) -> Arc<BestOfNActions> {
    Arc::new(
        BestOfNActions::new(BestOfNActionsConfig {
            num_candidates,
            ..BestOfNActionsConfig::default()
        })
        .unwrap(),
    )
}

fn models() -> Arc<RuntimeModels> {
    Arc::new(RuntimeModels::new(
        [(Category::Any, vec!["generator".into()])].into(),
    ))
}

fn request() -> Request {
    let mut request = Request {
        llm_request: text_request(Some("route".into()), "fix the tests"),
        ..Request::default()
    };
    request.llm_request.sampling.temperature = Some(0.0);
    request.llm_request.output.max_output_tokens = Some(128);
    request
        .llm_request
        .tools
        .push(Tool::Function(ToolDefinition {
            name: "bash".into(),
            description: None,
            parameters: json!({"type": "object"}),
            strict: None,
        }));
    request
        .llm_request
        .extensions
        .fields
        .insert("seed".into(), json!(42));
    request
        .llm_request
        .preservation
        .requests
        .insert("openai_chat".into(), json!({"temperature": 0.0}));
    request.raw_request = Some(json!({"temperature": 0.0}));
    request
}

#[test]
fn invalid_limits_and_temperatures_are_rejected() {
    for config in [
        BestOfNActionsConfig {
            num_candidates: 0,
            ..Default::default()
        },
        BestOfNActionsConfig {
            candidate_timeout_ms: 0,
            ..Default::default()
        },
        BestOfNActionsConfig {
            temperature: -0.1,
            ..Default::default()
        },
        BestOfNActionsConfig {
            temperature: 2.1,
            ..Default::default()
        },
        BestOfNActionsConfig {
            temperature: f64::NAN,
            ..Default::default()
        },
        BestOfNActionsConfig {
            temperature: f64::INFINITY,
            ..Default::default()
        },
    ] {
        assert!(BestOfNActions::new(config).is_err());
    }
}

#[tokio::test]
async fn single_sample_keeps_the_completion_path_and_applies_temperature() -> Result<()> {
    let outcome = drive(algorithm(1), request(), models(), |_| async {
        panic!("single-sample routing should not make an intermediate call")
    })
    .await?;
    assert!(outcome.response.is_none());
    assert_eq!(outcome.selected_model_id()?, "generator");
    assert_eq!(outcome.request.llm_request.sampling.temperature, Some(0.8));
    assert!(outcome.request.llm_request.preservation.requests.is_empty());
    assert!(outcome.request.raw_request.is_none());
    Ok(())
}

#[tokio::test]
async fn concurrent_samples_replay_sample_zero_even_when_it_finishes_last() -> Result<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(3));
    let extras = Arc::new(AtomicUsize::new(0));
    let extras_done = Arc::new(Notify::new());
    let finished = Arc::new(Mutex::new(Vec::new()));
    let usage = Usage {
        output_tokens: Some(9),
        ..Default::default()
    };
    let events = vec![
        LlmResponseStreamEvent::preserved(
            "anthropic_messages",
            json!({"type": "content_block_delta", "delta": {"type": "signature_delta", "signature": "signed"}}),
            vec![],
        ),
        LlmResponseChunk::ToolCallDelta {
            index: 0,
            id: Some("call-zero".into()),
            name: Some("bash".into()),
            arguments_delta: Some(r#"{"command":"pytest"}"#.into()),
        }
        .into(),
        LlmResponseChunk::Usage(usage.clone()).into(),
        LlmResponseChunk::MessageStop {
            reason: Some("tool_use".into()),
        }
        .into(),
    ];
    let run = drive(algorithm(3), request(), models(), {
        let calls = calls.clone();
        let finished = finished.clone();
        let events = events.clone();
        move |call| {
            let Call::Model(call) = call else {
                panic!("unexpected judge")
            };
            let index = calls.fetch_add(1, Ordering::SeqCst);
            let expected = request();
            assert!(call.recover_errors);
            assert_eq!(call.request.llm_request.model.as_deref(), Some("generator"));
            assert_eq!(
                call.request.llm_request.messages,
                expected.llm_request.messages
            );
            assert_eq!(call.request.llm_request.tools, expected.llm_request.tools);
            assert_eq!(call.request.llm_request.output, expected.llm_request.output);
            assert_eq!(call.request.llm_request.extensions.fields["seed"], 42);
            assert_eq!(call.request.llm_request.sampling.temperature, Some(0.8));
            assert!(call.request.llm_request.preservation.requests.is_empty());
            assert!(call.request.raw_request.is_none());
            let barrier = barrier.clone();
            let extras = extras.clone();
            let extras_done = extras_done.clone();
            let finished = finished.clone();
            let events = events.clone();
            async move {
                call.respond(async move {
                    barrier.wait().await;
                    if index == 0 {
                        extras_done.notified().await;
                    }
                    finished.lock().push(index);
                    if index != 0 && extras.fetch_add(1, Ordering::SeqCst) == 1 {
                        extras_done.notify_one();
                    }
                    if index == 0 {
                        Ok(Response {
                            llm_response: LlmResponse::Stream(
                                stream::iter(events.into_iter().map(Ok)).boxed(),
                            ),
                            metadata: Some(Metadata {
                                session_id: Some("session".into()),
                                ..Default::default()
                            }),
                            upstream_headers: [(
                                http::header::HeaderName::from_static("x-request-id"),
                                "request-zero".parse().unwrap(),
                            )]
                            .into_iter()
                            .collect(),
                        })
                    } else {
                        Ok(reply(format!("discarded {index}")))
                    }
                })
                .await
            }
        }
    });
    let outcome = tokio::time::timeout(Duration::from_secs(2), run)
        .await
        .unwrap()?;
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(finished.lock().last(), Some(&0));
    let evidence = outcome.metadata.unwrap().evidence.unwrap();
    assert_eq!(evidence["selected_index"], 0);
    assert_eq!(evidence["candidates"][0]["usage"]["output_tokens"], 9);
    let response = outcome.response.unwrap();
    assert_eq!(
        response.metadata.unwrap().session_id.as_deref(),
        Some("session")
    );
    assert_eq!(response.upstream_headers["x-request-id"], "request-zero");
    let LlmResponse::Stream(replay) = response.llm_response else {
        panic!("lost original stream")
    };
    assert_eq!(replay.try_collect::<Vec<_>>().await.unwrap(), events);
    Ok(())
}

#[tokio::test]
async fn failed_samples_are_dropped_and_the_run_fails_only_when_all_fail() {
    for failed in [vec![0], vec![1], vec![0, 1]] {
        let calls = AtomicUsize::new(0);
        let result = drive(algorithm(2), request(), models(), |call| {
            let Call::Model(call) = call else {
                panic!("unexpected judge")
            };
            let index = calls.fetch_add(1, Ordering::SeqCst);
            let is_failed = failed.contains(&index);
            async move {
                call.respond(async move {
                    if is_failed {
                        Err(LibsyError::client_call(
                            "generator",
                            LlmClientError::General(format!("failed {index}")),
                        ))
                    } else {
                        Ok(reply(format!("sample {index}")))
                    }
                })
                .await
            }
        })
        .await;
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        if failed.len() == 2 {
            // The first sample's error is the one reported.
            let Err(LibsyError::ClientCall { source, .. }) = result else {
                panic!("a run without samples succeeded")
            };
            assert!(source.to_string().contains("failed 0"));
            continue;
        }
        let outcome = result.unwrap();
        let survivor = 1 - failed[0];
        assert_eq!(
            completion_text(outcome.response.unwrap().llm_response.as_agg().unwrap()),
            format!("sample {survivor}")
        );
        let evidence = outcome.metadata.unwrap().evidence.unwrap();
        assert_eq!(evidence["selected_index"], survivor);
        assert_eq!(evidence["n_sampled"], 1);
        assert_eq!(evidence["candidates"][failed[0]]["is_success"], false);
    }
}

#[tokio::test]
async fn deadline_includes_draining_each_candidate_stream() {
    for stalled_index in [0, 1] {
        let calls = AtomicUsize::new(0);
        let algorithm = Arc::new(
            BestOfNActions::new(BestOfNActionsConfig {
                num_candidates: 2,
                candidate_timeout_ms: 50,
                ..Default::default()
            })
            .unwrap(),
        );
        let result = drive(algorithm, request(), models(), |call| {
            let Call::Model(call) = call else {
                panic!("unexpected judge")
            };
            let index = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                let response = if index == stalled_index {
                    Response {
                        llm_response: LlmResponse::Stream(stream::pending().boxed()),
                        metadata: None,
                        upstream_headers: Default::default(),
                    }
                } else {
                    reply("on time")
                };
                call.respond(std::future::ready(Ok(response))).await
            }
        });
        let outcome = tokio::time::timeout(Duration::from_secs(2), result)
            .await
            .unwrap()
            .unwrap();
        let evidence = outcome.metadata.unwrap().evidence.unwrap();
        assert_eq!(
            evidence["candidates"][stalled_index]["reason_code"],
            "timeout"
        );
        assert_eq!(evidence["selected_index"], 1 - stalled_index);
    }
}

#[tokio::test]
async fn unsupported_requests_fail_before_dispatch() {
    let mut unsupported = Vec::new();
    for (key, value) in [
        ("previous_response_id", json!("resp")),
        ("conversation", json!({"id": "conv"})),
        ("n", json!(2)),
    ] {
        let mut input = request();
        input
            .llm_request
            .extensions
            .fields
            .insert(key.into(), value);
        unsupported.push(input);
    }
    let mut provider_tools = request();
    provider_tools.llm_request.tools.push(Tool::Provider {
        provider: "openai_responses".into(),
        raw: json!({"type": "web_search"}),
    });
    unsupported.push(provider_tools);
    for input in unsupported {
        let result = drive(algorithm(2), input, models(), |_| async {
            panic!("unsupported request reached a provider")
        })
        .await;
        assert!(matches!(
            result,
            Err(LibsyError::ClientCall {
                source: LlmClientError::InvalidRequest { .. },
                ..
            })
        ));
    }
}

struct Dropped(Arc<AtomicUsize>);

impl Drop for Dropped {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn cancellation_drops_every_pending_candidate() {
    let started = Arc::new(Barrier::new(4));
    let dropped = Arc::new(AtomicUsize::new(0));
    let run = tokio::spawn(drive(algorithm(3), request(), models(), {
        let started = started.clone();
        let dropped = dropped.clone();
        move |call| {
            let started = started.clone();
            let dropped = dropped.clone();
            async move {
                let Call::Model(call) = call else {
                    panic!("unexpected judge")
                };
                call.respond(async move {
                    let _guard = Dropped(dropped);
                    started.wait().await;
                    std::future::pending().await
                })
                .await
            }
        }
    }));
    tokio::time::timeout(Duration::from_secs(2), started.wait())
        .await
        .unwrap();
    run.abort();
    assert!(matches!(run.await, Err(error) if error.is_cancelled()));
    assert_eq!(dropped.load(Ordering::SeqCst), 3);
}

/// A buffered response with one `bash` tool call.
fn bash_reply(command: &str, stop_reason: StopReason) -> Response {
    Response {
        llm_response: LlmResponse::Agg(AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: switchyard_protocol::Role::Assistant,
                content: vec![ContentBlock::ToolCall(ToolCall {
                    id: format!("call-{command}"),
                    name: "bash".into(),
                    arguments: json!({"command": command}),
                })],
                url_citations: Vec::new(),
                stop_reason: Some(stop_reason),
            }],
            ..AggLlmResponse::default()
        }),
        metadata: None,
        upstream_headers: Default::default(),
    }
}

fn selected_command(outcome: RoutingOutcome) -> String {
    let response = outcome.response.unwrap();
    let agg = response.llm_response.as_agg().unwrap();
    let ContentBlock::ToolCall(call) = &agg.outputs[0].content[0] else {
        panic!("selected response has no tool call")
    };
    call.arguments["command"].as_str().unwrap().to_string()
}

#[tokio::test]
async fn requests_without_tools_make_one_normal_call() -> Result<()> {
    let mut input = request();
    input.llm_request.tools.clear();
    let outcome = drive(algorithm(3), input, models(), |_| async {
        panic!("a request without tools was sampled")
    })
    .await?;
    assert!(outcome.response.is_none());
    assert_eq!(outcome.request.llm_request.sampling.temperature, Some(0.8));
    Ok(())
}

#[tokio::test]
async fn invalid_and_repeated_samples_are_skipped_without_a_verifier() -> Result<()> {
    for (samples, selected, valid, unique, reason) in [
        // Sample 0 was cut off. Samples 1 and 2 run the same command.
        (
            [
                ("ls", StopReason::MaxTokens),
                ("pwd", StopReason::ToolUse),
                ("pwd", StopReason::ToolUse),
            ],
            1,
            2,
            1,
            json!("skipped_identical"),
        ),
        // Distinct valid samples and no verifier: the first one is returned.
        (
            [
                ("ls", StopReason::Error),
                ("pwd", StopReason::ToolUse),
                ("cat a", StopReason::ToolUse),
            ],
            1,
            2,
            2,
            Value::Null,
        ),
        // Nothing can run: the first sample goes back for the harness to handle.
        (
            [
                ("ls", StopReason::MaxTokens),
                ("pwd", StopReason::MaxTokens),
                ("cat a", StopReason::Error),
            ],
            0,
            0,
            0,
            json!("all_invalid"),
        ),
    ] {
        let calls = AtomicUsize::new(0);
        let outcome = drive(algorithm(3), request(), models(), |call| {
            let Call::Model(call) = call else {
                panic!("unexpected decision call")
            };
            let (command, stop_reason) = samples[calls.fetch_add(1, Ordering::SeqCst)];
            async move {
                call.respond(std::future::ready(Ok(bash_reply(command, stop_reason))))
                    .await
            }
        })
        .await?;
        let evidence = outcome.metadata.clone().unwrap().evidence.unwrap();
        assert_eq!(evidence["selected_index"], selected);
        assert_eq!(evidence["n_valid"], valid);
        assert_eq!(evidence["n_unique"], unique);
        assert_eq!(evidence["fallback_reason"], reason);
        assert_eq!(evidence["verifier"], Value::Null);
        assert_eq!(evidence["candidates"][0]["is_valid"], false);
        assert_eq!(selected_command(outcome), samples[selected].0);
    }
    Ok(())
}

fn verified(config: BestOfNActionsConfig) -> (Arc<BestOfNActions>, Arc<RuntimeModels>) {
    (
        Arc::new(BestOfNActions::new(config).unwrap()),
        Arc::new(RuntimeModels::new(
            [
                (Category::Any, vec!["generator".into()]),
                (Category::Judge, vec!["verifier".into()]),
            ]
            .into(),
        )),
    )
}

/// The commands shown as candidates A and B in a verifier prompt.
fn compared(prompt: &str) -> (String, String) {
    let command = |label: &str| {
        let heading = format!("## CANDIDATE {label}\ntool: bash\ncommand: ");
        let (_, rest) = prompt.split_once(&heading).expect("candidate heading");
        rest.lines().next().unwrap().to_string()
    };
    (command("A"), command("B"))
}

/// A scored verdict that prefers `best` and ties every other pair.
fn verdict(prompt: &str, best: &str) -> Response {
    let (a, b) = compared(prompt);
    let (score_a, score_b, winner) = if a == best {
        (9, 3, "A")
    } else if b == best {
        (3, 9, "B")
    } else {
        (5, 5, "TIE")
    };
    let mut response = reply(format!(
        r#"{{"reasoning":"The preferred command makes progress.","scores":{{"A":{score_a},"B":{score_b}}},"winner":"{winner}"}}"#
    ));
    if let LlmResponse::Agg(agg) = &mut response.llm_response {
        agg.usage.input_tokens = Some(10);
        agg.usage.output_tokens = Some(2);
    }
    response
}

/// Serves `commands` as samples in order and answers verifier calls with `judge`.
async fn drive_verified<J>(
    config: BestOfNActionsConfig,
    commands: &[&'static str],
    judge: J,
) -> Result<RoutingOutcome>
where
    J: Fn(&Request) -> Result<Response> + Send + Sync + 'static,
{
    let (algorithm, models) = verified(config);
    let samples = AtomicUsize::new(0);
    let commands = commands.to_vec();
    let run = drive(algorithm, request(), models, move |call| {
        let Call::Model(call) = call else {
            panic!("unexpected decision call")
        };
        let response = if call.models[0].as_str() == "verifier" {
            assert!(call.recover_errors);
            judge(&call.request)
        } else {
            let command = commands[samples.fetch_add(1, Ordering::SeqCst)];
            Ok(bash_reply(command, StopReason::ToolUse))
        };
        async move { call.respond(std::future::ready(response)).await }
    });
    tokio::time::timeout(Duration::from_secs(5), run)
        .await
        .unwrap()
}

#[tokio::test]
async fn a_chat_verifier_compares_distinct_actions_and_the_winner_is_replayed() -> Result<()> {
    let outcome = drive_verified(
        BestOfNActionsConfig::default(),
        &["ls", "pwd", "pytest -q", "ls"],
        |verifier_request| {
            let request = &verifier_request.llm_request;
            assert_eq!(request.model.as_deref(), Some("verifier"));
            assert!(request.tools.is_empty());
            assert!(!request.stream);
            assert_eq!(request.sampling.temperature, Some(0.0));
            assert_eq!(request.output.max_output_tokens, Some(2048));
            assert_eq!(
                request.output.response_format.as_ref().unwrap()["json_schema"]["name"],
                "verifier_judgment"
            );
            assert_eq!(
                request.instructions[0].content,
                [ContentBlock::Text {
                    text: prompts::SCORE_SYSTEM.to_string()
                }]
            );
            let prompt = request.messages[0].text_content("").unwrap();
            assert!(prompt.starts_with("## ORIGINAL TASK (ground truth)\nfix the tests\n"));
            Ok(verdict(&prompt, "pytest -q"))
        },
    )
    .await?;
    let evidence = outcome.metadata.clone().unwrap().evidence.unwrap();
    assert_eq!(evidence["selected_index"], 2);
    assert_eq!(evidence["n_valid"], 4);
    assert_eq!(evidence["n_unique"], 3);
    assert_eq!(evidence["fallback_reason"], Value::Null);
    assert_eq!(evidence["candidates"][2]["score"], 1.0);
    assert_eq!(evidence["candidates"][3]["score"], Value::Null);
    let verifier = &evidence["verifier"];
    assert_eq!(verifier["model"], "verifier");
    assert_eq!(verifier["mode"], "score");
    assert_eq!(verifier["schedule"], "round_robin");
    assert_eq!(verifier["n_comparisons"], 3);
    assert_eq!(verifier["n_failed"], 0);
    assert_eq!(
        verifier["usage"],
        json!({"input_tokens": 30, "output_tokens": 6})
    );
    // The record names samples by index and holds no candidate text.
    assert!(!evidence.to_string().contains("pytest"));
    assert_eq!(selected_command(outcome), "pytest -q");
    Ok(())
}

#[tokio::test]
async fn more_than_four_samples_use_ring_and_pivot_stages() -> Result<()> {
    let commands = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"];
    let outcome = drive_verified(
        BestOfNActionsConfig {
            num_candidates: 8,
            ..Default::default()
        },
        &commands,
        |verifier_request| {
            let request = &verifier_request.llm_request;
            assert_eq!(
                request.instructions[0].content,
                [ContentBlock::Text {
                    text: prompts::SCORE_SYSTEM_2048.to_string()
                }]
            );
            Ok(verdict(
                &request.messages[0].text_content("").unwrap(),
                "c5",
            ))
        },
    )
    .await?;
    let evidence = outcome.metadata.clone().unwrap().evidence.unwrap();
    assert_eq!(evidence["selected_index"], 5);
    assert_eq!(evidence["verifier"]["schedule"], "ring_pivot");
    let comparisons = evidence["verifier"]["n_comparisons"].as_u64().unwrap();
    assert!(
        (22..=25).contains(&comparisons),
        "{comparisons} comparisons"
    );
    assert_eq!(selected_command(outcome), "c5");
    Ok(())
}

#[tokio::test]
async fn verifier_failures_fall_back_to_the_first_distinct_valid_sample() -> Result<()> {
    type Judge = fn(&Request) -> Result<Response>;
    let failing: [(Judge, u64); 3] = [
        (
            |_| {
                Err(LibsyError::client_call(
                    "verifier",
                    LlmClientError::General("down".into()),
                ))
            },
            120_000,
        ),
        (|_| Ok(reply("candidate A looks fine")), 120_000),
        (
            |_| {
                Ok(Response {
                    llm_response: LlmResponse::Stream(stream::pending().boxed()),
                    metadata: None,
                    upstream_headers: Default::default(),
                })
            },
            50,
        ),
    ];
    for (judge, verifier_timeout_ms) in failing {
        let outcome = drive_verified(
            BestOfNActionsConfig {
                num_candidates: 3,
                verifier_timeout_ms,
                ..Default::default()
            },
            &["ls", "pwd", "pytest -q"],
            judge,
        )
        .await?;
        let evidence = outcome.metadata.clone().unwrap().evidence.unwrap();
        assert_eq!(evidence["selected_index"], 0);
        assert_eq!(evidence["fallback_reason"], "incomplete_round_robin");
        assert_eq!(evidence["verifier"]["n_failed"], 3);
        assert_eq!(selected_command(outcome), "ls");
    }
    Ok(())
}

#[tokio::test]
async fn a_decision_verifier_is_asked_one_choice_per_pair() -> Result<()> {
    for with_probabilities in [true, false] {
        let (algorithm, models) = verified(BestOfNActionsConfig {
            num_candidates: 3,
            verifier_mode: VerifierMode::Decision,
            ..Default::default()
        });
        let samples = AtomicUsize::new(0);
        let outcome = drive(algorithm, request(), models, move |call| {
            let commands = ["ls", "pytest -q", "pwd"];
            let command = match &call {
                Call::Model(_) => Some(commands[samples.fetch_add(1, Ordering::SeqCst)]),
                Call::Decision(_) => None,
            };
            async move {
                let call = match call {
                    Call::Model(call) => {
                        let sample = bash_reply(command.unwrap(), StopReason::ToolUse);
                        return call.respond(std::future::ready(Ok(sample))).await;
                    }
                    Call::Decision(call) => call,
                };
                assert_eq!(call.model.as_str(), "verifier");
                let question = &call.request.questions["decision"];
                assert_eq!(question.instructions, json!(prompts::decision_system()));
                let DecisionKind::Choice { options } = &question.kind else {
                    panic!("verifier question is not a choice")
                };
                assert_eq!(
                    options
                        .iter()
                        .map(|option| option.id.as_str())
                        .collect::<Vec<_>>(),
                    ["A", "B"]
                );
                let prompt = call.request.input["comparison"].as_str().unwrap();
                assert!(prompt.ends_with("Return exactly one token: A or B."));
                let (a, b) = compared(prompt);
                let p_a = if a == "pytest -q" {
                    0.9
                } else if b == "pytest -q" {
                    0.1
                } else {
                    0.5
                };
                let response = DecisionResponse {
                    id: None,
                    model: Some(call.model.clone()),
                    answers: [(
                        "decision".to_string(),
                        DecisionAnswer {
                            value: DecisionValue::Choice {
                                selected: if p_a >= 0.5 { "A" } else { "B" }.into(),
                                probabilities: with_probabilities.then(|| {
                                    [
                                        ("A".to_string(), Probability(p_a)),
                                        ("B".to_string(), Probability(1.0 - p_a)),
                                    ]
                                    .into()
                                }),
                            },
                            provider_confidence: None,
                        },
                    )]
                    .into(),
                    usage: switchyard_protocol::Usage {
                        input_tokens: Some(7),
                        ..Default::default()
                    },
                };
                call.respond(std::future::ready(Ok(response))).await
            }
        })
        .await?;
        let evidence = outcome.metadata.clone().unwrap().evidence.unwrap();
        assert_eq!(evidence["selected_index"], 1);
        assert_eq!(evidence["verifier"]["mode"], "decision");
        assert_eq!(evidence["verifier"]["n_comparisons"], 3);
        assert_eq!(evidence["verifier"]["usage"]["input_tokens"], 21);
        assert_eq!(selected_command(outcome), "pytest -q");
    }
    Ok(())
}
