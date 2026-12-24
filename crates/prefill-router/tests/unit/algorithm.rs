// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use libsy::{Algorithm, Call, LibsyError, RuntimeModels};
use switchyard_protocol::{
    Category, ContentBlock, LlmRequest, Message, ModelId, Request, Role, ToolResult, text_request,
};

use crate::{PrefillForward, PrefillRouterAlgo, Result};

struct RecordingForward {
    calls: Arc<AtomicUsize>,
    prompts: Arc<std::sync::Mutex<Vec<String>>>,
}

impl PrefillForward for RecordingForward {
    fn output_count(&self) -> usize {
        2
    }

    fn forward(&mut self, prompts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.prompts
            .lock()
            .expect("test prompts lock")
            .extend_from_slice(prompts);
        Ok(prompts
            .iter()
            .map(|prompt| {
                if prompt.contains("follow-up") {
                    vec![0.1, 0.9]
                } else {
                    vec![0.8, 0.2]
                }
            })
            .collect())
    }

    fn unload(&mut self) -> Result<()> {
        Ok(())
    }
}

fn target_set() -> Vec<ModelId> {
    vec![ModelId::from("small"), ModelId::from("large")]
}

fn forward() -> (
    RecordingForward,
    Arc<AtomicUsize>,
    Arc<std::sync::Mutex<Vec<String>>>,
) {
    let calls = Arc::new(AtomicUsize::new(0));
    let prompts = Arc::new(std::sync::Mutex::new(Vec::new()));
    (
        RecordingForward {
            calls: Arc::clone(&calls),
            prompts: Arc::clone(&prompts),
        },
        calls,
        prompts,
    )
}

async fn serve_decision(call: libsy::CallDecision) -> libsy::Result<()> {
    let response = switchyard_protocol::DecisionResponse {
        id: None,
        model: Some(call.model.clone()),
        answers: Default::default(),
        usage: Default::default(),
    };
    call.respond(std::future::ready(Ok(response))).await
}

async fn selected(route: Arc<dyn Algorithm>, request: Request) -> libsy::Result<String> {
    let outcome = libsy::drive(
        route,
        request,
        Arc::new(RuntimeModels::new([(Category::Any, target_set())].into())),
        |call| async move {
            let call = match call {
                Call::Model(call) => *call,
                Call::Decision(call) => return serve_decision(*call).await,
            };
            call.respond(std::future::ready(Ok(switchyard_protocol::Response {
                llm_response: switchyard_protocol::LlmResponse::Agg(
                    switchyard_protocol::text_response(None, "unused"),
                ),
                metadata: None,
                upstream_headers: Default::default(),
            })))
            .await
        },
    )
    .await?;
    Ok(outcome.selected_model_id()?.to_string())
}

fn request(messages: Vec<Message>) -> Request {
    Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: None,
    }
}

#[tokio::test]
async fn empty_trailing_turn_does_not_score_the_previous_exchange() -> libsy::Result<()> {
    let (forward, calls, prompts) = forward();
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(target_set(), forward).map_err(|error| {
            LibsyError::AlgorithmError {
                message: error.to_string(),
            }
        })?,
    );
    // The newest user turn has no text; the turn before the assistant's reply
    // belongs to a finished exchange and must not be scored in its place.
    let routed = selected(
        route,
        request(vec![
            Message::text(Role::User, "initial task"),
            Message::text(Role::Assistant, "done"),
            Message::text(Role::User, "   "),
        ]),
    )
    .await?;
    assert_eq!(routed, "small");
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert!(prompts.lock().expect("test prompts lock").is_empty());
    Ok(())
}

#[tokio::test]
async fn empty_user_turn_beside_the_person_still_scores_the_person() -> libsy::Result<()> {
    let (forward, _calls, prompts) = forward();
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(target_set(), forward).map_err(|error| {
            LibsyError::AlgorithmError {
                message: error.to_string(),
            }
        })?,
    );
    // No assistant reply between the two: the empty turn is skipped and the
    // person's text in the same exchange is scored.
    selected(
        route,
        request(vec![
            Message::text(Role::User, "initial task"),
            Message::text(Role::User, "   "),
        ]),
    )
    .await?;
    assert_eq!(
        prompts.lock().expect("test prompts lock").as_slice(),
        ["initial task"]
    );
    Ok(())
}

#[tokio::test]
async fn tool_result_after_the_person_is_walked_past_not_skipped() -> libsy::Result<()> {
    let (forward, _calls, prompts) = forward();
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(target_set(), forward).map_err(|error| {
            LibsyError::AlgorithmError {
                message: error.to_string(),
            }
        })?,
    );
    // A tool result is a text-less user message inside the current exchange;
    // it must not count as a skipped turn that ends the search at the tool call.
    selected(
        route,
        request(vec![
            Message::text(Role::User, "follow-up task"),
            Message::text(Role::Assistant, "calling a tool"),
            Message::new(
                Role::User,
                vec![ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "call-1".to_string(),
                    content: vec![ContentBlock::Text {
                        text: "tool output".to_string(),
                    }],
                    is_error: None,
                })],
            ),
        ]),
    )
    .await?;
    assert_eq!(
        prompts.lock().expect("test prompts lock").as_slice(),
        ["follow-up task"]
    );
    Ok(())
}

#[tokio::test]
async fn routes_on_latest_user_text_and_reuses_decision_for_tool_steps() -> libsy::Result<()> {
    let (forward, calls, prompts) = forward();
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(target_set(), forward).map_err(|error| {
            LibsyError::AlgorithmError {
                message: error.to_string(),
            }
        })?,
    );

    let routed = selected(
        Arc::clone(&route),
        request(vec![
            Message::text(Role::User, "initial task"),
            Message::text(Role::Assistant, "working"),
            Message::text(Role::User, "follow-up task"),
        ]),
    )
    .await?;
    assert_eq!(routed, "large");
    assert_eq!(
        prompts.lock().expect("test prompts lock").as_slice(),
        ["follow-up task"]
    );

    let continuation = selected(
        Arc::clone(&route),
        request(vec![
            Message::text(Role::User, "initial task"),
            Message::text(Role::Assistant, "working"),
            Message::text(Role::User, "follow-up task"),
            Message::text(Role::Assistant, "calling a tool"),
            Message::new(
                Role::User,
                vec![ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "call-1".to_string(),
                    content: vec![ContentBlock::Text {
                        text: "tool output".to_string(),
                    }],
                    is_error: None,
                })],
            ),
        ]),
    )
    .await?;
    assert_eq!(continuation, "large");
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let fallback = selected(
        route,
        Request {
            llm_request: text_request(Some("auto".to_string()), ""),
            raw_request: None,
            metadata: None,
        },
    )
    .await?;
    assert_eq!(fallback, "small");
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    Ok(())
}

fn tool_continuation() -> Vec<Message> {
    vec![
        Message::text(Role::Assistant, "calling tool"),
        Message::new(
            Role::User,
            vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: "call-prefill".to_string(),
                content: vec![ContentBlock::Text {
                    text: "rows=17".to_string(),
                }],
                is_error: None,
            })],
        ),
    ]
}

fn build_prefill(forward: impl PrefillForward + 'static) -> libsy::Result<Arc<PrefillRouterAlgo>> {
    PrefillRouterAlgo::from_forward(target_set(), forward)
        .map(Arc::new)
        .map_err(|error| LibsyError::AlgorithmError {
            message: error.to_string(),
        })
}

#[tokio::test]
async fn session_final_serves_retained_target_then_releases_session_assignment() -> libsy::Result<()>
{
    let (forward, calls, _prompts) = forward();
    let algo = build_prefill(forward)?;
    let route: Arc<dyn Algorithm> = Arc::clone(&algo) as _;

    let with_session = |messages: Vec<Message>, session_final: bool| Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(switchyard_protocol::Metadata {
            session_id: Some("prefill-session-1".to_string()),
            session_final: Some(session_final),
            ..switchyard_protocol::Metadata::default()
        }),
    };

    assert_eq!(
        selected(
            Arc::clone(&route),
            with_session(vec![Message::text(Role::User, "follow-up task")], false),
        )
        .await?,
        "large"
    );
    assert_eq!(
        selected(Arc::clone(&route), with_session(tool_continuation(), true)).await?,
        "large"
    );
    assert_eq!(
        selected(route, with_session(tool_continuation(), false)).await?,
        "small"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    Ok(())
}

#[tokio::test]
async fn unkeyed_final_preserves_message_affinity_and_unidentified_child_cannot_clear_session()
-> libsy::Result<()> {
    let (forward, calls, _prompts) = forward();
    let route: Arc<dyn Algorithm> = build_prefill(forward)?;

    let mut unkeyed_with_tool = vec![Message::text(Role::User, "follow-up shared")];
    unkeyed_with_tool.extend(tool_continuation());

    assert_eq!(
        selected(
            Arc::clone(&route),
            Request {
                llm_request: text_request(Some("auto".to_string()), "follow-up shared"),
                raw_request: None,
                metadata: None,
            },
        )
        .await?,
        "large"
    );
    assert_eq!(
        selected(
            Arc::clone(&route),
            Request {
                llm_request: LlmRequest {
                    model: Some("auto".to_string()),
                    messages: unkeyed_with_tool.clone(),
                    ..LlmRequest::default()
                },
                raw_request: None,
                metadata: Some(switchyard_protocol::Metadata {
                    session_final: Some(true),
                    ..switchyard_protocol::Metadata::default()
                }),
            },
        )
        .await?,
        "large"
    );
    assert_eq!(
        selected(
            Arc::clone(&route),
            Request {
                llm_request: LlmRequest {
                    model: Some("auto".to_string()),
                    messages: unkeyed_with_tool,
                    ..LlmRequest::default()
                },
                raw_request: None,
                metadata: None,
            },
        )
        .await?,
        "large"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let session_req = |messages: Vec<Message>,
                       agent_id: Option<&str>,
                       is_subagent: bool,
                       session_final: bool| Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(switchyard_protocol::Metadata {
            session_id: Some("sess-family".to_string()),
            agent_id: agent_id.map(str::to_string),
            is_subagent,
            session_final: Some(session_final),
            ..switchyard_protocol::Metadata::default()
        }),
    };

    assert_eq!(
        selected(
            Arc::clone(&route),
            session_req(
                vec![Message::text(Role::User, "follow-up root")],
                None,
                false,
                false
            ),
        )
        .await?,
        "large"
    );
    assert_eq!(
        selected(
            Arc::clone(&route),
            session_req(
                vec![Message::text(Role::User, "follow-up child")],
                Some("worker-1"),
                true,
                false
            ),
        )
        .await?,
        "large"
    );

    // An unidentifiable child cannot clear the session family.
    let _ = selected(
        Arc::clone(&route),
        session_req(tool_continuation(), None, true, true),
    )
    .await?;
    assert_eq!(
        selected(
            Arc::clone(&route),
            session_req(tool_continuation(), None, false, false)
        )
        .await?,
        "large"
    );

    // An identified session-final turn clears the whole session family, matching VGR and FallThrough.
    assert_eq!(
        selected(
            Arc::clone(&route),
            session_req(tool_continuation(), Some("worker-1"), true, true)
        )
        .await?,
        "large"
    );
    assert_eq!(
        selected(
            Arc::clone(&route),
            session_req(tool_continuation(), Some("worker-1"), true, false)
        )
        .await?,
        "small"
    );
    assert_eq!(
        selected(route, session_req(tool_continuation(), None, false, false)).await?,
        "small"
    );
    Ok(())
}

struct GatedForward {
    entered_tx: Option<std::sync::mpsc::SyncSender<()>>,
    release_rx: Option<std::sync::mpsc::Receiver<()>>,
}

impl PrefillForward for GatedForward {
    fn output_count(&self) -> usize {
        2
    }

    fn forward(&mut self, prompts: &[String]) -> Result<Vec<Vec<f32>>> {
        if let Some(tx) = self.entered_tx.take() {
            let _ = tx.send(());
        }
        if let Some(rx) = self.release_rx.take() {
            let _ = rx.recv();
        }
        Ok(prompts
            .iter()
            .map(|prompt| {
                if prompt.contains("follow-up") {
                    vec![0.1, 0.9]
                } else {
                    vec![0.8, 0.2]
                }
            })
            .collect())
    }

    fn unload(&mut self) -> Result<()> {
        Ok(())
    }
}

fn session_req_for(session_id: &str, messages: Vec<Message>, session_final: bool) -> Request {
    Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(switchyard_protocol::Metadata {
            session_id: Some(session_id.to_string()),
            session_final: Some(session_final),
            ..switchyard_protocol::Metadata::default()
        }),
    }
}

#[tokio::test]
async fn cancelled_queued_session_final_retires_session_despite_slow_turn() -> libsy::Result<()> {
    use std::task::Poll;

    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
    let algo = build_prefill(GatedForward {
        entered_tx: Some(entered_tx),
        release_rx: Some(release_rx),
    })?;
    let route: Arc<dyn Algorithm> = Arc::clone(&algo) as _;
    let session_req = |messages: Vec<Message>, final_turn: bool| {
        session_req_for("sess-overlap", messages, final_turn)
    };

    let slow_turn = tokio::spawn(selected(
        Arc::clone(&route),
        session_req(vec![Message::text(Role::User, "follow-up slow")], false),
    ));
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("entered forward"))
        .await
        .expect("join");

    {
        let mut queued_final = Box::pin(selected(
            Arc::clone(&route),
            session_req(vec![Message::text(Role::User, "follow-up close")], true),
        ));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(matches!(
            std::future::Future::poll(queued_final.as_mut(), &mut cx),
            Poll::Pending
        ));
        tokio::task::yield_now().await;
    }
    tokio::task::yield_now().await;

    release_tx.send(()).expect("release forward");
    assert_eq!(slow_turn.await.expect("slow join")?, "large");

    assert_eq!(
        selected(Arc::clone(&route), session_req(tool_continuation(), false)).await?,
        "small"
    );

    assert_eq!(
        selected(
            Arc::clone(&route),
            session_req(vec![Message::text(Role::User, "follow-up reused")], false),
        )
        .await?,
        "large"
    );
    let mut whitespace_child = session_req(tool_continuation(), true);
    if let Some(meta) = &mut whitespace_child.metadata {
        meta.is_subagent = true;
        meta.agent_id = Some("   ".to_string());
    }
    assert_eq!(
        selected(Arc::clone(&route), whitespace_child).await?,
        "small"
    );
    assert_eq!(
        selected(Arc::clone(&route), session_req(tool_continuation(), false)).await?,
        "large"
    );
    Ok(())
}

#[tokio::test]
async fn delayed_overlapping_final_cannot_clear_replacement_session_affinity() -> libsy::Result<()>
{
    use std::task::Poll;

    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
    let algo = build_prefill(GatedForward {
        entered_tx: Some(entered_tx),
        release_rx: Some(release_rx),
    })?;
    let route: Arc<dyn Algorithm> = Arc::clone(&algo) as _;
    let session_req = |messages: Vec<Message>, final_turn: bool| {
        session_req_for("sess-two-finals", messages, final_turn)
    };

    let blocker = tokio::spawn(selected(
        Arc::clone(&route),
        Request {
            llm_request: text_request(Some("auto".to_string()), "blocker"),
            raw_request: None,
            metadata: None,
        },
    ));
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("entered forward"))
        .await
        .expect("join");

    let mut delayed_final = Box::pin(selected(
        Arc::clone(&route),
        session_req(vec![Message::text(Role::User, "follow-up old-final")], true),
    ));
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(matches!(
        std::future::Future::poll(delayed_final.as_mut(), &mut cx),
        Poll::Pending
    ));
    tokio::task::yield_now().await;

    assert_eq!(
        selected(Arc::clone(&route), session_req(tool_continuation(), true)).await?,
        "small"
    );

    let replacement_req = session_req(
        vec![Message::text(Role::User, "follow-up replacement")],
        false,
    );
    let replacement_turn = algo.affinity.begin_turn(
        replacement_req
            .metadata
            .as_ref()
            .and_then(|m| m.session_id.as_deref()),
    );
    algo.affinity.record_decision_for_turn(
        &replacement_turn,
        &replacement_req,
        &ModelId::from("large"),
        None,
    );
    drop(replacement_turn);

    drop(delayed_final);
    tokio::task::yield_now().await;

    release_tx.send(()).expect("release forward");
    assert_eq!(blocker.await.expect("blocker join")?, "small");

    assert_eq!(
        selected(route, session_req(tool_continuation(), false)).await?,
        "large"
    );
    Ok(())
}
