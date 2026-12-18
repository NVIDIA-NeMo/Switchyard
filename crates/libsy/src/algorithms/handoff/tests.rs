// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use switchyard_protocol::{
    DecisionAnswer, DecisionResponse, LlmClientError, Metadata, Probability, ToolResult,
    text_request,
};

use super::*;
use crate::{Call, RuntimeModels, drive};

fn request(count: usize) -> Request {
    let mut request = Request {
        llm_request: text_request(None, "Fix <parser> & café."),
        metadata: Some(Metadata {
            session_id: Some("session".into()),
            ..Default::default()
        }),
        ..Default::default()
    };
    for index in 0..count {
        request.llm_request.messages.push(Message::new(
            Role::Assistant,
            vec![
                ContentBlock::Text {
                    text: "actor commentary".into(),
                },
                ContentBlock::Reasoning {
                    text: "private reasoning".into(),
                    signature: None,
                    details: vec![],
                },
                ContentBlock::ToolCall(ToolCall {
                    id: format!("call-{index}"),
                    name: "bash".into(),
                    arguments: json!({"command": format!("cat file-{index}")}),
                }),
            ],
        ));
        request.llm_request.messages.push(Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: format!("call-{index}"),
                is_error: None,
                content: vec![ContentBlock::Text {
                    text: format!("result {index}: <ok> & café"),
                }],
            })],
        ));
    }
    request
}

async fn run(
    router: Arc<HandoffRouter>,
    request: Request,
    scores: &[Option<f64>],
) -> Result<(RoutingOutcome, Vec<DecisionRequest>)> {
    let calls = Mutex::new(Vec::new());
    let index = AtomicUsize::new(0);
    let models = Arc::new(RuntimeModels::new(HashMap::from([
        (Category::Capable, vec!["capable".into()]),
        (Category::Efficient, vec!["efficient".into()]),
        (Category::Judge, vec!["d3-lora".into()]),
        (Category::Any, vec!["capable".into(), "efficient".into()]),
    ])));
    let outcome = drive(router, request, models, |call| {
        let index = &index;
        let calls = &calls;
        async move {
            let Call::Decision(call) = call else {
                panic!("expected native decision call")
            };
            assert_eq!(call.model, "d3-lora");
            calls.lock().push(call.request.clone());
            let score = scores[index.fetch_add(1, Ordering::SeqCst)];
            let result = match score {
                Some(score) => Ok(DecisionResponse {
                    id: None,
                    model: Some("d3-lora".into()),
                    usage: Default::default(),
                    answers: BTreeMap::from([(
                        "handoff".into(),
                        DecisionAnswer {
                            value: DecisionValue::Boolean(BooleanEstimate::ProbabilityTrue(
                                Probability(score),
                            )),
                            provider_confidence: None,
                        },
                    )]),
                }),
                None => Err(LibsyError::client_call(
                    "d3-lora",
                    LlmClientError::UpstreamHttp {
                        status: http::StatusCode::BAD_REQUEST,
                        body: "context_length_exceeded".into(),
                        headers: Box::default(),
                    },
                )),
            };
            call.respond(std::future::ready(result)).await
        }
    })
    .await?;
    assert_eq!(index.load(Ordering::SeqCst), scores.len());
    Ok((outcome, calls.into_inner()))
}

fn router() -> Arc<HandoffRouter> {
    Arc::new(HandoffRouter::new(0.5, HandoffStateFormat::default()).unwrap())
}

#[tokio::test]
async fn opening_and_not_ready_cannot_fall_through_to_efficient() -> Result<()> {
    let router = router();
    let (opening, _) = run(router.clone(), request(0), &[]).await?;
    assert_eq!(opening.selected_model_ids, vec!["capable"]);
    let (waiting, _) = run(router.clone(), request(1), &[Some(0.5)]).await?;
    assert_eq!(waiting.selected_model_ids, vec!["capable"]);
    // Retrying the same request neither re-judges nor appends a second observation.
    let (retry, _) = run(router, request(1), &[]).await?;
    assert_eq!(retry.selected_model_ids, vec!["capable"]);
    Ok(())
}

#[tokio::test]
async fn native_input_matches_the_frozen_python_training_format() -> Result<()> {
    let (outcome, calls) = run(router(), request(2), &[Some(0.2), Some(0.8)]).await?;
    assert_eq!(outcome.selected_model_ids, vec!["efficient", "capable"]);
    assert_eq!(
        outcome.request.llm_request.messages,
        request(2).llm_request.messages
    );
    assert_eq!(
        outcome
            .metadata
            .as_ref()
            .unwrap()
            .evidence
            .as_ref()
            .unwrap()["handoff_tool_turn"],
        2
    );
    let fixture: Value = serde_json::from_str(include_str!("fixture.json")).unwrap();
    assert_eq!(calls[1].input, fixture["state"]);
    assert_eq!(
        calls[1].questions["handoff"].instructions,
        fixture["instructions"]
    );
    let DecisionKind::Boolean {
        true_description,
        false_description,
    } = &calls[1].questions["handoff"].kind
    else {
        panic!("d3 handoff uses the trained noul question")
    };
    assert_eq!(
        true_description.as_ref(),
        Some(&fixture["true_description"])
    );
    assert_eq!(
        false_description.as_ref(),
        Some(&fixture["false_description"])
    );
    Ok(())
}

#[tokio::test]
async fn nemotron_object_preserves_training_history_and_prior_judgments() -> Result<()> {
    let router = Arc::new(HandoffRouter::new(0.5, HandoffStateFormat::JsonObject)?);
    let (outcome, calls) = run(router, request(2), &[Some(0.2), Some(0.8)]).await?;
    assert_eq!(outcome.selected_model_ids[0], "efficient");
    let fixture: Value = serde_json::from_str(include_str!("fixture.json")).unwrap();
    let expected: Value = serde_json::from_str(fixture["state"].as_str().unwrap()).unwrap();
    // Compare serialized text: Value equality ignores key order, which training fixes.
    assert_eq!(calls[1].input.to_string(), expected.to_string());
    assert_eq!(
        calls[1].questions["handoff"].instructions,
        fixture["instructions"]
    );
    assert_eq!(
        outcome.request.llm_request.messages,
        request(2).llm_request.messages
    );
    Ok(())
}

#[tokio::test]
async fn readiness_is_retained_without_judging_later_steps() -> Result<()> {
    let router = router();
    run(router.clone(), request(1), &[Some(0.8)]).await?;
    let (later, _) = run(router, request(3), &[]).await?;
    assert_eq!(later.selected_model_ids[0], "efficient");
    Ok(())
}

#[tokio::test]
async fn full_history_exceeds_the_existing_ten_message_window() -> Result<()> {
    let (_, calls) = run(router(), request(12), &[Some(0.2); 12]).await?;
    let state: Value = serde_json::from_str(calls[11].input.as_str().unwrap()).unwrap();
    assert_eq!(state["history"].as_array().unwrap().len(), 23);
    assert!(
        state["history"][0]["content"]
            .as_str()
            .unwrap()
            .contains("original_task")
    );
    assert!(
        state["history"][22]["content"]
            .as_str()
            .unwrap()
            .contains("call-11")
    );
    Ok(())
}

#[tokio::test]
async fn failed_judgment_stays_capable_and_retries_without_fabricated_labels() -> Result<()> {
    let router = router();
    let (failed, _) = run(router.clone(), request(2), &[Some(0.2), None]).await?;
    assert_eq!(failed.selected_model_ids, vec!["capable"]);
    let (retry, calls) = run(router, request(2), &[Some(0.8)]).await?;
    assert_eq!(retry.selected_model_ids[0], "efficient");
    let state: Value = serde_json::from_str(calls[0].input.as_str().unwrap()).unwrap();
    assert_eq!(state["history"].as_array().unwrap().len(), 3);
    assert_eq!(state["history"][1]["content"], NOT_READY);
    Ok(())
}

#[tokio::test]
async fn malformed_probabilities_never_authorize_handoff() -> Result<()> {
    for score in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        let router = router();
        let (bad, _) = run(router.clone(), request(1), &[Some(score)]).await?;
        assert_eq!(bad.selected_model_ids, vec!["capable"]);
        let (retry, _) = run(router, request(1), &[Some(0.8)]).await?;
        assert_eq!(retry.selected_model_ids[0], "efficient");
    }
    Ok(())
}

#[tokio::test]
async fn waits_for_all_tool_results_before_judging() -> Result<()> {
    let router = router();
    let mut pending = request(2);
    pending.llm_request.messages.pop();
    let (waiting, _) = run(router.clone(), pending, &[]).await?;
    assert_eq!(waiting.selected_model_ids, vec!["capable"]);
    let (complete, _) = run(router, request(2), &[Some(0.8)]).await?;
    assert_eq!(complete.selected_model_ids[0], "efficient");
    Ok(())
}

#[tokio::test]
async fn task_and_agent_state_are_independent_inside_a_session() -> Result<()> {
    let router = router();
    run(router.clone(), request(1), &[Some(0.8)]).await?;
    for (agent, task) in [(Some("worker"), None), (None, Some("second-task"))] {
        let mut other = request(1);
        let metadata = other.metadata.as_mut().unwrap();
        metadata.agent_id = agent.map(str::to_string);
        metadata.task_id = task.map(str::to_string);
        let (result, _) = run(router.clone(), other, &[Some(0.2)]).await?;
        assert_eq!(result.selected_model_ids, vec!["capable"]);
    }
    let (original, _) = run(router, request(1), &[]).await?;
    assert_eq!(original.selected_model_ids[0], "efficient");
    Ok(())
}

#[tokio::test]
async fn shortened_or_changed_history_stays_capable() -> Result<()> {
    let router = router();
    run(router.clone(), request(2), &[Some(0.2), Some(0.8)]).await?;
    let mut shortened = request(3);
    shortened.llm_request.messages.drain(1..3);
    let original = shortened.llm_request.messages.clone();
    let (result, _) = run(router.clone(), shortened, &[]).await?;
    assert_eq!(result.selected_model_ids, vec!["capable"]);
    assert_eq!(result.request.llm_request.messages, original);
    let mut changed = request(2);
    changed.llm_request.messages[0] = Message::text(Role::User, "New task");
    let (result, _) = run(router, changed, &[]).await?;
    assert_eq!(result.selected_model_ids, vec!["capable"]);
    Ok(())
}

#[tokio::test]
async fn user_followups_are_not_silently_hidden_from_the_judge() -> Result<()> {
    let mut request = request(1);
    request.llm_request.messages.push(Message::text(
        Role::User,
        "Actually use a different approach",
    ));
    let (result, _) = run(router(), request, &[]).await?;
    assert_eq!(result.selected_model_ids, vec!["capable"]);
    Ok(())
}

#[tokio::test]
async fn codex_environment_updates_keep_the_handoff() -> Result<()> {
    let router = router();
    run(router.clone(), request(1), &[Some(0.8)]).await?;
    let mut dated = request(2);
    dated.llm_request.messages.insert(
        3,
        Message::text(
            Role::User,
            "<environment_context>\n  <current_date>2026-12-12</current_date>\n</environment_context>",
        ),
    );
    let (result, _) = run(router, dated, &[]).await?;
    assert_eq!(result.selected_model_ids[0], "efficient");
    Ok(())
}

#[tokio::test]
async fn blank_user_text_after_tools_keeps_the_handoff() -> Result<()> {
    let router = router();
    run(router.clone(), request(1), &[Some(0.8)]).await?;
    let mut blank = request(2);
    blank
        .llm_request
        .messages
        .insert(3, Message::text(Role::User, " \n"));
    let (result, _) = run(router, blank, &[]).await?;
    assert_eq!(result.selected_model_ids[0], "efficient");
    Ok(())
}

fn compacted(count: usize) -> Request {
    let mut request = request(count);
    request.llm_request.messages.insert(
        1,
        Message::text(
            Role::User,
            "Another language model started to solve this problem and produced a summary of its thinking process. Summary.",
        ),
    );
    request.llm_request.has_compaction = true;
    request
}

#[tokio::test]
async fn compaction_restarts_the_history_and_keeps_the_handoff() -> Result<()> {
    let router = router();
    run(router.clone(), request(2), &[Some(0.2), Some(0.8)]).await?;
    for count in [1, 2] {
        let (result, _) = run(router.clone(), compacted(count), &[]).await?;
        assert_eq!(result.selected_model_ids[0], "efficient");
    }
    Ok(())
}

#[tokio::test]
async fn compaction_before_handoff_resumes_judging() -> Result<()> {
    let router = router();
    run(router.clone(), request(2), &[Some(0.2), Some(0.3)]).await?;
    let (result, calls) = run(router, compacted(1), &[Some(0.8)]).await?;
    assert_eq!(result.selected_model_ids[0], "efficient");
    assert_eq!(calls.len(), 1);
    Ok(())
}

#[test]
fn validates_threshold() {
    for threshold in [-0.1, 1.1, f64::NAN] {
        assert!(HandoffRouter::new(threshold, HandoffStateFormat::default()).is_err());
    }
}

#[tokio::test]
async fn finishing_a_child_does_not_erase_the_parents_handoff() -> Result<()> {
    let router = router();
    run(router.clone(), request(1), &[Some(0.8)]).await?;
    let mut child = request(1);
    let metadata = child.metadata.as_mut().unwrap();
    metadata.agent_id = Some("worker".into());
    metadata.session_final = Some(true);
    run(router.clone(), child, &[Some(0.2)]).await?;
    let (parent, _) = run(router, request(1), &[]).await?;
    assert_eq!(parent.selected_model_ids[0], "efficient");
    assert_eq!(
        parent.request.metadata.unwrap().session_id.as_deref(),
        Some("session")
    );
    Ok(())
}

#[tokio::test]
async fn the_judge_budget_spreads_a_long_history_over_requests() -> Result<()> {
    let router = Arc::new(HandoffRouter::with_judge_budget(
        0.5,
        HandoffStateFormat::default(),
        std::time::Duration::ZERO,
    )?);
    // A zero budget allows one judge call per request; judged turns are kept.
    let (first, _) = run(router.clone(), request(3), &[Some(0.2)]).await?;
    assert_eq!(first.selected_model_ids, vec!["capable"]);
    let evidence = first.metadata.unwrap().evidence.unwrap();
    assert_eq!(evidence["reason_code"], "judge_budget_exhausted");
    run(router.clone(), request(3), &[Some(0.3)]).await?;
    let (ready, calls) = run(router, request(3), &[Some(0.8)]).await?;
    assert_eq!(ready.selected_model_ids[0], "efficient");
    // The third request judges only turn 3, after the two kept NOT_READY turns.
    let state: Value = serde_json::from_str(calls[0].input.as_str().unwrap()).unwrap();
    assert_eq!(state["history"].as_array().unwrap().len(), 5);
    Ok(())
}

#[tokio::test]
async fn a_child_without_an_id_cannot_inherit_or_clear_the_parents_handoff() -> Result<()> {
    let router = router();
    run(router.clone(), request(1), &[Some(0.8)]).await?;
    let mut child = request(1);
    let metadata = child.metadata.as_mut().unwrap();
    metadata.is_subagent = true;
    metadata.session_final = Some(true);
    let (result, _) = run(router.clone(), child, &[]).await?;
    assert_eq!(result.selected_model_ids, vec!["capable"]);
    let (parent, _) = run(router, request(2), &[]).await?;
    assert_eq!(parent.selected_model_ids[0], "efficient");
    Ok(())
}

#[tokio::test]
async fn prompt_cache_key_keeps_handoff_state_without_a_session_header() -> Result<()> {
    let router = router();
    let headerless = |count, key: Option<&str>| {
        let mut request = request(count);
        request.metadata = None;
        if let Some(key) = key {
            let fields = &mut request.llm_request.extensions.fields;
            fields.insert("prompt_cache_key".into(), json!(key));
        }
        request
    };
    run(
        router.clone(),
        headerless(1, Some("thread-a")),
        &[Some(0.8)],
    )
    .await?;
    let (later, _) = run(router.clone(), headerless(3, Some("thread-a")), &[]).await?;
    assert_eq!(later.selected_model_ids[0], "efficient");
    assert!(later.request.metadata.is_none());
    let (other, _) = run(
        router.clone(),
        headerless(1, Some("thread-b")),
        &[Some(0.2)],
    )
    .await?;
    assert_eq!(other.selected_model_ids, vec!["capable"]);
    // Without a session or key there is no state to keep, so the history is judged again.
    run(router.clone(), headerless(1, None), &[Some(0.8)]).await?;
    let (bare, _) = run(router, headerless(2, None), &[Some(0.2), Some(0.2)]).await?;
    assert_eq!(bare.selected_model_ids, vec!["capable"]);
    Ok(())
}
