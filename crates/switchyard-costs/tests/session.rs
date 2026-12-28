// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::json;
use std::{collections::BTreeMap, sync::Arc, time::Duration};
use switchyard_costs::session::{
    CostSource, InputCacheUsage, Metadata, ModelCallObservation, ObservedCall, RecordedCost,
    SessionCall, SessionState, ToolCall, Usage,
};
use switchyard_protocol::{
    LlmResponse, Request, Response, slice_to_header_map, text_request, text_response,
};

fn observed(model: &str) -> ObservedCall {
    ObservedCall {
        request: Arc::new(Default::default()),
        response: None,
        outcome: ModelCallObservation {
            logical_call_id: None,
            selected_model: model.into(),
            is_success: true,
            duration: Duration::from_millis(12),
            usage: Some(Usage {
                input_tokens: Some(10),
                ..Usage::default()
            }),
        },
    }
}

#[test]
fn each_external_call_appends_once_even_when_header_ids_repeat() {
    let pool = vec!["a".into(), "b".into()];
    let mut state = SessionState::new("s", pool.clone());
    assert_eq!(state.last_call_index(), None);
    assert!(state.snapshot(0..=0).is_none());
    let headers = slice_to_header_map(&[
        ("x-switchyard-session-id", "s"),
        ("x-switchyard-turn-id", "u1"),
        ("x-stage", "edit"),
    ]);
    let request = Request {
        llm_request: text_request(None, "Fix the parser"),
        metadata: Some(Metadata {
            http_headers: Some(headers.clone()),
            extra_metadata: Some(BTreeMap::from([("stage".into(), "edit".into())])),
            ..Metadata::from_headers(&headers)
        }),
        ..Request::default()
    };
    let response = Response {
        llm_response: LlmResponse::Agg(text_response(None, "Done")),
        metadata: Some(Metadata {
            served_model: Some("served-a".into()),
            ..Metadata::default()
        }),
        upstream_headers: Default::default(),
    };
    let mut first_call = SessionCall::new(observed("a"));
    assert_eq!(first_call.call_index(), None);
    first_call.request_metadata = request.metadata.clone();
    first_call.response_metadata = response.metadata;
    let first_call = state.append_call(first_call).unwrap();
    assert_eq!(first_call.call_index(), Some(0));
    assert_eq!(
        first_call.response_metadata.as_ref().unwrap().served_model,
        Some("served-a".into())
    );
    assert_eq!(state.snapshot(0..=0).unwrap().len(), 1);

    let mut outcome = observed("b");
    outcome.outcome.is_success = false;
    let mut next_call = SessionCall::new(outcome);
    next_call.request_metadata = request.metadata;
    let second = state.append_call(next_call).unwrap();
    assert_eq!(second.call_index(), Some(1));
    assert!(second.response_metadata.is_none());
    let third = state.append_call(SessionCall::new(observed("a"))).unwrap();
    assert_eq!(third.call_index(), Some(2));
    assert_eq!(state.last_call_index(), Some(2));
    assert_eq!(state.model_pool, pool);
    let calls = state.snapshot(0..=1).unwrap();
    assert_eq!(calls.len(), 2);
    let second = &calls[1];
    assert_eq!(second.observed.outcome.selected_model, "b");
    assert_eq!(
        second.observed.outcome.usage.as_ref().unwrap().input_tokens,
        Some(10)
    );
    let request = second.request_metadata.as_ref().unwrap();
    assert_eq!(request.turn_id.as_deref(), Some("u1"));
    assert_eq!(request.http_headers.as_ref().unwrap()["x-stage"], "edit");
    assert_eq!(request.extra_metadata.as_ref().unwrap()["stage"], "edit");
    assert_eq!(state.snapshot(0..=2).unwrap().len(), 3);
    assert!(state.snapshot(0..=usize::MAX).is_none());
    let reversed = std::ops::RangeInclusive::new(1, 0);
    assert!(state.snapshot(reversed).is_none());
}

#[test]
fn wrong_session_does_not_change_the_ledger() {
    let mut state = SessionState::new("one", vec!["m".into()]);
    let wrong_session = Metadata {
        session_id: Some("two".into()),
        ..Metadata::default()
    };
    for (request_metadata, response_metadata) in [
        (Some(wrong_session.clone()), None),
        (None, Some(wrong_session)),
    ] {
        let mut call = SessionCall::new(observed("m"));
        call.request_metadata = request_metadata;
        call.response_metadata = response_metadata;
        let err = state.append_call(call).err().unwrap();
        assert_eq!(err.expected, "one");
        assert_eq!(err.actual, "two");
    }
    assert_eq!(state.session_id(), "one");
    assert!(state.calls().is_empty());
    let call = state.append_call(SessionCall::new(observed("m"))).unwrap();
    assert_eq!(call.call_index(), Some(0));
    assert!(call.request_metadata.is_none());
}

#[test]
fn snapshots_preserve_partial_measurements_and_reported_zeroes() {
    let mut state = SessionState::new("s", vec!["a".into()]);
    let tool = ToolCall {
        id: "t1".into(),
        name: "read".into(),
        arguments: json!({"path": "lib.rs"}),
    };
    let mut outcome = observed("a");
    outcome.outcome.usage.as_mut().unwrap().provider_cost = Some(0.0);
    let mut call = SessionCall::new(outcome);
    call.observed.response = Some(Arc::new(switchyard_protocol::AggLlmResponse {
        outputs: vec![switchyard_protocol::ResponseOutput {
            role: switchyard_protocol::Role::Assistant,
            content: vec![switchyard_protocol::ContentBlock::ToolCall(tool.clone())],
            url_citations: Vec::new(),
            stop_reason: Some(switchyard_protocol::StopReason::ToolUse),
        }],
        ..Default::default()
    }));
    Arc::make_mut(call.observed.response.as_mut().unwrap())
        .usage
        .provider_cost = Some(1.25);
    call.observed.outcome.usage.as_mut().unwrap().provider_cost = None;
    assert_eq!(call.spend().cost.unwrap().usd, 1.25);
    call.observed.outcome.usage.as_mut().unwrap().provider_cost = Some(0.0);
    state.append_call(call).unwrap();
    state.append_call(SessionCall::new(observed("a"))).unwrap();
    let call = &state.snapshot(0..=0).unwrap()[0];
    assert_eq!(call.call_index(), Some(0));
    assert_eq!(call.observed.outcome.duration, Duration::from_millis(12));
    let spend = call.spend();
    assert_eq!(
        spend.cost,
        Some(RecordedCost {
            usd: 0.0,
            source: CostSource::ProviderReported
        })
    );
    assert_eq!((spend.input_usd, spend.output_usd), (None, None));
    assert_eq!((spend.cache_read_usd, spend.cache_write_usd), (None, None));
    assert_eq!(call.response_tool_calls().collect::<Vec<_>>(), vec![&tool]);
    let latest = &state.calls()[1];
    assert_eq!(latest.call_index(), Some(1));
    assert!(latest.observed.response.is_none());
    assert_eq!(latest.response_tool_calls().count(), 0);
    assert!(latest.spend().cost.is_none());
}

#[test]
fn prediction_schema_reserves_binary_labels_for_both_horizons() {
    use switchyard_costs::session::{
        CostPrediction,
        PredictionHorizon::{EndOfTask, NextCall},
    };

    let mut state = SessionState::new("s", vec!["a".into()]);
    state.append_call(SessionCall::new(observed("a"))).unwrap();
    for (horizon, name) in [(NextCall, "next_call"), (EndOfTask, "end_of_task")] {
        let output = state.predict_cost(horizon);
        let expected = json!({"horizon": name, "health": null, "derived_complexity": null});
        assert_eq!(serde_json::to_value(output).unwrap(), expected);
    }
    for (health, complexity) in [("healthy", "low"), ("unhealthy", "high")] {
        let labels =
            json!({"horizon": "next_call", "health": health, "derived_complexity": complexity});
        let parsed: CostPrediction = serde_json::from_value(labels.clone()).unwrap();
        assert_eq!(serde_json::to_value(parsed).unwrap(), labels);
    }
}

#[test]
fn strip_payload_and_without_payload_drop_traffic_and_headers() {
    let headers = slice_to_header_map(&[("authorization", "Bearer secret")]);
    let mut call = SessionCall::new(ObservedCall {
        outcome: ModelCallObservation {
            logical_call_id: None,
            selected_model: "provider-strong".into(),
            is_success: true,
            duration: Duration::from_millis(20),
            usage: Some(Usage {
                input_tokens: Some(100),
                output_tokens: Some(25),
                ..Usage::default()
            }),
        },
        request: Arc::new(text_request(Some("strong".into()), "private prompt")),
        response: Some(Arc::new(text_response(None, "private answer"))),
    });
    call.request_metadata = Some(Metadata {
        session_id: Some("s".into()),
        agent_id: Some("a".into()),
        turn_id: Some("t".into()),
        http_headers: Some(headers),
        extra_metadata: Some(BTreeMap::from([("other".into(), "secret".into())])),
        ..Metadata::default()
    });
    call.response_metadata = Some(Metadata {
        session_id: Some("s".into()),
        served_model: Some("strong".into()),
        http_headers: Some(slice_to_header_map(&[("set-cookie", "sid=1")])),
        ..Metadata::default()
    });
    call.record_sent_request(321);

    let copy = call.without_payload();
    // Original call stays intact.
    assert_eq!(call.observed.request.messages.len(), 1);
    assert!(call.observed.response.is_some());
    assert!(
        call.request_metadata
            .as_ref()
            .unwrap()
            .http_headers
            .is_some()
    );

    call.strip_payload();

    for stripped in [&copy, &call] {
        assert_eq!(
            *stripped.observed.request,
            switchyard_protocol::LlmRequest::default()
        );
        assert!(stripped.observed.response.is_none());
        assert_eq!(stripped.served_model().as_str(), "strong");
        assert_eq!(stripped.sent_prompt_bytes(), Some(321));
        assert_eq!(stripped.turn_id(), Some("t"));
        assert_eq!(
            stripped
                .observed
                .outcome
                .usage
                .as_ref()
                .and_then(|usage| usage.input_tokens),
            Some(100)
        );
        let req = stripped.request_metadata.as_ref().unwrap();
        assert_eq!(req.session_id.as_deref(), Some("s"));
        assert_eq!(req.agent_id.as_deref(), Some("a"));
        assert!(req.http_headers.is_none());
        assert_eq!(
            req.extra_metadata.as_ref().unwrap(),
            &BTreeMap::from([("kv_prompt_bytes".into(), "321".into())])
        );
        let resp = stripped.response_metadata.as_ref().unwrap();
        assert_eq!(resp.session_id.as_deref(), Some("s"));
        assert_eq!(resp.served_model, Some("strong".into()));
        assert!(resp.http_headers.is_none());
    }
}

#[test]
fn session_without_trajectory_skips_annotations_and_keeps_routing_history() {
    let mut state = SessionState::new_without_trajectory("s", vec!["strong".into()]);
    let mut call = SessionCall::new(observed("provider-strong"));
    call.request_metadata = Some(Metadata {
        session_id: Some("s".into()),
        agent_id: Some("agent".into()),
        turn_id: Some("turn-1".into()),
        ..Metadata::default()
    });
    call.response_metadata = Some(Metadata {
        served_model: Some("strong".into()),
        ..Metadata::default()
    });
    call.record_sent_request(256);

    let appended = state.append_call(call).unwrap();
    assert_eq!(appended.call_index(), Some(0));
    assert!(appended.annotations().events.is_empty());
    assert!(appended.annotations().states.is_empty());
    assert_eq!(state.last_model(Some("agent")), Some(&"strong".into()));

    let mut wrong = SessionCall::new(observed("provider-strong"));
    wrong.request_metadata = Some(Metadata {
        session_id: Some("other".into()),
        ..Metadata::default()
    });
    assert!(state.append_call(wrong).is_err());
    assert_eq!(state.calls().len(), 1);
}

#[test]
fn strip_payload_preserves_usage_and_cost_from_response_fallback() {
    let mut response = text_response(None, "private answer");
    response.usage = Usage {
        provider_cost: Some(1.25),
        input_tokens: Some(80),
        output_tokens: Some(20),
        ..Usage::default()
    };

    // Usage present only on response.
    let mut response_only = SessionCall::new(ObservedCall {
        outcome: ModelCallObservation {
            logical_call_id: None,
            selected_model: "a".into(),
            is_success: true,
            duration: Duration::from_millis(5),
            usage: None,
        },
        request: Arc::new(text_request(None, "prompt")),
        response: Some(Arc::new(response.clone())),
    });
    let copy = response_only.without_payload();
    response_only.strip_payload();
    for stripped in [&copy, &response_only] {
        assert!(stripped.observed.response.is_none());
        assert_eq!(stripped.spend().cost.unwrap().usd, 1.25);
        assert_eq!(stripped.prompt_tokens(), Some(80));
    }

    // Complete outcome token counts stay intact while provider_cost falls back to response.
    let mut split_cost = SessionCall::new(ObservedCall {
        outcome: ModelCallObservation {
            logical_call_id: None,
            selected_model: "a".into(),
            is_success: true,
            duration: Duration::from_millis(5),
            usage: Some(Usage {
                input_tokens: Some(10),
                output_tokens: Some(5),
                ..Usage::default()
            }),
        },
        request: Arc::new(text_request(None, "prompt")),
        response: Some(Arc::new(response)),
    });
    let copy = split_cost.without_payload();
    split_cost.strip_payload();
    for stripped in [&copy, &split_cost] {
        assert!(stripped.observed.response.is_none());
        assert_eq!(stripped.spend().cost.unwrap().usd, 1.25);
        assert_eq!(stripped.prompt_tokens(), Some(10));
    }
}

#[test]
fn stripping_keeps_routing_usage_separate_from_pricing_fallback() {
    let pricing = switchyard_costs::Pricing::parse(
        br#"{"prices":[{"models":["a"],"input":1.0,"output":2.0,"cache_read":0.0,"cache_write":1.0}]}"#,
    )
    .unwrap();
    let mut complete_response = text_response(None, "private answer");
    complete_response.usage = Usage {
        input_tokens: Some(100),
        output_tokens: Some(20),
        ..Usage::default()
    };
    let mut partial = Usage {
        input_tokens: Some(50),
        ..Usage::default()
    };
    partial.set_cached_input_tokens(25);
    // Both counts are present, but this catalog lacks a one-hour cache write rate.
    let hourly = Usage {
        input_tokens: Some(90),
        output_tokens: Some(20),
        cache: Some(Box::new(InputCacheUsage {
            cache_creation_input_tokens: Some(10),
            cache_creation_1h_input_tokens: Some(10),
            ..Default::default()
        })),
        ..Usage::default()
    };
    let estimated = |call: SessionCall| {
        let mut session = SessionState::new_without_trajectory("s", vec!["a".into()]);
        session.append_call(call).unwrap();
        session.spend_by_phase(Some(&pricing))
    };
    let response = Arc::new(complete_response);
    for usage in [hourly, partial] {
        let mut call = SessionCall::new(observed("a"));
        call.observed.outcome.usage = Some(usage.clone());
        call.observed.response = Some(Arc::clone(&response));
        let before = estimated(call.clone());
        assert_eq!(before[0].estimated_calls, 1);
        assert!((before[0].estimated_usd - 0.00014).abs() < 1e-12);

        let copy = call.without_payload();
        call.strip_payload();
        for mut stripped in [copy, call] {
            assert_eq!(stripped.observed.outcome.usage.as_ref(), Some(&usage));
            assert!(stripped.observed.response.is_none());
            assert_eq!(estimated(stripped.clone()), before);
            stripped.strip_payload();
            assert_eq!(estimated(stripped), before);
        }
    }
}
