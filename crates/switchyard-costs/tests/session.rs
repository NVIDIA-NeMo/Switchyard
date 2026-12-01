// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::json;
use std::{collections::BTreeMap, time::Duration};
use switchyard_costs::session::{
    CallDeploymentMetrics, CostSource, Harness, HarnessCapabilities, Metadata, Model,
    ModelCallObservation, ModelCapabilities, ModelInfraSignals, PoolLoad, RecordedCost, Request,
    Response, SessionCall, SessionCallCostExt, SessionCostExt, SessionState, ToolCall, Usage,
    capture_ir_snapshot,
};
use switchyard_protocol::{LlmResponse, slice_to_header_map, text_request, text_response};

fn observed(model: &str) -> ModelCallObservation {
    ModelCallObservation {
        selected_model: model.into(),
        is_success: true,
        duration: Duration::from_millis(12),
        usage: Some(Usage {
            input_tokens: Some(10),
            ..Usage::default()
        }),
    }
}

fn arrival_ir(after_model_call_index: usize) -> serde_json::Value {
    json!({
        "after_model_call_index": after_model_call_index,
        "artifact_state": {
            "coverage": "trace_observed", "filesystem_reconstructed": false,
            "observed_targets": [], "verification_history": [], "changes": [],
            "diff_observations": [], "edit_requests": [], "representation": "observed"
        },
        "execution_state": {
            "issued_tool_calls": [], "result_updates": [], "latest_result_state": null,
            "pending_tool_calls": [], "has_new_result": false
        }
    })
}

#[test]
fn each_external_call_appends_once_even_when_header_ids_repeat() {
    let model = Model {
        id: "a".into(),
        capabilities: ModelCapabilities {
            model_family: Some("Llama".into()),
            context_window: Some(32000),
            parameter_count: Some(70_000_000_000),
        },
    };
    let harness = Harness {
        id: "pi".into(),
        capabilities: HarnessCapabilities {
            version: Some("1.2".into()),
            tools: Some(vec!["shell".into()]),
        },
    };
    let pool = vec![model, "b".into()];
    let mut state = SessionState::new("s", pool.clone(), harness.clone());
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
    let mut ir = arrival_ir(1);
    ir["execution_state"]["pending_tool_calls"] = json!([{"tool_call_id": "t1",
        "owner_model_call_index": 1, "operations": []}]);
    let mut first_call = SessionCall::new(observed("a"));
    assert_eq!(first_call.call_index(), None);
    first_call.request_metadata = request.metadata.clone();
    first_call.response_metadata = response.metadata;
    first_call.trajectory_ir = Some(capture_ir_snapshot(&request.llm_request, |messages| {
        assert_eq!(messages, request.llm_request.messages);
        serde_json::from_value(ir.clone()).unwrap()
    }));
    let first_call = state.append_call(first_call).unwrap();
    assert_eq!(first_call.call_index(), Some(0));
    assert_eq!(
        first_call.response_metadata.as_ref().unwrap().served_model,
        Some("served-a".into())
    );
    assert_eq!(state.snapshot(0..=0).unwrap().len(), 1);

    let mut outcome = observed("b");
    outcome.is_success = false;
    let mut next_call = SessionCall::new(outcome);
    next_call.request_metadata = request.metadata;
    next_call.trajectory_ir = Some(capture_ir_snapshot(&request.llm_request, |_| {
        let mut ir = arrival_ir(2);
        ir["execution_state"]["result_updates"] =
            json!([{"tool_call_id": "t1", "owner_model_call_index": 1}]);
        ir["execution_state"]["has_new_result"] = json!(true);
        serde_json::from_value(ir).unwrap()
    }));
    let second = state.append_call(next_call).unwrap();
    assert_eq!(second.call_index(), Some(1));
    assert!(second.response_metadata.is_none());
    let third = state.append_call(SessionCall::new(observed("a"))).unwrap();
    assert_eq!(third.call_index(), Some(2));
    assert_eq!(state.last_call_index(), Some(2));
    assert_eq!(state.model_pool, pool);
    assert_eq!(state.harness, harness);
    let calls = state.snapshot(0..=1).unwrap();
    assert_eq!(calls.len(), 2);
    let first = &calls[0];
    let second = &calls[1];
    assert_eq!(serde_json::to_value(&first.trajectory_ir).unwrap(), ir);
    let snapshot = second.trajectory_ir.as_ref().unwrap();
    assert_eq!(snapshot.after_model_call_index, 2);
    let execution = &snapshot.execution_state;
    assert!(execution.pending_tool_calls.is_empty());
    assert_eq!(execution.result_updates[0]["tool_call_id"], "t1");
    assert_eq!(second.outcome.selected_model, "b");
    assert_eq!(
        second.outcome.usage.as_ref().unwrap().input_tokens,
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
    let mut state = SessionState::new("one", vec!["m".into()], "custom");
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
    let mut state = SessionState::new("s", vec!["a".into()], "pi");
    let tool = ToolCall {
        id: "t1".into(),
        name: "read".into(),
        arguments: json!({"path": "lib.rs"}),
    };
    let mut outcome = observed("a");
    outcome.usage.as_mut().unwrap().provider_cost = Some(0.0);
    let mut call = SessionCall::new(outcome);
    call.response_tool_calls = Some(vec![tool.clone()]);
    call.deployment_metrics = Some(CallDeploymentMetrics {
        scheduler: Some(ModelInfraSignals {
            local_inflight: 2,
            load: Some(PoolLoad {
                sampled_at: std::time::Instant::now(),
                min_waiting: 0,
                max_waiting: 4,
                running: 2,
            }),
        }),
        gpu_utilization: Some(0.0),
        kv_cache_utilization: Some(0.75),
    });
    state.append_call(call).unwrap();
    state.append_call(SessionCall::new(observed("a"))).unwrap();
    let call = &state.snapshot(0..=0).unwrap()[0];
    assert_eq!(call.call_index(), Some(0));
    assert_eq!(call.outcome.duration, Duration::from_millis(12));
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
    assert_eq!(call.response_tool_calls.as_deref(), Some([tool].as_slice()));
    let deployment = call.deployment_metrics.as_ref().unwrap();
    let scheduler = deployment.scheduler.as_ref().unwrap();
    assert_eq!(scheduler.load.as_ref().unwrap().max_waiting, 4);
    assert_eq!(deployment.gpu_utilization, Some(0.0));
    assert_eq!(deployment.kv_cache_utilization, Some(0.75));
    let latest = &state.calls()[1];
    assert_eq!(latest.call_index(), Some(1));
    assert!(latest.response_tool_calls.is_none());
    assert!(latest.deployment_metrics.is_none());
    assert!(latest.spend().cost.is_none());
}

#[test]
fn prediction_schema_reserves_binary_labels_for_both_horizons() {
    use switchyard_costs::session::{
        CostPrediction,
        PredictionHorizon::{EndOfTask, NextCall},
    };

    let mut state = SessionState::new("s", vec!["a".into()], "pi");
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
fn phase_snapshots_group_only_rows_in_the_requested_history() {
    let mut state = SessionState::new("s", vec!["a".into()], "pi");
    for labels in [
        json!({"phase":"edit","stage":"other"}),
        json!({}),
        json!({"stage":"edit"}),
        json!({}),
    ] {
        let mut call = SessionCall::new(observed("a"));
        call.request_metadata = Some(Metadata {
            extra_metadata: Some(serde_json::from_value(labels).unwrap()),
            ..Metadata::default()
        });
        state.append_call(call).unwrap();
    }
    let phases = state.snapshot_by_phase(0..=2).unwrap();
    let edits = &phases[&Some("edit")];
    assert_eq!(
        (edits.len(), edits[0].call_index(), edits[1].call_index()),
        (2, Some(0), Some(2))
    );
    assert_eq!(phases[&None][0].call_index(), Some(1));
    assert_eq!(state.snapshot_by_phase(0..=3).unwrap()[&None].len(), 2);
    assert!(state.snapshot_by_phase(0..=4).is_none());
}
