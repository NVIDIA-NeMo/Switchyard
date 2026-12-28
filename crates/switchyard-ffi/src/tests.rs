// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the C bridge.

use super::*;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;

type Completion = std::result::Result<CString, CString>;

unsafe extern "C" fn complete(user_data: usize, error: *mut c_char, output: *mut c_char) {
    let sender = unsafe { &*(user_data as *const mpsc::Sender<Completion>) };
    let output = (!output.is_null()).then(|| unsafe { CString::from_raw(output) });
    let result = if error.is_null() {
        Ok(output.unwrap_or_default())
    } else {
        Err(unsafe { CString::from_raw(error) })
    };
    let _ = sender.send(result);
}

unsafe extern "C" fn complete_once(user_data: usize, error: *mut c_char, output: *mut c_char) {
    let sender = unsafe { Box::from_raw(user_data as *mut mpsc::Sender<Completion>) };
    unsafe { complete(&*sender as *const _ as usize, error, output) };
}

fn next_async(run: &SyRun, sender: &mpsc::Sender<Completion>) -> std::result::Result<(), String> {
    let sender = Box::into_raw(Box::new(sender.clone()));
    let error = unsafe { sy_run_next_async(run, Some(complete_once), sender as usize) };
    if error.is_null() {
        Ok(())
    } else {
        drop(unsafe { Box::from_raw(sender) });
        Err(error_message(error))
    }
}

fn received_step(receiver: &mpsc::Receiver<Completion>) -> Value {
    let output = receiver
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    serde_json::from_slice(output.as_bytes()).unwrap()
}

// ABI generations are independent of package releases.
#[test]
fn abi_version_identifies_v1_contract() {
    assert_eq!(sy_abi_version(), 1);
}

// These values are part of the C contract, not derived from Rust enum ordering.
#[test]
fn respond_status_values_match_c_contract() {
    let header = include_str!("../include/switchyard.h");
    assert!(header.contains("typedef uint32_t SyRespondStatus;"));
    assert_eq!(std::mem::size_of::<SyRespondStatus>(), 4);
    for (name, status, expected) in [
        ("SY_RESPOND_OK", SyRespondStatus::Ok, 0),
        (
            "SY_RESPOND_INVALID_ARGUMENT",
            SyRespondStatus::InvalidArgument,
            1,
        ),
        ("SY_RESPOND_INVALID_REPLY", SyRespondStatus::InvalidReply, 2),
        (
            "SY_RESPOND_UNKNOWN_CALL_ID",
            SyRespondStatus::UnknownCallId,
            3,
        ),
        ("SY_RESPOND_RUN_COMPLETED", SyRespondStatus::RunCompleted, 4),
        ("SY_RESPOND_RUN_CANCELLED", SyRespondStatus::RunCancelled, 5),
        ("SY_RESPOND_RUN_FAILED", SyRespondStatus::RunFailed, 6),
        ("SY_RESPOND_CALL_FAILED", SyRespondStatus::CallFailed, 7),
        ("SY_RESPOND_PANICKED", SyRespondStatus::Panicked, 8),
    ] {
        assert_eq!(status as u32, expected, "{name}");
        let declared = header.lines().find_map(|line| {
            let (constant, value) = line.trim().trim_end_matches(',').split_once('=')?;
            if constant.trim() != name {
                return None;
            }
            value.trim().parse::<u32>().ok()
        });
        assert_eq!(declared, Some(expected), "{name}");
    }
}

// A caught reply panic keeps its status and diagnostic ownership at the boundary.
#[test]
fn respond_panics_return_status_and_owned_error() {
    struct PanickingDrop;
    impl Drop for PanickingDrop {
        fn drop(&mut self) {
            if std::thread::panicking() {
                return;
            }
            panic!("test reply cleanup panic");
        }
    }
    let (run, id) = pending_advisor();
    {
        let mut reader = run.state.reader.try_lock().unwrap();
        let stream = reader.stream.take().unwrap();
        let guard = PanickingDrop;
        // Aborting must drop this guard inside the exported reply's panic boundary.
        reader.stream = Some(Box::pin(stream.inspect(move |_| {
            let _ = &guard;
        })));
    }
    let (status, error) = respond_status(&run, id, c"{\"abort\":\"stop routing\"}");
    assert_eq!(status, 8);
    assert!(!error.is_null());
    assert_eq!(
        unsafe { CStr::from_ptr(error) }.to_str().unwrap(),
        "Switchyard binding panicked"
    );
    unsafe { sy_string_free(error) };
}

// Success is NULL; errors and panics produce strings owned by the caller.
#[test]
fn ffi_call_contains_errors_and_panics() {
    assert!(ffi_call(|| Ok(())).is_null());
    for (error, expected) in [
        (ffi_call(|| Err("test error".into())), "test error"),
        (
            ffi_call(|| panic!("test panic")),
            "Switchyard binding panicked",
        ),
    ] {
        assert!(!error.is_null());
        let message = unsafe { CStr::from_ptr(error) }.to_str().unwrap();
        assert_eq!(message, expected);
        unsafe { sy_string_free(error) };
    }
}

fn check(error: *mut c_char) {
    if !error.is_null() {
        panic!("{}", unsafe { CString::from_raw(error) }.to_string_lossy());
    }
}

fn error_message(error: *mut c_char) -> String {
    assert!(!error.is_null(), "expected an error");
    unsafe { CString::from_raw(error) }.into_string().unwrap()
}

fn respond_status(run: &SyRun, id: u64, reply: &CStr) -> (u32, *mut c_char) {
    let mut status = u32::MAX;
    let error = unsafe { sy_run_respond_with_status(run, id, reply.as_ptr(), &mut status) };
    (status, error)
}

fn router(algorithm: Value) -> Box<SyRouter> {
    let config = json!({
        "algorithm": algorithm,
        "targets": {"capable": "capable", "efficient": "efficient", "judge": "judge"},
    });
    let config = CString::new(config.to_string()).unwrap();
    let mut router = std::ptr::null_mut();
    check(unsafe { sy_router_new(config.as_ptr(), &mut router) });
    assert!(!router.is_null());
    unsafe { Box::from_raw(router) }
}

fn run(router: &SyRouter, input: Value) -> Box<SyRun> {
    let input = CString::new(input.to_string()).unwrap();
    let mut run = std::ptr::null_mut();
    check(unsafe { sy_run_new(router, input.as_ptr(), &mut run) });
    assert!(!run.is_null());
    unsafe { Box::from_raw(run) }
}

fn configured_config(route_id: &str) -> Value {
    json!({"configured": {
        "toml": include_str!("../../../bindings/go/testdata/eligibility.toml"),
        "route_id": route_id,
    }})
}

fn configured_router(route_id: &str) -> Box<SyRouter> {
    let config = CString::new(configured_config(route_id).to_string()).unwrap();
    let mut router = std::ptr::null_mut();
    check(unsafe { sy_router_new(config.as_ptr(), &mut router) });
    unsafe { Box::from_raw(router) }
}

#[test]
fn configured_construction_rejects_mixed_modes_and_unknown_routes() {
    let mut mixed = configured_config("switchyard/coding");
    mixed["algorithm"] = json!({"type": "noop"});
    for (config, expected) in [
        (mixed, "raw algorithm settings"),
        (configured_config("missing"), "unknown configured route ID"),
    ] {
        let config = CString::new(config.to_string()).unwrap();
        let mut router = std::ptr::dangling_mut::<SyRouter>();
        let error = unsafe { sy_router_new(config.as_ptr(), &mut router) };
        assert!(error_message(error).contains(expected));
        assert!(router.is_null());
    }
}

#[test]
fn requirements_reject_raw_routes_and_configured_model_overrides() {
    let raw = router(json!({"type": "passthrough", "target": "capable"}));
    for labels in [json!([]), json!(["private"])] {
        let input = CString::new(
            json!({"request": {}, "models": {"any": ["capable"]}, "required_labels": labels})
                .to_string(),
        )
        .unwrap();
        let mut run = std::ptr::dangling_mut::<SyRun>();
        let error = unsafe { sy_run_new(&*raw, input.as_ptr(), &mut run) };
        assert!(error_message(error).contains("configured router"));
        assert!(run.is_null());
    }
    let router = configured_router("switchyard/coding");
    for field in ["models", "subagent_models"] {
        let mut input = json!({
            "request": {}, "required_labels": [], "metadata": {"task_id": "task"},
        });
        input[field] = json!({});
        let input = CString::new(input.to_string()).unwrap();
        let mut run = std::ptr::dangling_mut::<SyRun>();
        let error = unsafe { sy_run_new(&*router, input.as_ptr(), &mut run) };
        assert!(error_message(error).contains("host model groups"));
        assert!(run.is_null());
    }
}

#[test]
fn configured_target_models_are_owned_and_raw_routers_reject_discovery() {
    let raw = router(json!({"type": "noop"}));
    let mut output = std::ptr::dangling_mut::<c_char>();
    let error = unsafe { sy_router_target_models(&*raw, &mut output) };
    assert!(error_message(error).contains("configured router"));
    assert!(output.is_null());

    let configured = configured_router("switchyard/judged");
    check(unsafe { sy_router_target_models(&*configured, &mut output) });
    drop(configured);
    let models: Value =
        serde_json::from_slice(unsafe { CStr::from_ptr(output) }.to_bytes()).unwrap();
    unsafe { sy_string_free(output) };
    assert_eq!(
        models["private_fast"],
        json!({"client": "provider", "id": "provider/private-fast"})
    );
    assert_eq!(
        models["decision/private"],
        json!({"client": "scoring", "id": "decision/private"})
    );
}

fn next(run: &SyRun) -> Value {
    let (sender, receiver) = mpsc::channel();
    next_async(run, &sender).unwrap();
    received_step(&receiver)
}

fn translated(
    call: unsafe extern "C" fn(*const c_char, *mut *mut c_char) -> *mut c_char,
    input: Value,
) -> Value {
    let input = CString::new(input.to_string()).unwrap();
    json_output(|output| unsafe { call(input.as_ptr(), output) })
}

fn json_output(call: impl FnOnce(*mut *mut c_char) -> *mut c_char) -> Value {
    let mut output = std::ptr::null_mut();
    check(call(&mut output));
    assert!(!output.is_null());
    let result = serde_json::from_slice(unsafe { CStr::from_ptr(output) }.to_bytes());
    unsafe { sy_string_free(output) };
    result.unwrap()
}

fn advisor_router() -> Box<SyRouter> {
    router(json!({
        "type": "advisor", "executor_target": "capable", "advisor_target": "judge",
        "gate_trigger": "pattern", "gate_trigger_pattern": "NEVER",
    }))
}

fn advisor_input() -> Value {
    json!({"request": {}, "models": {"efficient": ["capable"], "judge": ["judge"]}})
}

fn pending_advisor() -> (Box<SyRun>, u64) {
    let router = advisor_router();
    let run = run(&router, advisor_input());
    let call = next(&run);
    assert_eq!(call["type"], "call_model");
    (run, call["id"].as_u64().unwrap())
}

#[test]
fn completed_runs_reject_further_reads() {
    let router = router(json!({"type": "passthrough", "target": "capable"}));
    let run = run(
        &router,
        json!({"request": {}, "models": {"any": ["capable"]}}),
    );
    unsafe { sy_router_free(Box::into_raw(router)) };
    assert_eq!(next(&run)["type"], "done");
    let (sender, receiver) = mpsc::channel();
    for _ in 0..2 {
        assert_eq!(
            next_async(&run, &sender).unwrap_err(),
            "routing already completed"
        );
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
    }
    unsafe { sy_run_free(Box::into_raw(run)) };
}

// Streamed answers still use the buffered Done contract without losing the answer.
#[test]
fn noop_outcomes_return_buffered_answers() {
    let router = router(json!({"type": "noop"}));
    for stream in [false, true] {
        let run = run(
            &router,
            json!({
                "request": {"model": "capable", "stream": stream},
                "models": {"any": ["capable"]},
            }),
        );
        let done = next(&run);
        assert_eq!(done["type"], "done");
        assert_eq!(done["selected_model_ids"], json!(["capable"]));
        assert_eq!(done["request"]["model"], "capable");
        assert_eq!(done["request"]["stream"], stream);
        assert_eq!(done["response"]["id"], "switchyard-noop");
        assert_eq!(done["response"]["model"], "capable");
        assert_eq!(done["response"]["outputs"][0]["content"][0]["text"], "OK");
    }
}

// Cancellation must interrupt response aggregation, not just waiting for a routing step.
#[test]
fn streamed_outcomes_propagate_errors_and_cancellation() {
    let router = router(json!({"type": "noop"}));
    for (cancel, expected_error, terminal_error) in [
        (false, "stream failed", "routing failed"),
        (true, "routing cancelled", "routing cancelled"),
    ] {
        let (polled, started) = mpsc::channel();
        let response = Response {
            llm_response: LlmResponse::Stream(Box::pin(futures::stream::poll_fn(move |_| {
                let _ = polled.send(());
                if cancel {
                    std::task::Poll::Pending
                } else {
                    std::task::Poll::Ready(Some(Err(switchyard_protocol::LlmClientError::General(
                        "stream failed".into(),
                    ))))
                }
            }))),
            metadata: None,
            upstream_headers: Default::default(),
        };
        let outcome = switchyard_libsy::RoutingOutcome::answered(
            "capable".into(),
            Request::default(),
            response,
        );
        let run = Box::new(SyRun::new(
            Box::pin(futures::stream::iter([Ok(Step::Done(Box::new(outcome)))])),
            Arc::clone(&router.engine),
        ));
        let (sender, receiver) = mpsc::channel();
        next_async(&run, &sender).unwrap();
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        if cancel {
            unsafe { sy_run_cancel(&*run) };
        }
        let error = receiver
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap_err();
        assert_eq!(error.to_str().unwrap(), expected_error);
        assert_eq!(next_async(&run, &sender).unwrap_err(), terminal_error);
        unsafe { sy_run_free(Box::into_raw(run)) };
    }
}

// Fallback candidates retain their request when the selected model's request was rewritten.
#[test]
fn completed_runs_preserve_fallback_requests() {
    let router = router(json!({"type": "passthrough", "target": "capable"}));
    for fallback in [
        Some(switchyard_protocol::text_request(None, "original")),
        None,
    ] {
        let expected = serde_json::to_value(&fallback).unwrap();
        let mut outcome = switchyard_libsy::RoutingOutcome::route_to(
            "capable".into(),
            vec!["efficient".into()],
            Request {
                llm_request: switchyard_protocol::text_request(None, "rewritten"),
                ..Default::default()
            },
        );
        outcome
            .candidate_requests
            .insert("efficient".into(), outcome.request.clone());
        outcome.fallback_request = fallback.map(|llm_request| Request {
            llm_request,
            ..Default::default()
        });
        let run = SyRun::new(
            Box::pin(futures::stream::iter([Ok(Step::Done(Box::new(outcome)))])),
            Arc::clone(&router.engine),
        );
        let done = next(&run);
        assert_eq!(done["selected_model_ids"], json!(["capable", "efficient"]));
        assert_eq!(
            done["request"]["messages"][0]["content"][0]["text"],
            "rewritten"
        );
        assert_eq!(done.get("fallback_request"), Some(&expected));
        assert_eq!(done["candidate_requests"]["efficient"], done["request"]);
    }
}

#[test]
fn cancellation_completes_pending_read_and_rejects_replies() {
    let (run, id) = pending_advisor();
    let (sender, receiver) = mpsc::channel();
    next_async(&run, &sender).unwrap();
    assert_eq!(
        next_async(&run, &sender).unwrap_err(),
        "routing read already in progress"
    );
    unsafe { sy_run_cancel(&*run) };
    let error = receiver
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap_err();
    assert_eq!(error.to_str().unwrap(), "routing cancelled");
    let error = unsafe { sy_run_respond(&*run, id, c"{\"response\":{}}".as_ptr()) };
    assert_eq!(error_message(error), "routing cancelled");
}

// A malformed reply must not consume its call ID.
#[test]
fn invalid_model_replies_preserve_pending_calls() {
    let (run, id) = pending_advisor();
    let (status, error) = respond_status(&run, id, c"{\"response\":{\"outputs\":\"wrong\"}}");
    assert_eq!(status, SyRespondStatus::InvalidReply as u32);
    assert!(!error_message(error).is_empty());
    let (status, error) = respond_status(&run, id, c"{\"response\":{}}");
    assert_eq!(status, SyRespondStatus::Ok as u32);
    check(error);
    let (status, error) = respond_status(&run, id, c"{\"response\":{}}");
    assert_eq!(status, SyRespondStatus::UnknownCallId as u32);
    assert_eq!(error_message(error), "unknown call ID");
    assert_eq!(next(&run)["type"], "done");
}

// Decision replies have a different schema, but the same retryable validation boundary.
#[test]
fn invalid_decision_replies_preserve_pending_calls() {
    let router = router(json!({
        "type": "llm_classifier", "classifier_target": "judge",
        "strong_target": "capable", "weak_target": "efficient", "fail_open": false,
        "decision": {"cutoff": 0.5},
    }));
    let run = run(
        &router,
        json!({
            "request": {},
            "models": {
                "any": ["capable", "efficient"], "capable": ["capable"],
                "efficient": ["efficient"], "judge": ["judge"],
            },
        }),
    );
    let call = next(&run);
    assert_eq!(call["type"], "call_decision");
    assert_eq!(call["model"], "judge");
    let id = call["id"].as_u64().unwrap();
    let (status, error) = respond_status(&run, id, c"{\"response\":{}}");
    assert_eq!(status, SyRespondStatus::InvalidReply as u32);
    assert!(!error_message(error).is_empty());
    let reply = CString::new(json!({"response": {"answers": {"route": {"value": {
        "type": "choice", "data": {"selected": "capable", "probabilities": {"capable": 0.8, "efficient": 0.2}},
    }}}}}).to_string()).unwrap();
    let (status, error) = respond_status(&run, id, &reply);
    assert_eq!(status, SyRespondStatus::Ok as u32);
    check(error);
    let done = next(&run);
    assert_eq!(done["type"], "done");
    assert_eq!(done["selected_model_ids"], json!(["capable", "efficient"]));
}

fn fail_open_judge_router(decision: bool) -> Box<SyRouter> {
    let mut algorithm = json!({
        "type": "llm_classifier", "classifier_target": "judge",
        "strong_target": "capable", "weak_target": "efficient", "fail_open": true,
    });
    if decision {
        algorithm["decision"] = json!({"cutoff": 0.5});
    } else {
        algorithm["base_threshold"] = json!(0.5);
    }
    router(algorithm)
}

fn judge_input() -> Value {
    json!({
        "request": {},
        "models": {
            "any": ["capable", "efficient"], "capable": ["capable"],
            "efficient": ["efficient"], "judge": ["judge"],
        },
    })
}

// Codes classify bridge failures without parsing diagnostics or consuming invalid replies.
#[test]
fn respond_status_classifies_validation_and_terminal_runs() {
    let (run, id) = pending_advisor();
    let handle = &*run as *const SyRun;
    for (handle, reply, expected) in [
        (
            std::ptr::null(),
            c"{}".as_ptr(),
            SyRespondStatus::InvalidArgument,
        ),
        (handle, std::ptr::null(), SyRespondStatus::InvalidArgument),
        (handle, c"{".as_ptr(), SyRespondStatus::InvalidReply),
        (handle, c"{}".as_ptr(), SyRespondStatus::InvalidReply),
    ] {
        let mut status = u32::MAX;
        let error = unsafe { sy_run_respond_with_status(handle, id, reply, &mut status) };
        assert_eq!(status, expected as u32);
        assert!(!error_message(error).is_empty());
    }
    let (status, error) = respond_status(&run, id + 1, c"{\"response\":{}}");
    assert_eq!(status, SyRespondStatus::UnknownCallId as u32);
    assert!(!error_message(error).is_empty());
    let (status, error) = respond_status(&run, id, c"{\"response\":{}}");
    assert_eq!(status, SyRespondStatus::Ok as u32);
    check(error);
    assert_eq!(next(&run)["type"], "done");
    let (status, error) = respond_status(&run, id, c"{\"response\":{}}");
    assert_eq!(status, SyRespondStatus::RunCompleted as u32);
    let legacy = unsafe { sy_run_respond(&*run, id, c"{\"response\":{}}".as_ptr()) };
    assert_eq!(error_message(error), error_message(legacy));

    let (run, id) = pending_advisor();
    unsafe { sy_run_cancel(&*run) };
    let (status, error) = respond_status(&run, id, c"{\"response\":{}}");
    assert_eq!(status, SyRespondStatus::RunCancelled as u32);
    assert!(!error_message(error).is_empty());
    let (status, error) = respond_status(&run, id, c"{");
    assert_eq!(status, SyRespondStatus::InvalidReply as u32);
    assert!(!error_message(error).is_empty());
}

// Acceptance remains separate from whether the algorithm recovers from a host failure.
#[test]
fn respond_status_preserves_error_and_abort_policy() {
    for decision in [false, true] {
        let router = fail_open_judge_router(decision);
        let recovered = run(&router, judge_input());
        let id = next(&recovered)["id"].as_u64().unwrap();
        let (status, error) = respond_status(&recovered, id, c"{\"error\":\"judge unavailable\"}");
        assert_eq!(status, SyRespondStatus::Ok as u32);
        check(error);
        assert_eq!(next(&recovered)["type"], "done");

        let aborted = run(&router, judge_input());
        let id = next(&aborted)["id"].as_u64().unwrap();
        let (status, error) = respond_status(&aborted, id, c"{\"abort\":\"budget exhausted\"}");
        assert_eq!(status, SyRespondStatus::CallFailed as u32);
        assert!(!error_message(error).is_empty());
        let (status, error) = respond_status(&aborted, id, c"{\"response\":{}}");
        assert_eq!(status, SyRespondStatus::RunFailed as u32);
        assert!(!error_message(error).is_empty());
    }
    let (run, id) = pending_advisor();
    let (status, error) = respond_status(&run, id, c"{\"error\":\"executor unavailable\"}");
    assert_eq!(status, SyRespondStatus::CallFailed as u32);
    assert!(!error_message(error).is_empty());
}

// An abort reply stops the run even when the algorithm recovers from an error reply.
#[test]
fn abort_replies_fail_runs_that_recover_from_errors() {
    for (decision, kind) in [(false, "call_model"), (true, "call_decision")] {
        let router = fail_open_judge_router(decision);
        let recovered = run(&router, judge_input());
        let call = next(&recovered);
        assert_eq!(call["type"], kind);
        let id = call["id"].as_u64().unwrap();
        check(unsafe {
            sy_run_respond(
                &*recovered,
                id,
                c"{\"error\":\"judge unavailable\"}".as_ptr(),
            )
        });
        assert_eq!(next(&recovered)["type"], "done", "{kind}");

        let aborted = run(&router, judge_input());
        let id = next(&aborted)["id"].as_u64().unwrap();
        let (sender, receiver) = mpsc::channel();
        next_async(&aborted, &sender).unwrap();
        let error =
            unsafe { sy_run_respond(&*aborted, id, c"{\"abort\":\"budget exhausted\"}".as_ptr()) };
        assert_eq!(
            error_message(error),
            "host routing failed: budget exhausted",
            "{kind}"
        );
        assert_eq!(
            receiver
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap_err()
                .to_str()
                .unwrap(),
            "routing failed"
        );
        assert_eq!(
            error_message(unsafe {
                sy_run_respond(&*aborted, id, c"{\"abort\":\"budget exhausted\"}".as_ptr())
            }),
            "routing failed"
        );
        assert_eq!(next_async(&aborted, &sender).unwrap_err(), "routing failed");
    }
}

// Translation exports return owned JSON strings that the caller releases through the ABI.
#[test]
fn translation_exports_return_owned_json() {
    let request = translated(
        sy_decode_request,
        json!({
            "format": "openai_chat",
            "body": {"model": "route", "messages": [{"role": "user", "content": "hello"}]},
        }),
    );
    assert_eq!(request["messages"][0]["content"][0]["text"], "hello");
    let encoded = translated(
        sy_encode_request,
        json!({
            "format": "openai_chat", "request": request, "model": "selected",
        }),
    );
    assert_eq!(encoded["model"], "selected");
    let response = translated(
        sy_decode_response,
        json!({
            "format": "openai_chat",
            "body": {"choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}]},
        }),
    );
    assert_eq!(response["outputs"][0]["content"][0]["text"], "hello");
    let encoded = translated(
        sy_encode_response,
        json!({"format": "anthropic_messages", "response": response}),
    );
    assert_eq!(encoded["type"], "message");
    assert_eq!(encoded["content"][0]["text"], "hello");
}

// A stream keeps its state across calls and closes the target stream on finish.
#[test]
fn stream_translation_keeps_state_until_finish() {
    let input = CString::new(r#"{"source":"openai_chat","target":"anthropic_messages"}"#).unwrap();
    let mut stream = std::ptr::null_mut();
    check(unsafe { sy_stream_new(input.as_ptr(), &mut stream) });
    let mut events = Vec::new();
    for event in [
        json!({"id": "1", "model": "m", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hel"}}]}),
        json!({"choices": [{"index": 0, "delta": {"content": "lo"}}]}),
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
    ] {
        let event = CString::new(event.to_string()).unwrap();
        events.push(json_output(|out| unsafe {
            sy_stream_translate(stream, event.as_ptr(), out)
        }));
    }
    events.push(json_output(|out| unsafe {
        sy_stream_finish(stream, 0, out)
    }));
    unsafe { sy_stream_free(stream) };

    let events: Vec<_> = events
        .iter()
        .flat_map(|batch| batch.as_array().unwrap())
        .collect();
    let types: Vec<_> = events
        .iter()
        .filter_map(|event| event["type"].as_str())
        .collect();
    assert_eq!(types.first(), Some(&"message_start"));
    assert_eq!(types.last(), Some(&"message_stop"));
    let text: String = events
        .iter()
        .filter_map(|event| event["delta"]["text"].as_str())
        .collect();
    assert_eq!(text, "hello");

    let input = CString::new(r#"{"source":"unknown","target":"openai_chat"}"#).unwrap();
    assert!(
        error_message(unsafe { sy_stream_new(input.as_ptr(), &mut stream) }).contains("unknown")
    );
    assert!(stream.is_null());
}

// Finish reports a cut-off source unless the source sent an error event or a `[DONE]`
// marker its format accepts as final.
#[test]
fn stream_finish_reports_a_cut_off_source() {
    let finish_after = |formats: &str, event: Value, saw_done: u32| {
        let input = CString::new(formats).unwrap();
        let mut stream = std::ptr::null_mut();
        check(unsafe { sy_stream_new(input.as_ptr(), &mut stream) });
        let event = CString::new(event.to_string()).unwrap();
        json_output(|out| unsafe { sy_stream_translate(stream, event.as_ptr(), out) });
        let mut output = std::ptr::null_mut();
        let error = unsafe { sy_stream_finish(stream, saw_done, &mut output) };
        unsafe { sy_stream_free(stream) };
        if error.is_null() {
            unsafe { sy_string_free(output) };
            None
        } else {
            Some(error_message(error))
        }
    };
    let chat = r#"{"source":"openai_chat","target":"anthropic_messages"}"#;
    let chat_text =
        json!({"choices": [{"index": 0, "delta": {"content": "hel"}, "finish_reason": null}]});
    assert_eq!(
        finish_after(chat, chat_text.clone(), 0).as_deref(),
        Some("openai_chat stream ended before a terminal event")
    );
    assert_eq!(finish_after(chat, chat_text.clone(), 1), None);
    assert_eq!(
        finish_after(chat, chat_text, 2).as_deref(),
        Some("saw_done must be 0 or 1")
    );

    let anthropic = r#"{"source":"anthropic_messages","target":"openai_chat"}"#;
    let failed = finish_after(
        anthropic,
        json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}),
        0,
    );
    assert_eq!(failed, None);
    // Anthropic streams end with message_stop; a `[DONE]` marker does not complete them.
    assert_eq!(
        finish_after(
            anthropic,
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hel"}}),
            1,
        )
        .as_deref(),
        Some("anthropic_messages stream ended before a terminal event")
    );
}

// Pending reads must yield the runtime worker, not consume blocking threads.
#[test]
fn pending_reads_yield_runtime_worker() {
    let thread_starts = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&thread_starts);
    let mut router = advisor_router();
    Arc::get_mut(&mut router.engine).unwrap().runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .on_thread_start(move || {
            observed.fetch_add(1, Ordering::SeqCst);
        })
        .build()
        .unwrap();
    let (sender, receiver) = mpsc::channel();
    let mut runs = Vec::new();
    for _ in 0..32 {
        let run = run(&router, advisor_input());
        next_async(&run, &sender).unwrap();
        assert_eq!(received_step(&receiver)["type"], "call_model");
        next_async(&run, &sender).unwrap();
        runs.push(run);
    }
    let (scheduled, sentinel) = mpsc::channel();
    router.engine.runtime.spawn(async move {
        let _ = scheduled.send(());
    });
    sentinel.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(thread_starts.load(Ordering::SeqCst), 1);
    drop(runs);
    for _ in 0..32 {
        let error = receiver
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap_err();
        assert_eq!(error.to_str().unwrap(), "routing cancelled");
    }
}

struct BlockedCompletion {
    sender: mpsc::Sender<Completion>,
    resume: Mutex<mpsc::Receiver<()>>,
    finished: mpsc::Sender<()>,
}

unsafe extern "C" fn complete_after_release(
    user_data: usize,
    error: *mut c_char,
    output: *mut c_char,
) {
    let state = unsafe { &*(user_data as *const BlockedCompletion) };
    unsafe { complete(&state.sender as *const _ as usize, error, output) };
    let _ = state.resume.lock().recv();
    let _ = state.finished.send(());
}

// Keep another runtime owner so runtime shutdown cannot mask an early free.
#[test]
fn free_waits_for_cancelled_callback_to_return() {
    let engine = Arc::new(Engine {
        algorithm: EngineAlgorithm::Bare(Arc::new(switchyard_libsy::Noop {})),
        runtime: tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap(),
    });
    let (sender, receiver) = mpsc::channel();
    let (resume, paused) = mpsc::channel();
    let (finished, returned) = mpsc::channel();
    let state = Box::into_raw(Box::new(BlockedCompletion {
        sender,
        resume: Mutex::new(paused),
        finished,
    }));
    let run = Box::new(SyRun::new(
        Box::pin(futures::stream::pending()),
        Arc::clone(&engine),
    ));
    check(unsafe { sy_run_next_async(&*run, Some(complete_after_release), state as usize) });
    let run = Box::into_raw(run) as usize;
    let (freed, closed) = mpsc::channel();
    let freeing = std::thread::spawn(move || {
        unsafe { sy_run_free(run as *mut SyRun) };
        let _ = freed.send(());
    });
    let cancellation = receiver.recv_timeout(Duration::from_secs(5));
    let premature_free = closed.recv_timeout(Duration::from_millis(50));
    let _ = resume.send(());
    returned.recv_timeout(Duration::from_secs(5)).unwrap();
    if premature_free.is_err() {
        closed.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    freeing.join().unwrap();
    drop(unsafe { Box::from_raw(state) });
    assert!(matches!(
        premature_free,
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    assert_eq!(
        cancellation.unwrap().unwrap_err().to_str().unwrap(),
        "routing cancelled"
    );
}

// Runs may share call IDs without sharing replies or cancellation.
#[test]
fn async_runs_complete_independently() {
    let router = advisor_router();
    let (sender, receiver) = mpsc::channel();
    let runs: Vec<_> = (0..3).map(|_| run(&router, advisor_input())).collect();
    let mut ids = Vec::new();
    for run in &runs {
        next_async(run, &sender).unwrap();
        ids.push(received_step(&receiver)["id"].as_u64().unwrap());
        next_async(run, &sender).unwrap();
    }
    for (index, text) in [(1, "second"), (0, "first")] {
        if index == 0 {
            unsafe { sy_run_cancel(&*runs[2]) };
            let error = receiver
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap_err();
            assert_eq!(error.to_str().unwrap(), "routing cancelled");
        }
        let reply = CString::new(
            json!({
                "response": switchyard_protocol::text_response(None, text),
            })
            .to_string(),
        )
        .unwrap();
        check(unsafe { sy_run_respond(&*runs[index], ids[index], reply.as_ptr()) });
        let done = received_step(&receiver);
        assert_eq!(done["type"], "done");
        assert_eq!(done["response"]["outputs"][0]["content"][0]["text"], text);
    }
}

// Host fallback attribution uses target IDs, not provider model names.
#[test]
fn advisor_attributes_host_fallback() {
    let router = advisor_router();
    for served_model in [None, Some("fallback")] {
        let input = json!({
            "request": {}, "models": {"efficient": ["capable", "fallback"], "judge": ["judge"]},
        });
        let run = run(&router, input);
        let call = next(&run);
        assert_eq!(call["models"], json!(["capable", "fallback"]));
        let mut reply = json!({
            "response": switchyard_protocol::text_response(Some("provider-model".into()), "answer"),
        });
        if let Some(model) = served_model {
            reply["served_model"] = json!(model);
        }
        let reply = CString::new(reply.to_string()).unwrap();
        check(unsafe { sy_run_respond(&*run, call["id"].as_u64().unwrap(), reply.as_ptr()) });
        let done = next(&run);
        let expected = served_model.unwrap_or("capable");
        assert_eq!(done["type"], "done");
        assert_eq!(done["selected_model_ids"], json!([expected]));
        assert_eq!(done["request"]["model"], expected);
        assert_eq!(done["response"]["model"], "provider-model");
    }
}

/// Both agents have efficient holds; finalizing one must clear the other's hold too.
#[test]
fn stage_holds_are_isolated_per_agent_and_cleared_with_the_session() {
    let router = router(json!({
        "type": "stage_router", "capable_target": "capable", "efficient_target": "efficient",
        "picker": "capable_first", "confidence_threshold": 0.0, "efficient_sticky": true,
    }));
    for (agent, is_subagent, is_final, edited, expected) in [
        ("a", true, false, false, "capable"),
        ("a", true, false, true, "efficient"),
        ("b", true, false, false, "capable"),
        ("b", true, false, true, "efficient"),
        ("root", false, false, false, "capable"),
        ("a", true, true, false, "efficient"),
        ("b", true, false, false, "capable"),
    ] {
        let request = if edited {
            json!({"messages": [
                {"role": "assistant", "content": [{
                    "type": "tool_call", "id": "edit", "name": "apply_patch", "arguments": {},
                }]},
                {"role": "tool", "content": [{
                    "type": "tool_result", "tool_call_id": "edit",
                    "content": [{"type": "text", "text": "Applied patch"}], "is_error": false,
                }]},
            ]})
        } else {
            json!({})
        };
        let input = json!({
            "request": request,
            "models": {"any": ["capable", "efficient"], "capable": ["capable"], "efficient": ["efficient"]},
            "metadata": {"session_id": "s", "agent_id": agent, "is_subagent": is_subagent,
                "session_final": is_final},
        });
        let run = run(&router, input);
        assert_eq!(next(&run)["selected_model_ids"][0], expected, "{agent}");
    }
}

// Child identity alone must not activate the delegated-work policy.
#[test]
fn delegated_work_uses_subagent_model_groups() {
    let router = router(json!({
        "type": "passthrough", "target": "capable",
        "subagents": {"type": "passthrough", "target": "efficient"},
    }));
    for (metadata, expected) in [
        (Value::Null, "capable"),
        (json!({"is_subagent": true}), "capable"),
        (
            json!({"is_subagent": true, "is_delegated_work": true}),
            "efficient",
        ),
    ] {
        let input = json!({
            "request": {}, "models": {"any": ["capable"]},
            "subagent_models": {"any": ["efficient"]}, "metadata": metadata,
        });
        let run = run(&router, input);
        assert_eq!(next(&run)["selected_model_ids"], json!([expected]));
    }
}

#[test]
fn invalid_router_input_returns_owned_errors() {
    for input in [std::ptr::null(), c"{".as_ptr()] {
        let mut router = std::ptr::dangling_mut::<SyRouter>();
        let error = unsafe { sy_router_new(input, &mut router) };
        assert!(!error.is_null());
        assert!(router.is_null());
        let message = unsafe { CStr::from_ptr(error) }.to_str().unwrap();
        assert!(!message.is_empty());
        unsafe { sy_string_free(error) };
    }
    let error = unsafe { sy_router_new(c"{".as_ptr(), std::ptr::null_mut()) };
    assert!(!error.is_null());
    unsafe { sy_string_free(error) };
}

// Unwinding panics become owned errors at the C boundary.
#[test]
fn panics_return_owned_errors() {
    let run = SyRun::new(
        Box::pin(futures::stream::poll_fn(|_| panic!("test panic"))),
        Arc::new(Engine {
            algorithm: EngineAlgorithm::Bare(Arc::new(switchyard_libsy::Noop {})),
            runtime: Runtime::new().unwrap(),
        }),
    );
    let (sender, receiver) = mpsc::channel();
    next_async(&run, &sender).unwrap();
    let error = receiver
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap_err();
    assert_eq!(error.to_str().unwrap(), "Switchyard binding panicked");
}
