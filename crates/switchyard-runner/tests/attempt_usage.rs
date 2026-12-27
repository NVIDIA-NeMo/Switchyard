// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::json;
use switchyard_observability::{RequestAccounting, RunObservation};
use switchyard_protocol::{
    AttemptOutcome, CallPurpose, Request, RequestUsageContext, text_request,
};
use switchyard_runner::Runner;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_partial_json, method, path},
};

fn usage_ctx(sink: &Arc<Mutex<Vec<switchyard_protocol::AttemptUsage>>>) -> RequestUsageContext {
    let sink = Arc::clone(sink);
    RequestUsageContext::new(Arc::new(move |r| sink.lock().push(r)))
}

#[tokio::test]
async fn shared_route_isolates_concurrent_observers() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/chat/completions")).respond_with(
        ResponseTemplate::new(200).set_body_json(json!({
            "model": "provider/model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        })),
    ).expect(3).mount(&server).await;
    let runner = Runner::from_toml(&format!(
        "schema_version = 1\n[llm_clients.local]\nformat = 'openai_chat'\nbase_url = '{}/v1'\nmax_retries = 0\n\
         [targets.fast]\nid = 'provider/model'\nllm_client = 'local'\n\
         [routes.default]\nid = 'route'\ntype = 'passthrough'\ntarget = 'fast'\n",
        server.uri()
    ))?;
    let route = runner.route("route").ok_or("missing route")?;
    let (left, right, calls, obs) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let (l_ctx, r_ctx) = (usage_ctx(&left), usage_ctx(&right));
    let (l_id, r_id, c_sink, o_sink) = (
        l_ctx.request_id.clone(),
        r_ctx.request_id.clone(),
        Arc::clone(&calls),
        Arc::clone(&obs),
    );
    let (l_res, r_res) = tokio::join!(
        route.execute_with_session_observer(
            Request::default(),
            RequestAccounting {
                run: Some(Arc::new(move |e| o_sink.lock().push(e))),
                attempts: Some(l_ctx)
            },
            Some(Arc::new(move |c| c_sink.lock().push(c))),
        ),
        route.execute(
            Request::default(),
            RequestAccounting {
                run: None,
                attempts: Some(r_ctx)
            }
        ),
    );
    l_res?;
    r_res?;
    route.execute(Request::default(), None).await?;
    let usage = route.usage_stats().snapshot().ok_or("missing counters")?;
    assert_eq!(
        (
            usage.total.attempts,
            usage.models["provider/model"].output.known
        ),
        (1, 2)
    );
    assert_ne!(l_id, r_id);
    let answer_id = obs.lock().iter().find_map(|e| match e {
        RunObservation::AnswerCall(c) => c.logical_call_id.clone(),
        _ => None,
    });
    assert_eq!(
        answer_id.as_deref(),
        Some(left.lock()[0].logical_call_id.as_str())
    );
    assert_eq!(calls.lock()[0].observed.outcome.logical_call_id, answer_id);
    for (records, id) in [(&left, &l_id), (&right, &r_id)] {
        let r = &records.lock();
        assert_eq!(r.len(), 1);
        assert_eq!(
            (
                &r[0].request_id,
                r[0].target.as_ref().map(|t| t.as_str()),
                r[0].provider_model.as_str()
            ),
            (id, Some("fast"), "provider/model")
        );
        assert_eq!(
            (r[0].purpose, r[0].outcome, r[0].usage_final),
            (CallPurpose::Answer, AttemptOutcome::Success, true)
        );
    }
    Ok(())
}

#[tokio::test]
async fn reports_unique_decision_aliases_and_omits_shared_keys()
-> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/systemone")).and(body_partial_json(json!({"model": "provider-judge"}))).respond_with(
        ResponseTemplate::new(200).set_body_json(json!({
            "model": "provider-judge",
            "answers": {"route": {"type": "choice", "choice": "efficient", "probabilities": {"capable": 0.1, "efficient": 0.9}}},
            "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}
        })),
    ).mount(&server).await;
    let runner = Runner::from_toml(&format!(
        "schema_version = 1\n[llm_clients.answers]\nformat = 'openai_chat'\nbase_url = '{u}/v1'\n\
         [targets]\nstrong = {{ id = 'strong/model', llm_client = 'answers' }}\nweak = {{ id = 'weak/model', llm_client = 'answers' }}\n\
         [decision_clients.judge]\nformat = 'system_one'\nendpoint = '{u}/v1/systemone'\napi_key_env = 'PATH'\ntimeout_ms = 2000\n\
         [decision_targets]\nprimary = {{ id = 'provider-judge', decision_client = 'judge' }}\nsecondary = {{ id = 'provider-judge', decision_client = 'judge' }}\n\
         [routes.unique]\nid = 'unique'\ntype = 'llm_classifier'\nclassifier_target = 'primary'\nstrong_target = 'strong'\nweak_target = 'weak'\nfail_open = false\ndecision = {{ cutoff = 0.4 }}\n\
         [routes.shared]\nid = 'shared'\ntype = 'composite'\nclassifier = {{ target = 'primary', classify_trigger = 'user_turn', decision = {{ cutoff = 0.4 }} }}\nstage = {{ capable_target = 'strong', efficient_target = 'weak', confidence_threshold = 0.5 }}\nefficient = {{ classifier = {{ target = 'secondary', decision = {{ cutoff = 0.4 }} }} }}\n",
        u = server.uri()
    ))?;
    for (route_id, expected) in [("unique", Some("primary")), ("shared", None)] {
        let records = Arc::new(Mutex::new(Vec::new()));
        runner
            .route(route_id)
            .ok_or("missing route")?
            .decide_with_observer(
                Request {
                    llm_request: text_request(None, "Route"),
                    ..Request::default()
                },
                RequestAccounting {
                    run: None,
                    attempts: Some(usage_ctx(&records)),
                },
            )
            .await?;
        let records = records.lock();
        assert!(!records.is_empty());
        assert!(records.iter().all(|r| r.purpose == CallPurpose::Decision
            && r.outcome == AttemptOutcome::Success
            && r.target.as_ref().map(|t| t.as_str()) == expected
            && r.provider_model.as_str() == "provider-judge"));
    }
    Ok(())
}
