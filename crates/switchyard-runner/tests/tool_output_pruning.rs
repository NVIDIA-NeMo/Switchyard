// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::error::Error;
use std::sync::{Arc, mpsc};

use serde_json::{Value, json};
use switchyard_llm_client::RunObservation;
use switchyard_protocol::{Request, WireFormat};
use switchyard_runner::{Runner, require_target_labels};
use switchyard_translation::decode_request;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn passthrough_prunes_the_wire_result_and_reuses_the_decision() -> Result<(), Box<dyn Error>>
{
    let server = MockServer::start().await;
    let endpoint = server.uri();
    let config = format!(
        r#"
schema_version = 1
[llm_clients.chat]
format = "openai_chat"
base_url = "{endpoint}/v1"
[targets.worker]
id = "worker"
llm_client = "chat"
labels = ["private", "restricted"]
[decision_clients.scorer]
format = "openai_decisions"
endpoint = "{endpoint}/v1/decisions"
api_key_env = "CARGO_PKG_NAME"
timeout_ms = 2000
[decision_targets.pruner]
id = "scorer"
decision_client = "scorer"
[decision_targets.private_pruner]
id = "approved/scorer"
decision_client = "scorer"
labels = ["private"]
[routes.coding]
id = "coding"
type = "passthrough"
target = "worker"
[[routes.coding.request_processors]]
type = "tool_output_pruning"
tool = "read_file"
decision_target = "pruner"
[routes.coding.eligibility.target_alternatives]
pruner = ["private_pruner"]
"#
    );
    let runner = Runner::from_toml(&config)?;
    let route = runner.route("coding").unwrap();
    let response = json!({"model":"approved/scorer","answers":[
        {"type":"choice","name":"best","choice":"m0","probabilities":[
           {"value":"m0","probability":1.0},{"value":"m1","probability":0.0},{"value":"none","probability":0.0}]},
        {"type":"predicate","name":"m0","probability":0.5},
        {"type":"predicate","name":"m1","probability":0.49}],
        "usage":{"input_tokens":100,"output_tokens":1,"total_tokens":101,
            "input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},
            "output_tokens_details":{"reasoning_tokens":0}}});
    Mock::given(method("POST"))
        .and(path("/v1/decisions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST")).and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id":"r","model":"worker","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
        }))).expect(6).mount(&server).await;
    let read = format!(
        "def keep():\n    return 1\n\ndef drop():\n    return '{}'\n",
        "z".repeat(550)
    );
    let focus = "Which function returns one?";
    let make_request = |focus: &str| {
        let args = json!({"path":"sample.py","context_focus_question":focus}).to_string();
        let raw = json!({"model":"coding","messages":[
            {"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"read_file","arguments":args}},
                {"id":"b","type":"function","function":{"name":"other","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"b","content":"other data"},
            {"role":"tool","tool_call_id":"a","content":read}
        ]});
        decode_request(WireFormat::OpenAiChat, &raw).map(|llm_request| Request {
            llm_request,
            ..Request::default()
        })
    };
    let (tx, rx) = mpsc::channel();
    let observer = Arc::new(move |e| {
        tx.send(e).unwrap();
    });
    let mut first_turn = json!({"model":"coding","messages":[{"role":"user","content":"Inspect sample.py"}],
        "tools":[{"type":"function","function":{"name":"read_file","parameters":{
            "type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]});
    for enabled in [false, true] {
        if enabled {
            first_turn["tools"][0]["function"]["parameters"]["properties"]["context_focus_question"] =
                json!({"type":"string"});
        }
        route
            .execute(
                Request {
                    llm_request: decode_request(WireFormat::OpenAiChat, &first_turn)?,
                    ..Request::default()
                },
                None,
            )
            .await?;
    }
    let mut restricted = Request::default();
    require_target_labels(&mut restricted, ["restricted"])?;
    let error = route
        .decide(restricted)
        .await
        .err()
        .expect("no eligible pruner");
    assert!(
        error
            .to_string()
            .contains("required processor target pruner")
    );
    let mut req = make_request(focus)?;
    require_target_labels(&mut req, ["private"])?;
    route.decide(req.clone()).await?;
    for _ in 0..2 {
        route.execute(req.clone(), Some(observer.clone())).await?;
    }
    // The mock decision endpoint now fails on a cache miss.
    route
        .execute(make_request("A different question")?, Some(observer))
        .await?;
    let events: Vec<_> = rx
        .try_iter()
        .filter_map(|e| match e {
            RunObservation::DecisionCall(c) => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(events.len(), 2);
    assert!(events[0].is_success);
    assert_eq!(events[0].usage.as_ref().unwrap().input_tokens, Some(100));
    assert!(!events[1].is_success);
    let calls = server.received_requests().await.unwrap();
    let decisions = calls
        .iter()
        .filter(|r| r.url.path() == "/v1/decisions")
        .collect::<Vec<_>>();
    assert_eq!(decisions.len(), 2);
    let decision: Value = decisions[0].body_json()?;
    assert_eq!(decision["model"], "approved/scorer");
    let prompt = decision["input"].as_str().unwrap();
    assert!(
        prompt.contains(focus)
            && prompt.contains("m0  keep  lines 1-2")
            && prompt.contains(&"z".repeat(550))
    );
    let bodies = calls
        .iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .map(|r| r.body_json::<Value>())
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(bodies[0]["messages"], first_turn["messages"]);
    assert_eq!(bodies[1]["tools"], first_turn["tools"]);
    assert_eq!(bodies[1]["messages"][0]["role"], "system");
    assert!(
        bodies[1]["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("When calling read_file")
    );
    assert_eq!(bodies[1]["messages"][1], first_turn["messages"][0]);
    for body in &bodies[2..4] {
        assert_eq!(body["model"], "worker");
        assert_eq!(body["messages"][1]["content"], "other data");
        assert_eq!(
            body["messages"][2]["content"],
            "def keep():\n    return 1\n(filtered 3 lines)\n"
        );
    }
    assert_eq!(bodies[4]["messages"][2]["content"], read);
    // Four distinct reads share one deadline even when each decision would time out later.
    Mock::given(method("POST"))
        .and(path("/v1/decisions"))
        .respond_with(ResponseTemplate::new(503).set_delay(std::time::Duration::from_millis(1250)))
        .expect(1..=2)
        .mount(&server)
        .await;
    let mut messages = Vec::new();
    for i in 0..4 {
        let id = format!("slow-{i}");
        let args =
            json!({"context_focus_question":format!("Which method returns {i}?")}).to_string();
        messages.push(json!({"role":"assistant","tool_calls":[{"id":id,"type":"function","function":{"name":"read_file","arguments":args}}]}));
        messages.push(json!({"role":"tool","tool_call_id":id,"content":read}));
    }
    let raw = json!({"model":"coding","messages":messages});
    route
        .execute(
            Request {
                llm_request: decode_request(WireFormat::OpenAiChat, &raw)?,
                ..Request::default()
            },
            None,
        )
        .await?;
    let calls = server.received_requests().await.unwrap();
    let last = calls.last().unwrap().body_json::<Value>()?;
    assert_eq!(last["messages"], raw["messages"]);
    Ok(())
}
