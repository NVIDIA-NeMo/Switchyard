// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::Write;
use std::process::{Command, Output, Stdio};

use serde_json::{Value, json};

const PRICES: &[u8] = br#"{"a":{"input":2,"output":4,"cache_read":1,"cache_write":3,"cache_write_1h":5},"b":{"input":1,"output":1,"cache_read":1,"cache_write":1,"cache_write_1h":1},"short":{"input":1,"output":1,"cache_read":1,"cache_write":1}}"#;

fn run(input: Value, prices: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_switchyard-quote"));
    let file = prices.map(|b| {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(b).unwrap();
        f
    });
    if let Some(f) = &file {
        cmd.arg("--pricing-file").arg(f.path());
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(child.stdin.take().unwrap(), &input).unwrap();
    child.wait_with_output().unwrap()
}

fn report(input: Value, prices: Option<&[u8]>) -> Value {
    let out = run(input, prices);
    assert!(out.status.success(), "{out:?}");
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn quotes_cover_provider_charges_estimates_and_bundled_table() {
    let res = report(
        json!({"calls":[
        {"model":"a","prompt_tokens":1_000_000,"completion_tokens":250_000,"cached_tokens":300_000,"cache_creation_tokens":200_000,"cache_creation_1h_tokens":100_000,"provider_reported_usd":0},
        {"model":null,"provider_reported_usd":2.5},
        {"model":"a","prompt_tokens":0,"completion_tokens":0},
        {"model":"a","prompt_tokens":500_000,"completion_tokens":0,"cached_tokens":null},
        {"model":"missing","prompt_tokens":1_000_000,"completion_tokens":0}
    ],"alternatives":["b","short"],"next_call":null}),
        Some(PRICES),
    );
    assert_eq!(res["pricing_blake3"], blake3::hash(PRICES).to_string());
    assert_eq!(
        res["calls"][0],
        json!({"provider_reported_usd":0.0,"estimated_usd":3.1,"no_cache_usd":3.0,"input_usd":1.0,"output_usd":1.0,"cache_read_usd":0.3,"cache_write_usd":0.8,"alternatives":{"b":1.25,"short":null}})
    );
    assert_eq!(res["calls"][2]["estimated_usd"], 0.0);
    assert!(res["calls"][3]["estimated_usd"].is_null());
    assert_eq!(res["calls"][3]["no_cache_usd"], 1.0);
    assert_eq!(res["totals"]["provider_reported"]["known_usd"], 2.5);
    assert_eq!(res["totals"]["estimated"]["unknown_calls"], 3);
    assert_eq!(res["totals"]["alternatives"]["b"]["known_usd"], 2.25);
    let bundled = report(
        json!({"calls":[{"model":"claude-haiku-4-5","prompt_tokens":0,"completion_tokens":0}]}),
        None,
    );
    assert_eq!(
        bundled["pricing_blake3"],
        blake3::hash(include_bytes!("../prices.toml")).to_string()
    );
    assert_eq!(bundled["totals"]["estimated"]["total_usd"], 0.0);
}

#[test]
fn predictions_compare_shared_components_from_matching_history() {
    let mut calls: Vec<Value> = ["other","base","other","base","other","base","base","base"].iter().map(|&t| {
        let base = t == "base";
        json!({"session_id":"s","agent_id":"child","target":t,"success":true,"model":if base {"a"} else {"b"},"prompt_bytes":400,"prompt_tokens":if base {100} else {200},"cached_tokens":if base {50} else {0},"completion_tokens":base.then_some(10)})
    }).collect();
    calls.push(json!({"session_id":"other","agent_id":"child","target":"other","model":"b","success":true,"prompt_bytes":400,"prompt_tokens":1000,"completion_tokens":100}));
    calls.push(json!({"session_id":"s","agent_id":"child","target":"other","model":"b","success":false,"prompt_bytes":400,"prompt_tokens":1000,"completion_tokens":100}));
    let mut input = json!({"calls":calls,"next_call":{"session_id":"s","agent_id":"child","prompt_bytes":800,"targets":[{"target":"base","model":"a"},{"target":"other","model":"b"},{"target":"new","model":"b"}]}});
    let next = &report(input.clone(), Some(PRICES))["next_call"];
    assert_eq!(next[0]["estimated_usd"], 0.00034);
    assert!(next[1]["estimated_usd"].is_null());
    assert_eq!(next[1]["comparison"]["includes_output"], false);
    assert!((next[1]["comparison"]["delta_usd"].as_f64().unwrap() - 0.0001).abs() < 1e-12);
    assert!(next[2]["usage"].is_null());
    input["next_call"]["agent_id"] = Value::Null;
    assert!(report(input, Some(PRICES))["next_call"][0]["usage"].is_null());
}

#[test]
fn invalid_inputs_fail_with_empty_stdout() {
    for input in [
        json!([[], null, null]),
        json!({"calls":[{"prompt_tokens":-1}]}),
        json!({"calls":[{"prompt_tokens":5,"cached_tokens":4,"cache_creation_tokens":2}]}),
        json!({"calls":[{"cache_creation_tokens":1,"cache_creation_1h_tokens":2}]}),
        json!({"calls":[{"provider_reported_usd":-0.5}]}),
        json!({"calls":[{"model":" "}]}),
        json!({"calls":[{"cache_tokens":1}]}),
    ] {
        let out = run(input, Some(PRICES));
        assert!(!out.status.success() && out.stdout.is_empty());
    }
}
