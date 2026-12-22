// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::Write;
use std::process::{Command, Output, Stdio};

use serde_json::{Value, json};

const PRICES: &[u8] = br#"{
    "a": {"input":2,"output":4,"cache_read":1,"cache_write":3,"cache_write_1h":5},
    "b": {"input":1,"output":1,"cache_read":1,"cache_write":1,"cache_write_1h":1},
    "short": {"input":1,"output":1,"cache_read":1,"cache_write":1}
}"#;

fn run(input: Value, prices: Option<&[u8]>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_switchyard-quote"));
    let file = prices.map(|bytes| {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(bytes).unwrap();
        file
    });
    if let Some(file) = &file {
        command.arg("--pricing-file").arg(file.path());
    }
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(child.stdin.take().unwrap(), &input).unwrap();
    child.wait_with_output().unwrap()
}

fn report(input: Value, prices: Option<&[u8]>) -> Value {
    let output = run(input, prices);
    assert!(output.status.success(), "{output:?}");
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn provider_charges_and_estimates_have_independent_coverage() {
    let input = json!({
        "calls": [
            {"model":"a", "prompt_tokens":1_000_000, "completion_tokens":250_000,
             "cached_tokens":300_000, "cache_creation_tokens":200_000,
             "cache_creation_1h_tokens":100_000, "provider_reported_usd":0},
            {"model":null, "provider_reported_usd":2.5},
            {"model":"a", "prompt_tokens":0, "completion_tokens":0},
            {"model":"a", "prompt_tokens":500_000, "completion_tokens":0, "cached_tokens":null},
            {"model":"missing", "prompt_tokens":1_000_000, "completion_tokens":0},
            {"model":"a", "prompt_tokens":1_000_000}
        ],
        "alternatives":["b", "short"], "next_call":null
    });
    let result = report(input, Some(PRICES));
    assert_eq!(result["pricing_blake3"], blake3::hash(PRICES).to_string());
    let calls = &result["calls"];
    assert_eq!(
        calls[0],
        json!({
            "provider_reported_usd":0.0, "estimated_usd":3.1, "no_cache_usd":3.0,
            "input_usd":1.0, "output_usd":1.0, "cache_read_usd":0.3, "cache_write_usd":0.8,
            "alternatives":{"b":1.25, "short":null}
        })
    );
    assert_eq!(calls[2]["estimated_usd"], 0.0);
    assert!(calls[3]["estimated_usd"].is_null());
    assert_eq!(calls[3]["no_cache_usd"], 1.0);
    assert!(calls[4]["estimated_usd"].is_null());
    assert_eq!(calls[4]["alternatives"]["b"], 1.0);
    assert!(calls[5]["no_cache_usd"].is_null());
    let totals = &result["totals"];
    assert_eq!(totals["provider_reported"]["known_usd"], 2.5);
    assert_eq!(totals["provider_reported"]["provider_reported_calls"], 2);
    assert_eq!(totals["estimated"]["known_usd"], 3.1);
    assert_eq!(totals["estimated"]["unknown_calls"], 4);
    assert!(totals["estimated"]["total_usd"].is_null());
    assert_eq!(totals["no_cache"]["known_usd"], 4.0);
    assert_eq!(totals["alternatives"]["b"]["known_usd"], 2.25);
    assert_eq!(result["next_call"], json!([]));
}

#[test]
fn bundled_quotes_identify_the_table_and_distinguish_known_zero_from_unknown() {
    let result = report(
        json!({"calls":[{"model":"claude-haiku-4-5", "prompt_tokens":0, "completion_tokens":0}]}),
        None,
    );
    assert_eq!(
        result["pricing_blake3"],
        blake3::hash(include_bytes!("../prices.toml")).to_string()
    );
    assert_eq!(result["totals"]["estimated"]["total_usd"], 0.0);
    assert!(result["totals"]["provider_reported"]["total_usd"].is_null());
}

#[test]
fn predictions_compare_the_same_components_and_use_only_matching_history() {
    let mut calls = Vec::new();
    for target in [
        "other", "base", "other", "base", "other", "base", "base", "base",
    ] {
        let base = target == "base";
        calls.push(json!({
            "session_id":"s", "agent_id":"child", "target":target, "success":true,
            "model":if base { "a" } else { "b" }, "prompt_bytes":400,
            "prompt_tokens":if base {100} else {200}, "cached_tokens":if base {50} else {0},
            "completion_tokens":base.then_some(10)
        }));
    }
    for (session, success) in [("another", true), ("s", false)] {
        calls.push(json!({
            "session_id":session, "agent_id":"child", "target":"other", "model":"b",
            "success":success, "prompt_bytes":400, "prompt_tokens":1000, "completion_tokens":100
        }));
    }
    let mut input = json!({"calls":calls, "next_call":{
        "session_id":"s", "agent_id":"child", "prompt_bytes":800,
        "targets":[{"target":"base", "model":"a"}, {"target":"other", "model":"b"},
                   {"target":"new", "model":"b"}]
    }});
    let result = report(input.clone(), Some(PRICES));
    let next = &result["next_call"];
    assert_eq!(next[0]["estimated_usd"], 0.00034);
    assert_eq!(next[0]["usage"]["reuse_samples"], 2);
    assert_eq!(next[1]["usage"]["input"], 400);
    assert_eq!(next[1]["usage"]["size_samples"], 3);
    assert!(next[1]["estimated_usd"].is_null());
    let comparison = &next[1]["comparison"];
    assert_eq!(comparison["includes_output"], false);
    assert_eq!(comparison["baseline_usd"], 0.0003);
    assert_eq!(comparison["candidate_usd"], 0.0004);
    assert!((comparison["delta_usd"].as_f64().unwrap() - 0.0001).abs() < 1e-12);
    assert!(next[2]["usage"].is_null());
    input["next_call"]["agent_id"] = Value::Null;
    assert!(report(input, Some(PRICES))["next_call"][0]["usage"].is_null());
}

#[test]
fn invalid_records_fail_before_the_command_writes_any_quotes() {
    let positional = run(json!([[], null, null]), Some(PRICES));
    assert!(!positional.status.success());
    assert!(positional.stdout.is_empty());
    for bad in [
        json!({"prompt_tokens":-1}),
        json!({"prompt_tokens":5,"cached_tokens":4,"cache_creation_tokens":2}),
        json!({"cached_tokens":u64::MAX,"cache_creation_tokens":1}),
        json!({"cache_creation_tokens":1,"cache_creation_1h_tokens":2}),
        json!({"cache_creation_tokens":null,"cache_creation_1h_tokens":2,"prompt_tokens":1}),
        json!({"provider_reported_usd":-0.5}),
        json!({"model":" "}),
        json!({"cache_tokens":1}),
    ] {
        let output = run(json!({"calls":[{"model":"a"}, bad]}), Some(PRICES));
        assert!(!output.status.success(), "{bad}");
        assert!(output.stdout.is_empty());
        assert!(!output.stderr.is_empty());
    }
}
