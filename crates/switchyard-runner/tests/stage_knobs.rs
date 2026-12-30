// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stage fallback-judge knobs that cannot take effect are rejected at load.

use switchyard_runner::Runner;

const CONFIG: &str = r#"
schema_version = 1
[llm_clients.local]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
[targets.fast]
id = "fast-model"
llm_client = "local"
[targets.strong]
id = "strong-model"
llm_client = "local"
[targets.judge]
id = "judge-model"
llm_client = "local"
[routes.stage]
id = "stage"
type = "stage_router"
capable_target = "strong"
efficient_target = "fast"
picker = "efficient_first"
confidence_threshold = 0.5
"#;

const CLASSIFIER: &str = "[routes.stage.classifier]\ntarget = \"judge\"\nbase_threshold = 0.5\n";

fn load_error(config: &str) -> String {
    match Runner::from_toml(config) {
        Ok(_) => panic!("expected a load error for:\n{config}"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn accepts_the_default_classifier_trigger() {
    assert!(Runner::from_toml(&format!("{CONFIG}{CLASSIFIER}")).is_ok());
    let explicit = format!("{CONFIG}{CLASSIFIER}classify_trigger = \"every_request\"\n");
    assert!(Runner::from_toml(&explicit).is_ok());
}

#[test]
fn rejects_classifier_knobs_that_have_no_effect() {
    for setting in [
        "classify_trigger = \"user_turn\"",
        "classify_trigger = \"new_session\"",
        "message_hash_fallback = true",
    ] {
        let error = load_error(&format!("{CONFIG}{CLASSIFIER}{setting}\n"));
        assert!(
            error.contains("have no effect on the stage fallback judge"),
            "{setting}: {error}"
        );
    }
}

const FOUR_TARGET_BASE: &str = r#"
schema_version = 1
[llm_clients.local]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
[targets.small]
id = "small-model"
llm_client = "local"
[targets.medium_a]
id = "medium-a-model"
llm_client = "local"
[targets.medium_b]
id = "medium-b-model"
llm_client = "local"
[targets.large]
id = "large-model"
llm_client = "local"
[targets.judge]
id = "judge-model"
llm_client = "local"
[routes.stage]
id = "stage"
type = "stage_router"
capable_target = "large"
efficient_target = "small"
picker = "efficient_first"
confidence_threshold = 0.5
"#;

#[test]
fn accepts_valid_two_and_four_target_pools() {
    let two = format!("{CONFIG}[routes.stage.pool]\ntargets = [\"fast\", \"strong\"]\n");
    assert!(Runner::from_toml(&two).is_ok());

    let four_even = format!(
        "{FOUR_TARGET_BASE}[routes.stage.pool]\ntargets = [\"small\", \"medium_a\", \"medium_b\", \"large\"]\n"
    );
    assert!(Runner::from_toml(&four_even).is_ok());

    let four_explicit = format!(
        "{FOUR_TARGET_BASE}[routes.stage.pool]\ntargets = [\"small\", \"medium_a\", \"medium_b\", \"large\"]\npositions = [0.0, 0.2, 0.8, 1.0]\n"
    );
    assert!(Runner::from_toml(&four_explicit).is_ok());

    let four_with_judge = format!("{four_explicit}[routes.stage.classifier]\ntarget = \"judge\"\n");
    assert!(Runner::from_toml(&four_with_judge).is_ok());
}

#[test]
fn rejects_invalid_stage_pools() {
    let cases = [
        // count mismatch
        "targets = [\"small\", \"medium_a\", \"large\"]\npositions = [0.0, 1.0]\n",
        // wrong endpoints
        "targets = [\"medium_a\", \"medium_b\", \"large\"]\n",
        "targets = [\"small\", \"medium_a\", \"medium_b\"]\n",
        // missing target
        "targets = [\"small\", \"missing\", \"large\"]\n",
        // fewer than two targets (empty)
        "targets = []\n",
    ];
    for pool in cases {
        let config = format!("{FOUR_TARGET_BASE}[routes.stage.pool]\n{pool}");
        assert!(
            Runner::from_toml(&config).is_err(),
            "expected error for pool:\n{pool}"
        );
    }

    let duplicate = format!(
        "{FOUR_TARGET_BASE}[routes.stage.pool]\ntargets = [\"small\", \"medium_a\", \"medium_a\", \"large\"]\n"
    );
    let duplicate_err = load_error(&duplicate);
    assert!(duplicate_err.contains("medium_a"), "{duplicate_err}");

    let shared_provider_id = r#"
schema_version = 1
[llm_clients.local]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
[targets.low_effort]
id = "shared-model"
llm_client = "local"
reasoning_effort = "low"
[targets.high_effort]
id = "shared-model"
llm_client = "local"
reasoning_effort = "high"
[routes.stage]
id = "stage"
type = "stage_router"
capable_target = "high_effort"
efficient_target = "low_effort"
picker = "efficient_first"
confidence_threshold = 0.5
[routes.stage.pool]
targets = ["low_effort", "high_effort"]
"#;
    assert!(Runner::from_toml(shared_provider_id).is_ok());
}

#[test]
fn rejects_invalid_n_target_stage_classifier_settings() {
    let base = format!(
        "{FOUR_TARGET_BASE}[routes.stage.pool]\ntargets = [\"small\", \"medium_a\", \"medium_b\", \"large\"]\n[routes.stage.classifier]\ntarget = \"judge\"\n"
    );
    for setting in [
        "base_threshold = 0.5",
        "prompt = \"   \"",
        "response_format_type = \"json_object\"",
    ] {
        let config = format!("{base}{setting}\n");
        assert!(
            Runner::from_toml(&config).is_err(),
            "expected error for classifier setting: {setting}"
        );
    }

    let missing_judge = format!(
        "{FOUR_TARGET_BASE}[routes.stage.pool]\ntargets = [\"small\", \"medium_a\", \"medium_b\", \"large\"]\n[routes.stage.classifier]\ntarget = \"missing_judge\"\n"
    );
    assert!(Runner::from_toml(&missing_judge).is_err());
}

#[test]
fn composite_stage_pool_loads_and_rejects_profile_target_overrides() {
    let base = r#"
schema_version = 1
[llm_clients.local]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
[targets.small]
id = "small-model"
llm_client = "local"
[targets.medium]
id = "medium-model"
llm_client = "local"
[targets.large]
id = "large-model"
llm_client = "local"
[targets.judge]
id = "judge-model"
llm_client = "local"
[routes.comp]
id = "comp"
type = "composite"
[routes.comp.classifier]
target = "judge"
base_threshold = 0.5
classify_trigger = "user_turn"
[routes.comp.stage]
capable_target = "large"
efficient_target = "small"
[routes.comp.stage.pool]
targets = ["small", "medium", "large"]
"#;
    assert!(Runner::from_toml(base).is_ok());

    for override_block in [
        "[routes.comp.capable]\ncapable_target = \"large\"\n",
        "[routes.comp.efficient]\nefficient_target = \"small\"\n",
    ] {
        let error = load_error(&format!("{base}{override_block}"));
        assert!(
            error.contains("stage.pool cannot be combined with profile"),
            "{override_block}: {error}"
        );
    }

    let duplicate = base.replace(
        "targets = [\"small\", \"medium\", \"large\"]",
        "targets = [\"small\", \"medium\", \"medium\", \"large\"]",
    );
    let duplicate_err = load_error(&duplicate);
    assert!(duplicate_err.contains("medium"), "{duplicate_err}");
}
