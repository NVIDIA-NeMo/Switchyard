// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public factory contracts for configured routes without provider clients.

use std::sync::Arc;

use futures_util::StreamExt;
use libsy::{State, Step};
use switchyard_protocol::{Category, Message, Metadata, ModelId, Request, Role, text_request};
use switchyard_runner::{AlgorithmFactory, Runner};

const MISSING_KEY: &str = "SWITCHYARD_FACTORY_TEST_KEY_THAT_IS_NOT_SET";
const DEPLOYMENT: &str = r#"
schema_version = 1
[llm_clients.answers]
format = "openai_chat"
base_url = "https://example.test/v1"
api_key_env = "SWITCHYARD_FACTORY_TEST_KEY_THAT_IS_NOT_SET"
[targets]
fast = { id = "upstream/fast", llm_client = "answers" }
capable = { id = "upstream/capable", llm_client = "answers" }
[decision_clients.judge]
format = "openai_decisions"
endpoint = "https://example.test/v1/decisions"
api_key_env = "SWITCHYARD_FACTORY_TEST_KEY_THAT_IS_NOT_SET"
timeout_ms = 2000
[decision_targets.judge]
id = "upstream/judge"
decision_client = "judge"
[routes.parent]
id = "public/main"
type = "passthrough"
target = "fast"
[routes.parent.subagents]
type = "passthrough"
target = "capable"
[routes.classifier]
id = "public/classify"
type = "llm_classifier"
classifier_target = "judge"
strong_target = "capable"
weak_target = "fast"
[routes.classifier.decision]
cutoff = 0.7
"#;

#[test]
fn full_deployment_builds_without_provider_credentials() {
    assert!(std::env::var_os(MISSING_KEY).is_none());
    let factory = AlgorithmFactory::from_toml(DEPLOYMENT).expect("deployment should parse");
    let algorithms = factory.build().expect("algorithms need no provider keys");
    assert_eq!(
        algorithms.keys().map(String::as_str).collect::<Vec<_>>(),
        ["public/classify", "public/main"]
    );
    let (algorithm, models) = &algorithms["public/classify"];
    assert_eq!(algorithm.name(), "llm_task_classifier");
    assert_eq!(
        models.models_for(&Category::Judge),
        [ModelId::from("upstream/judge")]
    );
    assert_eq!(
        models.models_for(&Category::Capable),
        [ModelId::from("capable")]
    );
    assert_eq!(
        models.models_for(&Category::Efficient),
        [ModelId::from("fast")]
    );
    assert_eq!(
        models.models_for(&Category::Any),
        [ModelId::from("fast"), ModelId::from("capable")]
    );

    for (target, provider) in [
        ("fast", "upstream/fast"),
        ("capable", "upstream/capable"),
        ("upstream/judge", "upstream/judge"),
    ] {
        assert_eq!(
            models.provider_model(&ModelId::from(target)).as_str(),
            provider
        );
    }

    let configured = factory.build_configured().expect("configured handles");
    let parent = configured["public/main"].target_models();
    assert_eq!(
        parent.keys().map(ModelId::as_str).collect::<Vec<_>>(),
        ["capable", "fast"]
    );
    assert_eq!(parent[&ModelId::from("capable")].client, "answers");
    assert_eq!(parent[&ModelId::from("capable")].id, "upstream/capable");
    let judged = configured["public/classify"].target_models();
    assert_eq!(judged[&ModelId::from("upstream/judge")].client, "judge");
    assert!(!judged.contains_key(&ModelId::from("judge")));

    let error = Runner::from_toml(DEPLOYMENT)
        .err()
        .expect("the native runner still requires configured credentials");
    assert!(error.to_string().contains(MISSING_KEY), "{error}");
}

#[tokio::test]
async fn configured_parent_and_subagent_targets_stay_separate() {
    let mut algorithms = AlgorithmFactory::from_toml(DEPLOYMENT)
        .expect("deployment should parse")
        .build()
        .expect("algorithms should build");
    let (algorithm, models) = algorithms.remove("public/main").expect("public route id");
    assert_eq!(models.models_for(&Category::Any), [ModelId::from("fast")]);
    assert_eq!(
        models.subagent_models_for(&Category::Any),
        [ModelId::from("capable")]
    );
    let models = Arc::new(models);
    for (delegated, selected) in [(false, "fast"), (true, "capable")] {
        let request = Request {
            llm_request: text_request(Some("public/main".to_string()), "hello"),
            metadata: delegated.then(|| Metadata {
                session_id: Some("task".to_string()),
                agent_id: Some("child".to_string()),
                is_subagent: true,
                is_delegated_work: true,
                ..Metadata::default()
            }),
            ..Request::default()
        };
        let outcome = libsy::drive(
            Arc::clone(&algorithm),
            request,
            Arc::clone(&models),
            |_| async { panic!("passthrough must not dispatch provider calls") },
        )
        .await
        .expect("configured route should resolve");
        assert_eq!(outcome.selected_model_ids, [ModelId::from(selected)]);
        assert!(outcome.response.is_none());
    }
}

#[test]
fn invalid_routing_configuration_is_rejected() {
    for (source, expected) in [
        (
            format!(
                "{DEPLOYMENT}\n[routes.parent.eligibility]\nrequire_explicit_requirements = true\n"
            ),
            "target eligibility requires Runner admission",
        ),
        (
            DEPLOYMENT.replacen("target = \"fast\"", "target = \"missing\"", 1),
            "unknown target missing",
        ),
        (
            DEPLOYMENT.replace("id = \"public/classify\"", "id = \"public/main\""),
            "route ids must be unique",
        ),
        (
            DEPLOYMENT.replace(
                "type = \"passthrough\"",
                "type = \"passthrough\"\nbogus = true",
            ),
            "bogus",
        ),
        (
            DEPLOYMENT.replace(
                "weak_target = \"fast\"\n",
                "weak_target = \"fast\"\nunmatched_steps = 2\n",
            ),
            "decision cannot use LLM judge settings",
        ),
    ] {
        let error = AlgorithmFactory::from_toml(&source)
            .and_then(|factory| factory.build())
            .err()
            .expect("invalid deployment should fail");
        assert!(error.to_string().contains(expected), "{error}");
    }
}

const TEAM: &str = r#"
[teams.coding]
lead = "capable"
[teams.coding.roles.review]
target = "fast"
description = "Check regressions."
when = "After implementation."
"#;

#[test]
fn team_aliases_share_the_route_catalog_without_reading_credentials() {
    let source = format!("{DEPLOYMENT}{TEAM}{}", TEAM.replace("coding", "testing"));
    let factory = AlgorithmFactory::from_toml(&source).unwrap();
    let algorithms = factory.build().unwrap();
    let routes = switchyard_runner::route_targets(&source).unwrap();
    assert_eq!(algorithms.len(), 6);
    assert_eq!(routes.len(), algorithms.len());
    assert!(algorithms.contains_key("public/main"));
    assert!(factory.team("unknown").is_none());
    for name in ["coding", "testing"] {
        let team = factory.team(name).unwrap();
        for (role, target) in [("lead", "capable"), ("review", "fast")] {
            let alias = &team[role].model;
            assert_eq!(alias, &format!("{name}.{role}"));
            assert!(algorithms.contains_key(alias));
            let route = routes.iter().find(|r| r.id.as_str() == alias).unwrap();
            assert_eq!(route.kind, "passthrough");
            assert_eq!(route.answer_targets[0].name, target);
        }
    }
    assert!(
        switchyard_runner::api_key_variables(&source)
            .unwrap()
            .contains(MISSING_KEY)
    );
}

#[tokio::test]
async fn lead_and_worker_get_independent_instances_of_a_named_route() {
    let team = TEAM
        .replace(r#"lead = "capable""#, "lead = { route = 'classifier' }")
        .replace(r#"target = "fast""#, "route = 'classifier'");
    let factory = AlgorithmFactory::from_toml(&format!("{DEPLOYMENT}{team}")).unwrap();
    let algorithms = factory.build().unwrap();
    let members = factory.team("coding").unwrap();
    for role in ["lead", "review"] {
        let alias = &members[role].model;
        assert_eq!(alias, &format!("coding.{role}"));
        let (algorithm, models) = &algorithms[alias];
        assert_eq!(algorithm.name(), "llm_task_classifier");
        assert_eq!(
            models.models_for(&Category::Judge),
            [ModelId::from("upstream/judge")]
        );
        assert!(!Arc::ptr_eq(algorithm, &algorithms["public/classify"].0));
    }
    assert!(!Arc::ptr_eq(
        &algorithms["coding.lead"].0,
        &algorithms["coding.review"].0
    ));

    let handles = factory.build_configured().unwrap();
    for (alias, context) in [
        ("public/classify", None),
        ("coding.lead", Some("Team role coding.lead")),
        (
            "coding.review",
            Some(
                "Team role coding.review\nCheck regressions.\n\nDelegation guidance\nAfter implementation.",
            ),
        ),
    ] {
        let request = Request {
            llm_request: text_request(None, "Inspect the patch"),
            ..Request::default()
        };
        let mut stream = handles[alias]
            .run_stream(request, State::default())
            .unwrap();
        let Step::CallDecision(call) = stream.next().await.unwrap().unwrap() else {
            panic!("expected a decision for {alias}");
        };
        let mut expected = vec![Message::text(Role::User, "Inspect the patch")];
        if let Some(text) = context {
            expected.insert(0, Message::text(Role::Developer, text));
        }
        assert_eq!(call.request.input, serde_json::json!(expected));
    }
}

#[test]
fn malformed_teams_and_alias_collisions_fail_at_load_time() {
    for invalid in [
        TEAM.replace("coding", "bad-name"),
        TEAM.replace("roles.review", "roles.lead"),
        TEAM.replace("roles.review", "roles.\"two.parts\""),
        TEAM.replace("capable", "missing"),
        TEAM.replace(r#"lead = "capable""#, "lead = { route = 'missing' }"),
        TEAM.replace(
            r#"lead = "capable""#,
            "lead = { route = 'classifier', target = 'fast' }",
        ),
        TEAM.replace("fast", "missing"),
        TEAM.replace("After implementation.", " "),
        TEAM.replace("description", "instructions"),
        TEAM.replace("target", "route"),
        TEAM.replace(r#"target = "fast""#, ""),
        TEAM.replace(r#"target = "fast""#, r#"route = "coding.lead""#),
        format!("{TEAM}\nroute = 'classifier'"),
        format!("{TEAM}\n[routes.\"coding.review\"]\nid = 'other'\ntype = 'noop'"),
        format!("{TEAM}\n[routes.other]\nid = 'coding.lead'\ntype = 'noop'"),
    ] {
        let source = format!("{DEPLOYMENT}{invalid}");
        assert!(AlgorithmFactory::from_toml(&source).is_err(), "{invalid}");
    }
}
