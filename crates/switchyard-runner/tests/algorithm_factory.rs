// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests AlgorithmFactory route building without provider credentials.

use std::sync::Arc;

use switchyard_protocol::{Category, Metadata, ModelId, Request, text_request};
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
    let factory = AlgorithmFactory::from_toml(DEPLOYMENT).unwrap();
    let algorithms = factory.build().unwrap();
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
    let configured = factory.build_configured().unwrap();
    let parent = configured["public/main"].target_models();
    assert_eq!(
        parent.keys().map(ModelId::as_str).collect::<Vec<_>>(),
        ["capable", "fast"]
    );
    assert_eq!(
        (
            parent[&ModelId::from("capable")].client.as_str(),
            parent[&ModelId::from("capable")].id.as_str()
        ),
        ("answers", "upstream/capable")
    );
    let judged = configured["public/classify"].target_models();
    assert_eq!(judged[&ModelId::from("upstream/judge")].client, "judge");
    assert!(!judged.contains_key(&ModelId::from("judge")));
    let err = Runner::from_toml(DEPLOYMENT)
        .err()
        .expect("native runner needs credentials");
    assert!(err.to_string().contains(MISSING_KEY), "{err}");
}

#[tokio::test]
async fn configured_parent_and_subagent_targets_stay_separate() {
    let (algorithm, models) = AlgorithmFactory::from_toml(DEPLOYMENT)
        .unwrap()
        .build()
        .unwrap()
        .remove("public/main")
        .unwrap();
    assert_eq!(models.models_for(&Category::Any), [ModelId::from("fast")]);
    assert_eq!(
        models.subagent_models_for(&Category::Any),
        [ModelId::from("capable")]
    );
    let models = Arc::new(models);
    for (delegated, selected) in [(false, "fast"), (true, "capable")] {
        let request = Request {
            llm_request: text_request(Some("public/main".into()), "hello"),
            metadata: delegated.then(|| Metadata {
                session_id: Some("task".into()),
                agent_id: Some("child".into()),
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
        .unwrap();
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
        let err = AlgorithmFactory::from_toml(&source)
            .and_then(|f| f.build())
            .err()
            .expect("invalid deployment");
        assert!(err.to_string().contains(expected), "{err}");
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

#[test]
fn malformed_teams_and_alias_collisions_fail_at_load_time() {
    for invalid in [
        TEAM.replace("coding", "bad-name"),
        TEAM.replace("roles.review", "roles.lead"),
        TEAM.replace("roles.review", "roles.\"two.parts\""),
        TEAM.replace("capable", "missing"),
        TEAM.replace("fast", "missing"),
        TEAM.replace("After implementation.", " "),
        TEAM.replace("description", "instructions"),
        TEAM.replace("target", "route"),
        format!("{TEAM}\n[routes.\"coding.review\"]\nid = 'other'\ntype = 'noop'"),
        format!("{TEAM}\n[routes.other]\nid = 'coding.lead'\ntype = 'noop'"),
    ] {
        let source = format!("{DEPLOYMENT}{invalid}");
        assert!(AlgorithmFactory::from_toml(&source).is_err(), "{invalid}");
    }
}

const DELEGATION_TOML: &str = r#"
schema_version = 1
[llm_clients.local]
format = "openai_chat"
base_url = "http://127.0.0.1:8000/v1"
[targets]
lead = { id = "frontier", llm_client = "local" }
translator = { id = "small", llm_client = "local" }
vision = { id = "small-vision", llm_client = "local" }
[routes.team]
id = "team"
type = "delegation"
orchestrator_target = "lead"
image_target = "vision"
delegates = [{ target = "translator", description = "Translation", when = "Translate", review = "material" }]
"#;

#[test]
fn delegation_validates_targets_and_policy() {
    for (source, expected) in [
        (DELEGATION_TOML.replace("target = \"translator\"", "target = \"lead\""), "cannot delegate to its orchestrator"),
        (DELEGATION_TOML.replace("target = \"translator\"", "target = \"missing\""), "unknown target"),
        (DELEGATION_TOML.replace("image_target = \"vision\"", "image_target = \"lead\""), "cannot delegate to its orchestrator"),
        (DELEGATION_TOML.replace("material", "unknown"), "unknown variant"),
        (DELEGATION_TOML.replace("Translation", " "), "nonempty"),
        (DELEGATION_TOML.replace("review = \"material\" }]", "review = \"material\" }, { target = \"translator\", description = \"Dup\", when = \"Dup\" }]"), "duplicate delegate target translator"),
    ] {
        let err = AlgorithmFactory::from_toml(&source).and_then(|f| f.build()).err().expect("invalid delegation");
        assert!(err.to_string().contains(expected), "{err}");
    }
}

#[tokio::test]
async fn delegation_injects_tool_once_and_respects_tool_choice()
-> Result<(), Box<dyn std::error::Error>> {
    use switchyard_protocol::ToolChoice;
    let config = DELEGATION_TOML
        .replace(
            "vision = { id = \"small-vision\", llm_client = \"local\" }",
            "vision = { id = \"small-vision\", llm_client = \"local\" }\ncheck = { id = \"checker\", llm_client = \"local\" }",
        )
        .replace(
            "review = \"material\" }]",
            "review = \"material\" }, { target = \"check\", description = \"Verify\", when = \"Citations\", review = \"verify\" }]",
        );
    let (algorithm, models) = AlgorithmFactory::from_toml(&config)?
        .build()?
        .remove("team")
        .ok_or("missing route")?;
    let models = Arc::new(models);
    let run = |req| {
        libsy::drive(algorithm.clone(), req, models.clone(), |_| async {
            panic!("host owns delegation")
        })
    };
    let image = |out: &libsy::RoutingOutcome| {
        out.metadata
            .as_ref()?
            .evidence
            .as_ref()?
            .get("image_target")?
            .as_str()
            .map(str::to_owned)
    };

    let mut req = Request {
        llm_request: text_request(Some("team".into()), "hi"),
        ..Request::default()
    };
    for choice in [
        ToolChoice::None,
        ToolChoice::Required,
        ToolChoice::Tool {
            name: "lookup".into(),
        },
    ] {
        req.llm_request.tool_choice = Some(choice);
        let out = run(req.clone()).await?;
        assert_eq!(image(&out).as_deref(), Some("vision"));
        assert!(
            out.request.llm_request.tools.is_empty()
                && out.request.llm_request.instructions.is_empty()
        );
    }
    req.llm_request.tool_choice = Some(ToolChoice::Auto);
    let mut compaction = req.clone();
    compaction.llm_request.is_compaction = true;
    let compacted = run(compaction).await?;
    assert_eq!(
        (image(&compacted), compacted.request.llm_request.tools.len()),
        (None, 0)
    );

    let first = run(req).await?;
    let second = run(first.request).await?;
    assert_eq!(image(&second).as_deref(), Some("vision"));
    let llm = second.request.llm_request;
    assert_eq!((llm.tools.len(), llm.instructions.len()), (1, 1));
    let tool = llm.tools[0].function().ok_or("missing tool")?;
    assert_eq!(tool.strict, Some(false));
    assert_eq!(
        tool.parameters["properties"]["target"]["enum"],
        serde_json::json!(["translator", "check"])
    );
    Ok(())
}
