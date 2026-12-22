// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Expand team definitions into ordinary passthrough routes at load time.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use toml::{Table, Value};

use crate::RunnerError;

/// One public model alias and the guidance a harness can show the lead.
#[derive(Debug, Serialize)]
pub struct TeamMember {
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub when: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Team {
    lead: String,
    roles: BTreeMap<String, Role>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Role {
    target: String,
    description: String,
    when: String,
}

pub(crate) type Teams = BTreeMap<String, BTreeMap<String, TeamMember>>;

fn check_name(name: &str) -> Result<(), RunnerError> {
    if !name.starts_with(|c: char| c.is_ascii_lowercase())
        || !name
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
    {
        return Err(RunnerError::configuration(format!(
            "invalid team or role name {name:?}, expected [a-z][a-z0-9_]*"
        )));
    }
    Ok(())
}

pub(crate) fn expand(document: &mut Table, definitions: Value) -> Result<Teams, RunnerError> {
    let teams: BTreeMap<String, Team> = definitions.try_into().map_err(|error| {
        RunnerError::configuration_source(format!("invalid teams: {error}"), error)
    })?;
    if teams.is_empty() {
        return Err(RunnerError::configuration(
            "teams must contain at least one team",
        ));
    }
    let mut routes = match document.remove("routes") {
        Some(Value::Table(routes)) => routes,
        Some(_) => return Err(RunnerError::configuration("routes must be a table")),
        None => Table::new(),
    };
    let targets = document
        .get("targets")
        .and_then(Value::as_table)
        .ok_or_else(|| RunnerError::configuration("teams require a targets table"))?;
    let mut catalog = Teams::new();
    for (name, team) in teams {
        check_name(&name)?;
        if team.roles.is_empty() || team.roles.contains_key("lead") {
            return Err(RunnerError::configuration(format!(
                "team {name} needs at least one role and reserves the name lead"
            )));
        }
        let members = catalog.entry(name.clone()).or_default();
        let mut add = |role: &str, target: String, description, when| {
            let model = format!("{name}.{role}");
            if !targets.contains_key(&target) {
                return Err(RunnerError::configuration(format!(
                    "team member {model} references unknown target {target}"
                )));
            }
            if routes.contains_key(&model) {
                return Err(RunnerError::configuration(format!(
                    "duplicate route {model}"
                )));
            }
            let route = Table::from_iter([
                ("id".to_owned(), Value::String(model.clone())),
                ("type".to_owned(), Value::String("passthrough".to_owned())),
                ("target".to_owned(), Value::String(target)),
            ]);
            routes.insert(model.clone(), Value::Table(route));
            members.insert(
                role.to_owned(),
                TeamMember {
                    model,
                    description,
                    when,
                },
            );
            Ok(())
        };
        add("lead", team.lead, None, None)?;
        for (role, spec) in team.roles {
            check_name(&role)?;
            if spec.description.trim().is_empty() || spec.when.trim().is_empty() {
                return Err(RunnerError::configuration(format!(
                    "team {name} role {role} requires nonempty description and when"
                )));
            }
            add(&role, spec.target, Some(spec.description), Some(spec.when))?;
        }
    }
    document.insert("routes".to_owned(), Value::Table(routes));
    Ok(catalog)
}
