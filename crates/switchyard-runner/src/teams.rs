// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Expand team definitions into ordinary routes at load time.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use toml::{Table, Value};

use crate::{RunnerError, RuntimeModels};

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
    lead: Destination,
    roles: BTreeMap<String, Role>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Destination {
    Target(String),
    Route { route: String },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Role {
    target: Option<String>,
    route: Option<String>,
    description: String,
    when: String,
}

pub(crate) type Teams = BTreeMap<String, BTreeMap<String, TeamMember>>;

pub(crate) fn with_role_context(
    teams: &Teams,
    alias: &str,
    models: RuntimeModels,
) -> RuntimeModels {
    let Some(member) = alias
        .split_once('.')
        .and_then(|(team, role)| teams.get(team)?.get(role))
    else {
        return models;
    };
    let context = match (&member.description, &member.when) {
        (Some(description), Some(when)) => {
            format!("Team role {alias}\n{description}\n\nDelegation guidance\n{when}")
        }
        _ => format!("Team role {alias}"),
    };
    models.with_decision_context(context)
}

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
    // Only explicitly configured routes can be referenced, regardless of team order.
    let mut aliases = Table::new();
    let mut catalog = Teams::new();
    for (name, team) in teams {
        check_name(&name)?;
        if team.roles.is_empty() || team.roles.contains_key("lead") {
            return Err(RunnerError::configuration(format!(
                "team {name} needs at least one role and reserves the name lead"
            )));
        }
        let members = catalog.entry(name.clone()).or_default();
        let mut add = |role: &str, destination, description, when| {
            let model = format!("{name}.{role}");
            if routes.contains_key(&model) {
                return Err(RunnerError::configuration(format!(
                    "duplicate route {model}"
                )));
            }
            let mut config = match destination {
                Destination::Target(target) => {
                    if !targets.contains_key(&target) {
                        return Err(RunnerError::configuration(format!(
                            "team member {model} references unknown target {target}"
                        )));
                    }
                    Table::from_iter([
                        ("type".to_owned(), Value::String("passthrough".to_owned())),
                        ("target".to_owned(), Value::String(target)),
                    ])
                }
                Destination::Route { route } => routes
                    .get(&route)
                    .and_then(Value::as_table)
                    .cloned()
                    .ok_or_else(|| {
                        RunnerError::configuration(format!(
                            "team member {model} references unknown route {route}"
                        ))
                    })?,
            };
            config.insert("id".to_owned(), Value::String(model.clone()));
            aliases.insert(model.clone(), Value::Table(config));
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
            let destination = match (spec.target, spec.route) {
                (Some(target), None) => Destination::Target(target),
                (None, Some(route)) => Destination::Route { route },
                _ => {
                    return Err(RunnerError::configuration(format!(
                        "team member {name}.{role} requires exactly one of target or route"
                    )));
                }
            };
            add(&role, destination, Some(spec.description), Some(spec.when))?;
        }
    }
    routes.extend(aliases);
    document.insert("routes".to_owned(), Value::Table(routes));
    Ok(catalog)
}
