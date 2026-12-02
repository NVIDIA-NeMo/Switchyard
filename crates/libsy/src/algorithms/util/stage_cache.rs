// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache-aware switches for a Stage route.
//!
//! Stage picks a model first. For a pick that is not a hard recovery override or
//! a hold, this file asks the cost API for the prefill of the agent's next call
//! on the model that serves the agent and on a destination. The prefill is the
//! prompt tokens that a model cannot read from its cache and has to process
//! again. The overhead of a move is the prefill that it adds, as a share of the
//! destination's prompt:
//!
//! ```text
//! overhead = (uncached(destination) − uncached(current)) / input(destination)
//! ```
//!
//! - When Stage's pick moves the agent, the destination is the pick. The agent
//!   stays when the overhead is more than `PREFILL_OVERHEAD`.
//! - When Stage's pick keeps the agent and the pick is the picker's default, the
//!   destination is the other tier. The agent moves when the overhead is less
//!   than `-PREFILL_OVERHEAD`, which means that the move saves that much.
//! - A pick that keeps the agent for any other reason stands.
//!
//! The share scales with the request, so a route sets no threshold. Stage follows
//! its own pick when the cost API cannot predict either call.
//!
//! Stage sizes both calls from the request that it routes. A target's own
//! `system_prompt`, a tier prompt and Stage's handoff note join the request after
//! this check, so the prediction leaves them out.

use switchyard_costs::session::prompt_bytes;
use switchyard_protocol::{Category, ModelId, Request};

use super::stage::DecisionSource;
use crate::core::algorithm::Driver;
use crate::core::state::State;

/// Stage changes its pick when a move changes the prefill by more than this share
/// of the destination's prompt.
const PREFILL_OVERHEAD: f64 = 0.10;

/// What the check found for one pick whose two calls it could predict.
pub(crate) struct PrefillCheck<'a> {
    /// The tier, the target and the decision source that replace Stage's pick.
    pub change: Option<(Category, &'a ModelId, DecisionSource)>,
    /// Both predictions and the overhead, for the decision's evidence.
    pub evidence: serde_json::Value,
}

/// Checks Stage's pick of `pick`, which `source` decided. Returns `None` when
/// there is nothing to compare: the route keeps no call history, the pick is a
/// hard override or a hold, the model that served the agent is not a target of
/// the route, the pick keeps the agent for a reason other than the default, or
/// the session has too few completed calls to predict both calls.
pub(crate) fn check<'a>(
    state: &State,
    request: &Request,
    driver: &'a Driver,
    pick: &ModelId,
    source: DecisionSource,
) -> Option<PrefillCheck<'a>> {
    let by_default = match source {
        DecisionSource::Dimensions | DecisionSource::LlmClassifier => false,
        DecisionSource::FallOpen => true,
        _ => return None,
    };
    // The session in `state` is the session of the request.
    let session = state.session.as_ref()?;
    let metadata = request.metadata.as_ref();
    let agent = metadata.and_then(|metadata| metadata.agent_id.as_deref());
    let served = session.last_model(agent)?;
    let (tier, current) = [Category::Capable, Category::Efficient]
        .into_iter()
        .find_map(|tier| {
            let mut targets = driver.models_for(&tier).iter();
            Some((tier, targets.find(|target| *target == served)?))
        })?;
    let other_tier = match tier {
        Category::Capable => Category::Efficient,
        _ => Category::Capable,
    };
    let other = driver.first_model_for(&other_tier).ok();
    let moves = pick != current;
    let destination = if moves {
        pick
    } else if by_default {
        other?
    } else {
        return None;
    };
    let bytes = prompt_bytes(&request.llm_request);
    let predict = |target| {
        let effort = driver.effort(target, &request.llm_request);
        session.predict_prefill(agent, target, bytes, effort)
    };
    let (staying, moving) = (predict(current)?, predict(destination)?);
    if moving.input == 0 {
        return None;
    }
    let added = moving.uncached as f64 - staying.uncached as f64;
    let overhead = added / moving.input as f64;
    let change = if moves && overhead > PREFILL_OVERHEAD {
        Some((tier, current, DecisionSource::CacheStay))
    } else if !moves && overhead < -PREFILL_OVERHEAD {
        other.map(|target| (other_tier, target, DecisionSource::CacheSwitch))
    } else {
        None
    };
    let evidence = serde_json::json!({
        "current": driver.provider_model(current),
        "destination": driver.provider_model(destination),
        "stay": staying,
        "move": moving,
        "overhead": overhead,
    });
    let session_id = session.session_id();
    match &change {
        Some((_, _, decision)) => {
            let decision = decision.as_str();
            tracing::info!(session_id, agent_id = agent, decision, cache = %evidence, "stage cache check");
        }
        None => {
            tracing::debug!(session_id, agent_id = agent, cache = %evidence, "stage cache check")
        }
    }
    Some(PrefillCheck { change, evidence })
}
