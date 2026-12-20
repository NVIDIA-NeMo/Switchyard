// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Server-owned projections of algorithm OpenTelemetry metrics.

mod advisor_gate;
mod stage_router;

use prometheus::Registry;
use serde::Serialize;

use advisor_gate::{AdvisorGateCumulative, AdvisorGateStatsSnapshot};
use stage_router::{StageRouterCumulative, StageRouterStatsSnapshot};

const ADVISOR_GATE: &str = "advisor_gate";
const STAGE_ROUTER: &str = "stage_router";
// A composite route is a stage route under another name: CompositeRouter is
// build_stage_route(..).with_name("composite") and its StageClassifier records
// the same switchyard.stage_router.* instruments.
const COMPOSITE: &str = "composite";

/// Owns algorithm metric baselines behind the generic server stats interface.
pub(super) struct AlgorithmStats {
    registry: Registry,
    advisor_gate_baseline: Option<AdvisorGateCumulative>,
    stage_router_baseline: Option<StageRouterCumulative>,
}

/// Curated algorithm-specific data included in the JSON stats response.
///
/// Each block is present only when the deployment contains a route running
/// the matching algorithm; deployments without one omit the key entirely.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub(crate) struct AlgorithmStatsSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub advisor_gate: Option<AdvisorGateStatsSnapshot>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage_router: Option<StageRouterStatsSnapshot>,
}

impl AlgorithmStats {
    pub(super) fn new<'a>(
        registry: Registry,
        algorithms: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let mut stats = Self {
            registry,
            advisor_gate_baseline: None,
            stage_router_baseline: None,
        };
        stats.add_algorithms(algorithms);
        stats
    }

    /// Starts metric baselines for algorithms that do not have one yet.
    pub(super) fn add_algorithms<'a>(&mut self, algorithms: impl IntoIterator<Item = &'a str>) {
        let mut needs_advisor = false;
        let mut needs_stage = false;
        for algorithm in algorithms {
            match algorithm {
                ADVISOR_GATE => needs_advisor = self.advisor_gate_baseline.is_none(),
                STAGE_ROUTER | COMPOSITE => needs_stage = self.stage_router_baseline.is_none(),
                _ => {}
            }
        }
        if !needs_advisor && !needs_stage {
            return;
        }
        let families = self.registry.gather();
        if needs_advisor {
            self.advisor_gate_baseline = Some(AdvisorGateCumulative::collect(&families));
        }
        if needs_stage {
            self.stage_router_baseline = Some(StageRouterCumulative::collect(&families));
        }
    }

    pub(super) fn snapshot(&self) -> AlgorithmStatsSnapshot {
        let families = self.registry.gather();
        AlgorithmStatsSnapshot {
            advisor_gate: self
                .advisor_gate_baseline
                .as_ref()
                .map(|baseline| AdvisorGateCumulative::collect(&families).delta(baseline)),
            stage_router: self
                .stage_router_baseline
                .as_ref()
                .map(|baseline| StageRouterCumulative::collect(&families).delta(baseline)),
        }
    }

    pub(super) fn reset(&mut self) {
        if let Some(baseline) = &mut self.advisor_gate_baseline {
            *baseline = AdvisorGateCumulative::collect(&self.registry.gather());
        }
        if let Some(baseline) = &mut self.stage_router_baseline {
            *baseline = StageRouterCumulative::collect(&self.registry.gather());
        }
    }
}
