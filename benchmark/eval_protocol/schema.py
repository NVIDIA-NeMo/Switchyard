# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs and JSON output for a fixed routing comparison."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

ArmKind = Literal["model", "strategy"]
PointGroup = Literal[
    "model",
    "pass_at_k",
    "random_mix",
    "look_ahead_oracle",
    "cross_fit_oracle",
    "strategy",
]
ALL_BENCHMARKS = "all"
REPORT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Setup:
    benchmarks: dict[str, list[str]]
    arms: dict[str, ArmKind]
    repeats: list[int]
    scoring_rule: str
    pricing_basis: str
    reference: str | None = None
    frontier_model: str | None = None
    efficient_model: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.benchmarks, dict)
            or not self.benchmarks
            or ALL_BENCHMARKS in self.benchmarks
        ):
            raise ValueError("supply benchmarks; 'all' is reserved for the pooled panel")
        for name, tasks in self.benchmarks.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(tasks, list)
                or not tasks
                or not all(isinstance(task, str) and task.strip() for task in tasks)
                or len(set(tasks)) != len(tasks)
            ):
                raise ValueError(f"{name!r}: expected distinct nonempty task IDs")
        if (
            not isinstance(self.arms, dict)
            or "model" not in self.arms.values()
            or any(
                not isinstance(name, str) or not name.strip() or kind not in ("model", "strategy")
                for name, kind in self.arms.items()
            )
        ):
            raise ValueError("declare named model or strategy arms, including at least one model")
        if (
            not isinstance(self.repeats, list)
            or not self.repeats
            or not all(type(run) is int for run in self.repeats)
            or len(self.repeats) != len(set(self.repeats))
        ):
            raise ValueError("declare one or more distinct integer repeat IDs")
        if not all(
            isinstance(rule, str) and rule.strip()
            for rule in (self.scoring_rule, self.pricing_basis)
        ):
            raise ValueError("declare the scoring rule and pricing basis")


@dataclass(frozen=True)
class Trial:
    """One scored attempt. Errors and timeouts are recorded with score 0."""

    benchmark: str
    task_id: str
    arm: str
    kind: ArmKind
    run: int
    score: float
    cost_usd: float | None
    cost_by_model: Mapping[str, float] = field(default_factory=dict)
    status: Literal["scored", "failed"] = "scored"


@dataclass(frozen=True)
class Point:
    """One cost/score result. `runs` is k for pass@k, oracle runs, or repeats."""

    label: str
    group: PointGroup
    score: float
    cost_usd: float | None
    score_se: float | None = None
    runs: int | None = None


@dataclass(frozen=True)
class Panel:
    """All points for one benchmark, or for `ALL_BENCHMARKS` weighted equally."""

    benchmark: str
    tasks: int
    points: tuple[Point, ...]
    frontier: tuple[Point, ...]


@dataclass(frozen=True)
class HeadroomRow:
    """Oracle gain over the best single model, as score fractions."""

    benchmark: str
    best_single: str
    look_ahead_1: float
    look_ahead_k: float
    cross_fit: float | None
    cross_fit_se: float | None


@dataclass(frozen=True)
class SpendRow:
    """Mean cost per task split by the model that served the calls."""

    label: str
    benchmark: str
    score: float
    cost_by_model: Mapping[str, float]


@dataclass(frozen=True)
class RequestCosts:
    """Observed request-level spend for one benchmark and arm, on the setup's price basis."""

    benchmark: str
    arm: str
    priced_requests: int
    missing_requests: int
    observed_usd: float | None


@dataclass(frozen=True)
class PairedDeltaRow:
    """Paired comparison of one arm against a reference arm on the same tasks."""

    label: str
    reference: str
    benchmark: str
    cost_ratio: float | None
    score_delta: float
    score_delta_se: float | None
    task_wins: int
    task_losses: int
    task_ties: int


@dataclass(frozen=True)
class Report:
    setup: Setup
    runs_per_arm: int
    benchmarks: tuple[str, ...]
    panels: tuple[Panel, ...]
    headroom: tuple[HeadroomRow, ...]
    spend: tuple[SpendRow, ...]
    paired: tuple[PairedDeltaRow, ...]
    request_costs: tuple[RequestCosts, ...]
    schema_version: int = REPORT_SCHEMA_VERSION

    def panel(self, benchmark: str) -> Panel:
        for panel in self.panels:
            if panel.benchmark == benchmark:
                return panel
        raise KeyError(benchmark)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False) + "\n"


def read_trials(path: Path) -> list[Trial]:
    trials = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    trials.append(Trial(**json.loads(line)))
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
    return trials
