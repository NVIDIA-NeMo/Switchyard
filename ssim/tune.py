# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decision cutoff search over recorded task outcomes."""

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from switchyard.runner import Runner

from .dataset import Task
from .evaluate import Result, collect, has_solve_rates, means, summarize, validate
from .oracle import reward_then_cost

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


@dataclass(frozen=True)
class Objective:
    metric: str
    constraints: dict[str, float]

    @classmethod
    def parse(cls, value: object) -> "Objective":
        """Accept one reward/cost objective and optional bounds on either metric."""
        if not isinstance(value, dict) or set(value) - {"minimize", "maximize", "constraints"}:
            raise ValueError(
                "objectives must contain one minimize/maximize objective and constraints"
            )
        if ("minimize" in value) == ("maximize" in value):
            raise ValueError("specify exactly one of minimize or maximize")
        direction: Literal["minimize", "maximize"] = (
            "minimize" if "minimize" in value else "maximize"
        )
        metric = value[direction]
        allowed = (
            ("mean_recorded_cost_usd", "cost_per_solve_usd")
            if direction == "minimize"
            else ("mean_reward",)
        )
        if metric not in allowed:
            raise ValueError(f"{direction} supports {' or '.join(allowed)}")
        constraints = value.get("constraints", {})
        if not isinstance(constraints, dict) or set(constraints) - {
            "mean_reward",
            "mean_recorded_cost_usd",
        }:
            raise ValueError("constraints support mean_reward.min and mean_recorded_cost_usd.max")
        bounds = {}
        for name, constraint in constraints.items():
            operator = "min" if name == "mean_reward" else "max"
            if not isinstance(constraint, dict) or set(constraint) != {operator}:
                raise ValueError(f"{name} requires a {operator} bound")
            bound = constraint[operator]
            if type(bound) not in (int, float) or not math.isfinite(bound):
                raise ValueError("constraint bounds must be finite numbers")
            if name == "mean_recorded_cost_usd" and bound < 0:
                raise ValueError("cost bounds must be non-negative")
            bounds[name] = float(bound)
        return cls(metric, bounds)

    def checks(self, metrics: Mapping[str, float | None]) -> dict[str, bool]:
        """Report whether every requested bound is met."""
        return {
            name: value is not None
            and (value >= bound if name == "mean_reward" else value <= bound)
            for name, bound in self.constraints.items()
            for value in [metrics[name]]
        }

    def rank(self, metrics: Mapping[str, float | None]) -> tuple[float, float] | None:
        """Rank feasible policies by the objective, then by reward or cost."""
        primary = metrics[self.metric]
        reward, cost = metrics["mean_reward"], metrics["mean_recorded_cost_usd"]
        if (
            primary is None
            or reward is None
            or cost is None
            or not all(self.checks(metrics).values())
        ):
            return None
        return (-reward, cost) if self.metric == "mean_reward" else (primary, -reward)


def split_tasks(tasks: list[Task], seed: int) -> tuple[list[Task], list[Task]]:
    """Split independent task IDs reproducibly, preserving paired outcomes."""
    if len(tasks) < 2 or len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("tuning requires at least two unique tasks")
    ordered = sorted(tasks, key=lambda task: task.task_id)
    random.Random(seed).shuffle(ordered)
    boundary = max(1, len(ordered) * 4 // 5)
    return ordered[:boundary], ordered[boundary:]


def load_route(path: Path, model: str | None) -> tuple[Runner, str, dict[str, str]]:
    """Load a decision-probability route and resolve its two baseline targets."""
    runner = Runner.load(path, model=model)
    try:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
    except tomllib.TOMLDecodeError:
        raise ValueError("could not parse routing TOML") from None
    key, route = next(
        (key, route) for key, route in config["routes"].items() if route["id"] == runner.model
    )
    if (
        runner.classifier_mode != "capability"
        or route.get("classifier_target") not in config.get("decision_targets", {})
        or "infra" in route
        or "eligibility" in route
    ):
        raise ValueError(
            "ssim tune supports only decision-model capability routes with fixed targets; "
            "LLM-as-judge tuning is not supported yet"
        )
    if route.get("classify_trigger") != "new_session":
        raise ValueError('whole-task baselines require classify_trigger = "new_session"')
    targets = {"capable": route["strong_target"], "efficient": route["weak_target"]}
    input_fields = {"messages", "input", "prompt", "instructions", "system", "tools"}
    for target in targets.values():
        settings = config["targets"][target]
        if (
            settings.get("system_prompt")
            or input_fields.intersection(settings.get("extra_body", {}))
            or input_fields.intersection(settings.get("omit_body_fields", []))
        ):
            raise ValueError("recorded outcomes cannot score target prompt or tool rewrites")
    return runner, key, targets


def selections(scores: list[float], cutoff: float, targets: dict[str, str]) -> list[str]:
    """Apply the capability cutoff to validated scores without provider calls."""
    return [targets["capable" if score > cutoff else "efficient"] for score in scores]


def score_candidate(
    tasks: list[Task],
    scores: list[float],
    cutoff: float,
    targets: dict[str, str],
    *,
    solve_rates: bool = False,
) -> dict[str, float | None]:
    """Measure reward and recorded cost for a candidate cutoff."""
    selected = selections(scores, cutoff, targets)
    return means(
        [task.outcomes[target] for task, target in zip(tasks, selected, strict=True)],
        solve_rates=solve_rates,
    )


def search(
    tasks: list[Task],
    scores: list[float],
    targets: dict[str, str],
    original: float,
    objective: Objective,
) -> tuple[float | None, int]:
    """Search train score boundaries and select the best feasible cutoff."""
    candidates = sorted({0.0, 1.0, original, *scores})

    selected = None
    best_rank = None
    for cutoff in candidates:
        metrics = score_candidate(
            tasks, scores, cutoff, targets, solve_rates=objective.metric == "cost_per_solve_usd"
        )
        policy_rank = objective.rank(metrics)
        if policy_rank is None:
            continue
        rank = (*policy_rank, cutoff != original, cutoff)
        if best_rank is None or rank < best_rank:
            selected, best_rank = cutoff, rank
    return selected, len(candidates)


def candidate_report(
    tasks: list[Task],
    scores: list[float],
    cutoff: float,
    targets: dict[str, str],
    objective: Objective,
    *,
    solve_rates: bool,
) -> dict[str, Any]:
    """Reuse evaluation metrics for a frozen candidate on a complete cohort."""
    rows = []
    for task, target in zip(tasks, selections(scores, cutoff, targets), strict=True):
        record = task.outcomes[target]
        rows.append(
            Result(
                task.task_id,
                sorted(reward_then_cost(task.outcomes)),
                target,
                record.observed_reward,
                record.observed_cost,
            )
        )
    report = summarize(tasks, rows, solve_rates=solve_rates)
    report.pop("results")
    report.pop("routing_seconds")
    report["constraints"] = objective.checks(report["routed"])
    return report


def collect_scores(
    cohort: list[Task],
    runner: Runner,
    targets: dict[str, str],
    report: dict[str, Any],
    *,
    timeout: float = 60.0,
    progress: Callable[[int], None] | None = None,
) -> tuple[list[float], float | None]:
    """Collect validated native probabilities and record routing failures."""
    rows, signals = collect(
        cohort,
        runner,
        timeout=timeout,
        progress=progress,
    )
    scores: list[float] = []
    original: float | None = None
    for row, signal in zip(rows, signals, strict=True):
        score: Any = signal.get("capable_score")
        cutoff: Any = signal.get("capable_threshold")
        if row.error is None:
            if signal.get("source") != "decision_classifier" or any(
                type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                for value in (score, cutoff)
            ):
                row.error = "decision model returned no valid probability/cutoff"
            elif selections([score], cutoff, targets)[0] != row.selected_target:
                row.error = "native routing disagrees with the decision cutoff"
            elif original is not None and original != cutoff:
                row.error = "decision cutoff changed during score collection"
            else:
                scores.append(score)
                original = cutoff
        if row.error:
            report["errors"].append({"task_id": row.task_id, "error": row.error})
        report["routing_seconds"] += row.routing_seconds
    return scores, original


def tune(
    tasks: list[Task],
    routing_toml: Path,
    *,
    objectives: object,
    route: str | None = None,
    timeout: float = 60.0,
    seed: int = 0,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Select a cutoff on train tasks, then test it once on held-out tasks."""
    objective = Objective.parse(objectives)
    solve_rates = has_solve_rates(tasks, explicit=objective.metric == "cost_per_solve_usd")
    train, heldout = split_tasks(tasks, seed)
    runner, route_key, targets = load_route(routing_toml, route)
    validate(tasks, runner, timeout)
    report: dict[str, Any] = {
        "status": "incomplete",
        "objectives": objectives,
        "cost_scope": "recorded baseline cost only; excludes judge cost",
        "selected_cutoff": None,
        "original_cutoff": None,
        "setting_path": ["routes", route_key, "decision", "cutoff"],
        "seed": seed,
        "split": {
            "train": [t.task_id for t in train],
            "heldout": [t.task_id for t in heldout],
        },
        "candidate_count": 0,
        "errors": [],
        "routing_seconds": 0.0,
    }

    scores, original = collect_scores(
        train, runner, targets, report, timeout=timeout, progress=progress
    )
    if report["errors"]:
        return report
    assert original is not None
    report["original_cutoff"] = original
    selected, count = search(train, scores, targets, original, objective)
    report["candidate_count"] = count
    report["train"] = {
        "original": candidate_report(
            train, scores, original, targets, objective, solve_rates=solve_rates
        )
    }
    if selected is None:
        report["status"] = "infeasible"
        return report
    report["selected_cutoff"] = selected
    report["train"]["selected"] = candidate_report(
        train, scores, selected, targets, objective, solve_rates=solve_rates
    )
    scores, _ = collect_scores(
        heldout,
        runner,
        targets,
        report,
        timeout=timeout,
        progress=(lambda count: progress(len(train) + count)) if progress else None,
    )
    if report["errors"]:
        return report
    report["heldout"] = {
        "original": candidate_report(
            heldout, scores, original, targets, objective, solve_rates=solve_rates
        ),
        "selected": candidate_report(
            heldout, scores, selected, targets, objective, solve_rates=solve_rates
        ),
    }
    report["status"] = (
        "selected"
        if objective.rank(report["heldout"]["selected"]["routed"]) is not None
        else "heldout_target_miss"
    )
    return report
