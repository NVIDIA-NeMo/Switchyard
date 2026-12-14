# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native classifier decisions scored against a fixed recorded cohort."""

import math
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from switchyard.runner import Runner

from .dataset import Record, Task
from .oracle import ORACLES

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def load_runner(path: Path, model: str | None = None) -> tuple[Runner, dict[str, Any]]:
    """Load a route whose target inputs can be scored against recorded outcomes."""
    runner = Runner.load(path, model=model)
    try:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
    except tomllib.TOMLDecodeError:
        raise ValueError("could not parse routing TOML") from None
    # Transport overrides are applied after decide(), so its request cannot reveal them.
    input_fields = {"messages", "input", "prompt", "instructions", "system", "tools", "toolConfig"}
    for target in runner.targets:
        settings = config["targets"][target]
        if (
            settings.get("system_prompt")
            or input_fields.intersection(settings.get("extra_body", {}))
            or input_fields.intersection(settings.get("omit_body_fields", []))
        ):
            raise ValueError("recorded outcomes cannot score target prompt or tool rewrites")
    return runner, config


@dataclass
class Result:
    task_id: str
    oracle_targets: list[str]
    selected_target: str | None = None
    observed_reward: float | None = None
    observed_cost: float | None = None
    routing_seconds: float = 0.0
    error: str | None = None


def validate(tasks: list[Task], runner: Runner, timeout: float) -> None:
    """Validate a complete paired cohort before provider calls."""
    if not tasks or len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("evaluation requires non-empty, unique tasks")
    targets = set(tasks[0].outcomes)
    if len(targets) != 2 or any(set(task.outcomes) != targets for task in tasks):
        raise ValueError("each task must contain outcomes for the same two targets")
    if runner.classifier_mode is None:
        raise ValueError("evaluation requires an LLM classifier route")
    if set(runner.targets) != targets:
        raise ValueError(f"baseline targets must match route targets: {sorted(runner.targets)}")
    if runner.classifier_mode == "escalation":
        raise ValueError("evaluation cannot use escalation routes: they generate new answers")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")


def collect(
    tasks: list[Task],
    runner: Runner,
    *,
    oracle: str = "reward_then_cost",
    timeout: float = 60.0,
    progress: Callable[[int], None] | None = None,
) -> tuple[list[Result], list[dict[str, Any]]]:
    """Collect validated native decisions and their classifier evidence."""
    validate(tasks, runner, timeout)
    choose = ORACLES[oracle]
    run_id = uuid.uuid4().hex
    results = []
    signals = []
    if progress is not None:
        progress(0)
    for index, task in enumerate(tasks):
        row = Result(task.task_id, sorted(choose(task.outcomes)))
        messages = [{"role": "user", "content": [{"type": "text", "text": task.task_instruction}]}]
        evidence: dict[str, Any] = {}
        started = time.monotonic()
        try:
            decision = runner.decide(
                {"model": runner.model, "messages": messages},
                headers={
                    "x-switchyard-session-id": f"ssim-{run_id}-{index}",
                    "x-switchyard-session-final": "true",
                },
                timeout=timeout,
            )
            selected = next(iter(decision.selected_model_ids), None)
            if selected not in task.outcomes:
                raise ValueError("selected target has no baseline outcome")
            # Judge errors, invalid verdicts and the default target are not classifier choices.
            evidence = (decision.metadata.evidence if decision.metadata else None) or {}
            if evidence.get("source") in ("fail_open", "fall_open"):
                raise ValueError("router fell back to its default target")
            if (
                decision.response is not None
                or decision.request.get("messages") != messages
                or decision.request.get("instructions")
                or decision.request.get("tools")
            ):
                raise ValueError(
                    "recorded outcomes cannot score a rewritten input or a generated answer"
                )
            record = task.outcomes[selected]
            row.selected_target = selected
            row.observed_reward = record.observed_reward
            row.observed_cost = record.observed_cost
        except (RuntimeError, ValueError, TimeoutError) as error:
            row.error = str(error)
        row.routing_seconds = time.monotonic() - started
        results.append(row)
        signals.append(evidence)
        if progress is not None:
            progress(index + 1)

    return results, signals


def means(records: list[Record]) -> dict[str, float | None]:
    """Average reward and cost, returning None for an empty cohort."""
    return {
        "mean_reward": sum(r.observed_reward for r in records) / len(records) if records else None,
        "mean_recorded_cost_usd": sum(r.observed_cost for r in records) / len(records)
        if records
        else None,
    }


def summarize(
    tasks: list[Task], results: list[Result], *, oracle: str = "reward_then_cost"
) -> dict[str, Any]:
    """Report paired outcomes over the successfully scored cohort."""
    targets = set(tasks[0].outcomes)
    scored = [(task, row) for task, row in zip(tasks, results, strict=True) if row.error is None]
    labeled = [row for _, row in scored if len(row.oracle_targets) == 1]

    return {
        "oracle": oracle,
        "complete": len(scored) == len(tasks),
        "counts": {
            "tasks": len(tasks),
            "scored": len(scored),
            "errors": len(tasks) - len(scored),
            "ties": sum(len(row.oracle_targets) > 1 for row in results),
            "accuracy_tasks": len(labeled),
        },
        "oracle_accuracy": sum(row.selected_target in row.oracle_targets for row in labeled)
        / len(labeled)
        if labeled
        else None,
        "selection_counts": {
            target: sum(row.selected_target == target for _, row in scored)
            for target in sorted(targets)
        },
        "routed": means(
            [
                task.outcomes[row.selected_target]
                for task, row in scored
                if row.selected_target is not None
            ]
        ),
        "baselines": {
            target: means([task.outcomes[target] for task, _ in scored])
            for target in sorted(targets)
        },
        "routing_seconds": sum(row.routing_seconds for row in results),
        "routing_cost_usd": None,
        "results": [asdict(row) for row in results],
    }


def evaluate(
    tasks: list[Task],
    runner: Runner,
    *,
    oracle: str = "reward_then_cost",
    timeout: float = 60.0,
    progress: Callable[[int], None] | None = None,
) -> dict[str, object]:
    """Score native routing decisions against recorded outcomes and an oracle."""
    results, _ = collect(tasks, runner, oracle=oracle, timeout=timeout, progress=progress)
    return summarize(tasks, results, oracle=oracle)
