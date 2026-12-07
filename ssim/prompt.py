# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimize decision instructions with BCE and optionally fit a reward/cost cutoff."""

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import tomlkit
from gepa.api import optimize
from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from gepa.lm import LM

from switchyard.runner import Runner

from .dataset import Task
from .evaluate import validate
from .oracle import reward_then_cost
from .tune import Objective, candidate_report, collect_scores, load_route, search, split_tasks

Progress = Callable[[str, int, int], None]


def oracle_label(task: Task, capable: str) -> int | None:
    """Label the capable choice; exact oracle ties have no preference."""
    preferred = reward_then_cost(task.outcomes)
    return int(capable in preferred) if len(preferred) == 1 else None


def bce(probability: float, label: int) -> float:
    """Compute binary cross entropy, clipping only for the logarithm."""
    probability = min(1 - 1e-12, max(1e-12, probability))
    return -math.log(probability if label else 1 - probability)


class BudgetExhausted(Exception):
    """Stop before a GEPA batch would exceed the metric-call budget."""


class QuietLogger:
    """Keep GEPA traces and provider diagnostics out of the CLI output."""

    def log(self, message: str) -> None:
        pass


class PromptAdapter(GEPAAdapter[Task, Task, float]):
    """Evaluate instructions through native routing and retain scores within a run."""

    def __init__(
        self,
        source: str,
        route_key: str,
        model: str,
        targets: dict[str, str],
        validation: list[Task],
        report: dict[str, Any],
        timeout: float,
        budget: int,
        progress: Progress | None,
    ) -> None:
        self.source, self.route_key, self.model = source, route_key, model
        self.targets, self.report, self.timeout = targets, report, timeout
        self.budget, self.progress, self.metric_calls = budget, progress, 0
        self.validation_ids = {task.task_id for task in validation}
        self.validation_bce: dict[str, float] = {}
        # Configuration is fixed for this adapter; only instructions and input vary.
        self.cache: dict[tuple[str, str], float] = {}

    def scores(self, prompt: str, tasks: list[Task], phase: str) -> list[float]:
        """Run uncached task inputs with the candidate instructions."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("candidate instructions must be non-empty")
        missing = list(
            {
                t.task_instruction: t
                for t in tasks
                if (prompt, t.task_instruction) not in self.cache
            }.values()
        )
        if missing:
            config = tomlkit.parse(self.source).unwrap()
            config["routes"][self.route_key]["decision"]["instructions"] = prompt
            # Runner resolves settings from the current working directory, not the TOML parent.
            with NamedTemporaryFile(mode="w+", suffix=".toml", encoding="utf-8") as stream:
                stream.write(tomlkit.dumps(config))
                stream.flush()
                runner = Runner.load(stream.name, model=self.model)
            progress = self.progress
            scores, cutoff = collect_scores(
                missing,
                runner,
                self.targets,
                self.report,
                timeout=self.timeout,
                progress=(lambda n: progress(phase, n, len(missing))) if progress else None,
            )
            if self.report["errors"]:
                raise RuntimeError("decision score collection failed")
            original = self.report["original_cutoff"]
            if original is not None and original != cutoff:
                raise ValueError("decision cutoff changed during prompt evaluation")
            self.report["original_cutoff"] = cutoff
            self.cache.update(
                ((prompt, t.task_instruction), p) for t, p in zip(missing, scores, strict=True)
            )
        return [self.cache[prompt, task.task_instruction] for task in tasks]

    def evaluate(
        self,
        batch: list[Task],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[Task, float]:
        """Return negative BCE so GEPA maximizes oracle agreement probability."""
        if self.metric_calls + len(batch) > self.budget:
            raise BudgetExhausted
        self.metric_calls += len(batch)
        prompt = candidate["instructions"]
        scores = self.scores(prompt, batch, "Optimizing prompt")
        losses = []
        for task, score in zip(batch, scores, strict=True):
            label = oracle_label(task, self.targets["capable"])
            assert label is not None  # Ties are removed before entering GEPA.
            losses.append(bce(score, label))
        if {task.task_id for task in batch} == self.validation_ids:
            self.validation_bce[prompt] = sum(losses) / len(losses)
        return EvaluationBatch(
            outputs=scores,
            scores=[-loss for loss in losses],
            trajectories=batch if capture_traces else None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[Task, float],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        """Expose training task feedback without task IDs or held-out records."""
        return {
            "instructions": [
                {
                    "Inputs": task.task_instruction,
                    "Generated Outputs": {"capable_probability": score},
                    "Feedback": {
                        "preferred_target": next(iter(reward_then_cost(task.outcomes))),
                        "capable_target": self.targets["capable"],
                        "efficient_target": self.targets["efficient"],
                        "instruction": "Improve general routing rules. Do not copy tasks or memorize answers.",
                    },
                }
                for task, score in zip(
                    eval_batch.trajectories or [], eval_batch.outputs, strict=True
                )
            ]
        }


def digest(value: object) -> str:
    """Hash a stable representation without publishing configuration secrets."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def tune_prompt(
    tasks: list[Task],
    routing_toml: Path,
    *,
    objectives: object = None,
    reflection_model: str,
    output_dir: Path,
    max_metric_calls: int = 1000,
    route: str | None = None,
    timeout: float = 60.0,
    seed: int = 0,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Select instructions by BCE; supplied objectives also enable cutoff tuning."""
    objective = Objective.parse(objectives) if objectives is not None else None
    runner, route_key, targets = load_route(routing_toml, route)
    validate(tasks, runner, timeout)
    source = routing_toml.read_text(encoding="utf-8")
    config = tomlkit.parse(source).unwrap()
    decision = config["routes"][route_key].get("decision", {})
    original_prompt = decision.get("instructions")
    if not isinstance(original_prompt, str) or not original_prompt.strip():
        raise ValueError("prompt tuning requires explicit decision.instructions in routing TOML")
    if len(decision.get("choices", ["capable", "efficient"])) != 2:
        raise ValueError("prompt tuning requires exactly two decision choices")
    if not reflection_model.strip():
        raise ValueError("prompt tuning requires a reflection model")
    development, heldout = split_tasks(tasks, seed)
    train, validation = split_tasks(development, seed)
    labeled_train, labeled_validation = (
        [task for task in cohort if oracle_label(task, targets["capable"]) is not None]
        for cohort in (train, validation)
    )
    if not labeled_train or not labeled_validation:
        raise ValueError("prompt training and validation each require a non-tied oracle task")
    if type(max_metric_calls) is not int or max_metric_calls < len(labeled_validation):
        raise ValueError("max-metric-calls must cover the initial labeled validation set")
    output_dir.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema_version": 1,
        "mode": "prompt" if objective is None else "threshold",
        "status": "incomplete",
        "objectives": objectives,
        "cost_scope": "recorded baseline cost only; excludes judge and reflection cost",
        "selected_cutoff": None,
        "original_cutoff": None,
        "setting_path": ["routes", route_key, "decision", "cutoff"],
        "seed": seed,
        "split": {
            name: [t.task_id for t in cohort]
            for name, cohort in (("train", train), ("validation", validation), ("heldout", heldout))
        },
        "candidate_count": 0,
        "errors": [],
        "routing_seconds": 0.0,
        "prompt": {
            "setting_path": ["routes", route_key, "decision", "instructions"],
            "reflection_model": reflection_model,
            "max_metric_calls": max_metric_calls,
        },
        "artifacts": {"result": str((output_dir / "result.json").resolve())},
    }
    report["hashes"] = {
        "routing_config": digest(source),
        "dataset": digest([asdict(t) for t in sorted(tasks, key=lambda t: t.task_id)]),
        "split": digest(report["split"]),
        "original_prompt": digest(original_prompt),
    }
    adapter = PromptAdapter(
        source,
        route_key,
        runner.model,
        targets,
        labeled_validation,
        report,
        timeout,
        max_metric_calls,
        progress,
    )
    reflection = LM(reflection_model, timeout=timeout, num_retries=0)

    def reflect(prompt: str | list[dict[str, Any]]) -> str:
        """Record reflection failures even when GEPA catches the exception."""
        if report["errors"]:
            raise RuntimeError("reflection stopped after a provider failure")
        try:
            return reflection(prompt)
        except Exception as error:
            report["errors"].append({"error": f"reflection failed ({type(error).__name__})"})
            raise RuntimeError("reflection provider failed") from None

    try:
        try:
            optimize(
                seed_candidate={"instructions": original_prompt},
                trainset=labeled_train,
                valset=labeled_validation,
                adapter=adapter,
                reflection_lm=reflect,
                stop_callbacks=[lambda state: bool(report["errors"])],
                reflection_prompt_template=(
                    "Improve decision instructions using general routing rules. "
                    "Keep the meaning of the fixed choices. Do not copy task text or memorize answers. "
                    "The capable probability is for choice "
                    + decision.get("apply_cutoff_to", "capable")
                    + ". Fixed choices: "
                    + json.dumps(decision.get("choices", ["capable", "efficient"]))
                    + "\nCurrent instructions:\n<curr_param>\nTraining feedback:\n<side_info>"
                    "\nReturn only the revised instructions inside a triple-backtick block."
                ),
                max_metric_calls=max_metric_calls,
                reflection_minibatch_size=min(8, len(labeled_train)),
                candidate_selection_strategy="current_best",
                skip_perfect_score=False,
                perfect_score=0,
                use_merge=False,
                val_evaluation_policy="full_eval",
                raise_on_exception=True,
                logger=QuietLogger(),
                seed=seed,
            )
        except BudgetExhausted:
            pass  # Keep the best fully evaluated candidate when the next batch will not fit.
        if report["errors"]:
            return report
        selected_prompt = min(
            adapter.validation_bce, key=lambda p: (adapter.validation_bce[p], p != original_prompt)
        )
        report["prompt"].update(
            {
                "original_validation_bce": adapter.validation_bce[original_prompt],
                "selected_validation_bce": adapter.validation_bce[selected_prompt],
                "candidate_count": len(adapter.validation_bce),
            }
        )
        report["hashes"]["selected_prompt"] = digest(selected_prompt)
        prompt_path = output_dir / "prompt.txt"
        prompt_path.write_text(selected_prompt, encoding="utf-8")
        report["artifacts"]["prompt"] = str(prompt_path.resolve())
        if objective is None:
            report["status"] = "selected"
            return report
        scores = adapter.scores(selected_prompt, validation, "Calibrating cutoff")
        original_scores = adapter.scores(original_prompt, validation, "Evaluating original")
        original = report["original_cutoff"]
        selected, count = search(validation, scores, targets, original, objective)
        report["candidate_count"] = count
        report["validation"] = {
            "original": candidate_report(validation, original_scores, original, targets, objective)
        }
        if selected is None:
            report["status"] = "infeasible"
            return report
        report["selected_cutoff"] = selected
        report["validation"]["selected"] = candidate_report(
            validation, scores, selected, targets, objective
        )
        scores = adapter.scores(selected_prompt, heldout, "Evaluating held-out")
        original_scores = adapter.scores(original_prompt, heldout, "Evaluating original held-out")
        report["heldout"] = {
            "original": candidate_report(heldout, original_scores, original, targets, objective),
            "selected": candidate_report(heldout, scores, selected, targets, objective),
        }
        report["status"] = (
            "selected"
            if all(report["heldout"]["selected"]["constraints"].values())
            else "heldout_target_miss"
        )
    except Exception as error:
        # Provider exceptions can contain credentials, prompts and raw response bodies.
        if not report["errors"]:
            report["errors"].append({"error": f"prompt tuning failed ({type(error).__name__})"})
    finally:
        report["prompt"]["metric_calls"] = adapter.metric_calls
        (output_dir / "result.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return report
