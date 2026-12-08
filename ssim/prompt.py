# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimize decision instructions and calibrate a routing cutoff."""

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import tomlkit
from gepa.api import optimize
from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from gepa.lm import LM
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from litellm.exceptions import (
    APIConnectionError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)

from switchyard.runner import Runner

from .dataset import Task
from .evaluate import has_solve_rates, validate
from .oracle import reward_then_cost
from .tune import (
    Objective,
    candidate_report,
    collect_scores,
    load_route,
    score_candidate,
    search,
    split_tasks,
)

Progress = Callable[[str, int, int], None]


def split_prompt_tasks(tasks: list[Task], seed: int) -> tuple[list[Task], list[Task]]:
    """Keep identical task inputs together when splitting prompt cohorts."""
    groups: dict[str, list[Task]] = {}
    for task in sorted(tasks, key=lambda task: task.task_id):
        groups.setdefault(task.task_instruction, []).append(task)
    left, right = split_tasks([group[0] for group in groups.values()], seed)
    return (
        [task for representative in left for task in groups[representative.task_instruction]],
        [task for representative in right for task in groups[representative.task_instruction]],
    )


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
        solve_objective: Objective | None,
    ) -> None:
        self.source, self.route_key, self.model = source, route_key, model
        self.targets, self.report, self.timeout = targets, report, timeout
        self.budget, self.progress, self.metric_calls = budget, progress, 0
        self.validation_ids = {task.task_id for task in validation}
        self.solve_objective = solve_objective
        self.validation_ranks: dict[str, tuple[float, float] | None] = {}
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
        """Score probabilities by oracle agreement or by the best feasible routing cutoff."""
        if self.metric_calls + len(batch) > self.budget:
            raise BudgetExhausted
        self.metric_calls += len(batch)
        prompt = candidate["instructions"]
        scores = self.scores(prompt, batch, "Optimizing prompt")
        if self.solve_objective is not None:
            cutoff, _ = search(
                batch, scores, self.targets, self.report["original_cutoff"], self.solve_objective
            )
            rank = None
            if cutoff is not None:
                rank = self.solve_objective.rank(
                    score_candidate(batch, scores, cutoff, self.targets, solve_rates=True)
                )
            # GEPA averages its scores. A ratio of totals is a single batch metric.
            fitness = 1 / (1 + rank[0]) if rank is not None else 0.0
            fitnesses = [fitness] * len(batch)
        else:
            losses = []
            for task, score in zip(batch, scores, strict=True):
                label = oracle_label(task, self.targets["capable"])
                assert label is not None
                losses.append(bce(score, label))
            rank = (sum(losses) / len(losses), 0.0)
            fitnesses = [-loss for loss in losses]
        if {task.task_id for task in batch} == self.validation_ids:
            self.validation_ranks[prompt] = rank
        return EvaluationBatch(
            outputs=scores, scores=fitnesses, trajectories=batch if capture_traces else None
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[Task, float],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        """Expose training task feedback without task IDs or held-out records."""
        examples = []
        for task, score in zip(eval_batch.trajectories or [], eval_batch.outputs, strict=True):
            feedback: dict[str, Any] = {
                "capable_target": self.targets["capable"],
                "efficient_target": self.targets["efficient"],
                "instruction": "Improve general routing rules. Do not copy tasks or memorize answers.",
            }
            if self.solve_objective:
                feedback["recorded_outcomes"] = {
                    target: {"solve_rate": r.observed_reward, "cost_usd": r.observed_cost}
                    for target, r in task.outcomes.items()
                }
            else:
                feedback["preferred_target"] = next(iter(reward_then_cost(task.outcomes)))
            examples.append(
                {
                    "Inputs": task.task_instruction,
                    "Generated Outputs": {"capable_probability": score},
                    "Feedback": feedback,
                }
            )
        return {"instructions": examples}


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
    reflection_timeout: float = 300.0,
    seed: int = 0,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Select instructions on validation and evaluate a frozen prompt and cutoff on held-out tasks."""
    objective = Objective.parse(objectives) if objectives is not None else None
    solve_objective = objective if objective and objective.metric == "cost_per_solve_usd" else None
    solve_rates = has_solve_rates(tasks, explicit=solve_objective is not None)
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
    if not math.isfinite(reflection_timeout) or reflection_timeout <= 0:
        raise ValueError("reflection timeout must be finite and positive")
    if len({task.task_instruction for task in tasks}) < 3:
        raise ValueError("prompt tuning requires at least three distinct task inputs")
    development, heldout = split_prompt_tasks(tasks, seed)
    train, validation = split_prompt_tasks(development, seed)
    fit_train, fit_validation = train, validation
    if solve_objective is None:
        fit_train, fit_validation = (
            [task for task in cohort if oracle_label(task, targets["capable"]) is not None]
            for cohort in (train, validation)
        )
        if not fit_train or not fit_validation:
            raise ValueError("prompt training and validation each require a non-tied oracle task")
    if type(max_metric_calls) is not int or max_metric_calls < len(fit_validation):
        cohort_name = "validation" if solve_objective else "labeled validation"
        raise ValueError(f"max-metric-calls must cover the initial {cohort_name} set")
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
            "reflection_timeout": reflection_timeout,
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
        fit_validation,
        report,
        timeout,
        max_metric_calls,
        progress,
        solve_objective,
    )
    reflection = LM(reflection_model, timeout=reflection_timeout, num_retries=0)

    def reflect(prompt: str | list[dict[str, Any]]) -> str:
        """Record reflection failures even when GEPA catches the exception."""
        if report["errors"]:
            raise RuntimeError("reflection stopped after a provider failure")
        for attempt in range(3):
            try:
                response = reflection(prompt)
                break
            except Exception as error:
                if attempt < 2 and isinstance(
                    error,
                    (
                        Timeout,
                        RateLimitError,
                        APIConnectionError,
                        InternalServerError,
                        ServiceUnavailableError,
                    ),
                ):
                    time.sleep(2**attempt)
                    continue
                report["errors"].append({"error": f"reflection failed ({type(error).__name__})"})
                raise RuntimeError("reflection provider failed") from None
        # Validate before GEPA parses the reply; its parse-error fallback would call
        # the provider again and silently discard the failed rewrite.
        if (
            not isinstance(response, str)
            or not InstructionProposalSignature.output_extractor(response)[
                "new_instruction"
            ].strip()
        ):
            report["errors"].append({"error": "reflection returned empty or missing instructions"})
            raise RuntimeError("invalid reflection rewrite")
        return response

    def save_prompt() -> str | None:
        """Save the best feasible prompt with a full validation score."""
        ranks = adapter.validation_ranks
        selected_prompt = min(
            (p for p in ranks if ranks[p] is not None),
            key=lambda p: (ranks[p], p != original_prompt),
            default=None,
        )
        metric = "cost_per_solve_usd" if solve_objective else "bce"
        for name, prompt in (("original", original_prompt), ("selected", selected_prompt)):
            rank = ranks.get(prompt) if prompt is not None else None
            report["prompt"][f"{name}_validation_{metric}"] = rank[0] if rank else None
        report["prompt"]["candidate_count"] = len(ranks)
        if selected_prompt is None:
            return None
        report["hashes"]["selected_prompt"] = digest(selected_prompt)
        prompt_path = output_dir / "prompt.txt"
        prompt_path.write_text(selected_prompt, encoding="utf-8")
        report["artifacts"]["prompt"] = str(prompt_path.resolve())
        return selected_prompt

    try:
        try:
            optimize(
                seed_candidate={"instructions": original_prompt},
                trainset=fit_train,
                valset=fit_validation,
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
                    + (
                        f" Minimize total recorded cost divided by total solves under objective {json.dumps(objectives)}."
                        if solve_objective
                        else ""
                    )
                    + "\nCurrent instructions:\n<curr_param>\nTraining feedback:\n<side_info>"
                    "\nReturn only the revised instructions inside a triple-backtick block."
                ),
                max_metric_calls=max_metric_calls,
                reflection_minibatch_size=min(8, len(fit_train)),
                candidate_selection_strategy="current_best",
                acceptance_criterion="improvement_or_equal"
                if solve_objective
                else "strict_improvement",
                skip_perfect_score=False,
                perfect_score=1 if solve_objective else 0,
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
        selected_prompt = save_prompt()
        if objective is None:
            report["status"] = "selected"
            return report
        original_scores = adapter.scores(original_prompt, validation, "Evaluating original")
        scores = (
            adapter.scores(selected_prompt, validation, "Calibrating cutoff")
            if selected_prompt is not None
            else original_scores
        )
        original = report["original_cutoff"]
        selected, count = search(validation, scores, targets, original, objective)
        report["candidate_count"] = count
        report["validation"] = {
            "original": candidate_report(
                validation, original_scores, original, targets, objective, solve_rates=solve_rates
            )
        }
        if selected is None or selected_prompt is None:
            report["status"] = "infeasible"
            return report
        report["selected_cutoff"] = selected
        report["validation"]["selected"] = candidate_report(
            validation, scores, selected, targets, objective, solve_rates=solve_rates
        )
        scores = adapter.scores(selected_prompt, heldout, "Evaluating held-out")
        original_scores = adapter.scores(original_prompt, heldout, "Evaluating original held-out")
        report["heldout"] = {
            "original": candidate_report(
                heldout, original_scores, original, targets, objective, solve_rates=solve_rates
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
    except Exception as error:
        # Provider exceptions can contain credentials, prompts and raw response bodies.
        if not report["errors"]:
            report["errors"].append({"error": f"prompt tuning failed ({type(error).__name__})"})
    finally:
        if adapter.validation_ranks and "candidate_count" not in report["prompt"]:
            save_prompt()
        report["prompt"]["metric_calls"] = adapter.metric_calls
        (output_dir / "result.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return report
