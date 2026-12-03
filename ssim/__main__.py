# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate and tune routing from the repository checkout."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from switchyard.runner import Runner

from .dataset import load_baseline, pair_baselines
from .evaluate import evaluate
from .oracle import ORACLES


def print_tune_summary(report: dict[str, Any]) -> None:
    """Show the selected cutoff and its results on each split."""
    statuses = {
        "selected": "Targets met on both splits",
        "heldout_target_miss": "Held-out target missed; keeping the training cutoff",
        "infeasible": "No cutoff met the training targets",
        "incomplete": "Incomplete evaluation",
    }
    print(f"\nResult: {statuses[report['status']]}")
    objectives = report["objectives"]
    labels = {"mean_reward": "mean reward", "mean_recorded_cost_usd": "cost/task (USD)"}
    direction = "minimize" if "minimize" in objectives else "maximize"
    print(f"Objective: {direction} {labels[objectives[direction]]}")
    for metric, bounds in objectives.get("constraints", {}).items():
        bound, value = next(iter(bounds.items()))
        print(f"Target: {labels[metric]} {'>=' if bound == 'min' else '<='} {value:g}")
    selected = report["selected_cutoff"]
    if selected is not None:
        print(f"Cutoff: {report['original_cutoff']:g} -> {selected:g} (selected on training)")
        print("\nOriginal -> selected:")
        print(f"{'Split':<12} {'Tasks':>5}  {'Mean reward':>18}  {'Cost/task (USD)':>22}  Targets")
        for key, label in (("development", "Training"), ("heldout", "Held-out")):
            if key not in report:
                continue
            before, after = (report[key][name] for name in ("original", "selected"))
            reward = (
                f"{before['routed']['mean_reward']:.3f} -> {after['routed']['mean_reward']:.3f}"
            )
            cost = (
                f"{before['routed']['mean_recorded_cost_usd']:.4f} -> "
                f"{after['routed']['mean_recorded_cost_usd']:.4f}"
            )
            checks = after["constraints"]
            target = ("Met" if all(checks.values()) else "Missed") if checks else "None set"
            print(f"{label:<12} {after['counts']['tasks']:>5}  {reward:>18}  {cost:>22}  {target}")
    if report["errors"]:
        print(f"Errors: {len(report['errors'])}. First error: {report['errors'][0]['error']}")
    print("\nCosts exclude judge calls. Routing TOML unchanged.")


def main(argv: list[str] | None = None) -> int:
    """Run the selected workflow and print its results."""
    parser = argparse.ArgumentParser(prog="ssim")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("eval", help="evaluate paired task baselines")
    tuning = commands.add_parser("tune", help="tune a decision-model cutoff")
    for command in (evaluation, tuning):
        command.add_argument("baselines", nargs=2, metavar="TARGET=FILE")
        command.add_argument("routing_toml", type=Path)
        command.add_argument("--route", help="public route ID; required with multiple routes")
        command.add_argument(
            "--timeout", type=float, default=60.0, help="seconds per routing decision"
        )
    evaluation.add_argument("--oracle", choices=ORACLES, default="reward_then_cost")
    tuning.add_argument("--mode", choices=["threshold"], default="threshold")
    tuning.add_argument(
        "--objectives", required=True, help="JSON reward/cost objective and constraints"
    )
    tuning.add_argument("--seed", type=int, default=0, help="seed for the 80/20 task split")
    tuning.add_argument("--json", action="store_true", help="print the full JSON report")
    args = parser.parse_args(argv)
    try:
        baselines = {}
        for value in args.baselines:
            target, separator, filename = value.partition("=")
            if not separator or not filename or target in baselines:
                raise ValueError("use two distinct TARGET=FILE baseline arguments")
            baselines[target] = load_baseline(Path(filename))
        tasks = pair_baselines(baselines)
        started = time.monotonic()
        label = "Evaluating" if args.command == "eval" else "Collecting scores"

        def progress(completed: int) -> None:
            """Refresh one terminal line; redirected stderr gets only the final count."""
            if not sys.stderr.isatty() and completed < len(tasks):
                return
            filled = 20 * completed // len(tasks)
            bar = "#" * filled + "-" * (20 - filled)
            print(
                f"\r{label} [{bar}] {completed}/{len(tasks)} ({time.monotonic() - started:.1f}s)",
                end="" if sys.stderr.isatty() else "\n",
                file=sys.stderr,
                flush=True,
            )

        try:
            if args.command == "eval":
                report = evaluate(
                    tasks,
                    Runner.load(args.routing_toml, model=args.route),
                    oracle=args.oracle,
                    timeout=args.timeout,
                    progress=progress,
                )
                success = report["complete"]
            else:
                # Tuning dependencies are optional; evaluation does not import them.
                try:
                    import optuna

                    from .tune import tune
                except ModuleNotFoundError:
                    raise ValueError(
                        "install tuning dependencies with: uv sync --group tune"
                    ) from None
                optuna.logging.set_verbosity(optuna.logging.WARNING)
                report = tune(
                    tasks,
                    args.routing_toml,
                    objectives=json.loads(args.objectives),
                    route=args.route,
                    timeout=args.timeout,
                    seed=args.seed,
                    progress=progress,
                )
                success = report["status"] == "selected"
        finally:
            if sys.stderr.isatty():
                print(file=sys.stderr)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.command == "tune" and not args.json:
        print_tune_summary(report)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
