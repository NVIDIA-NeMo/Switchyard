# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate and tune routing from the repository checkout."""

import argparse
import json
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import Any

from .cache_sweep import sweep_cache
from .dataset import load_baseline, pair_baselines
from .oracle import ORACLES


def print_tune_summary(report: dict[str, Any]) -> None:
    """Show the selected cutoff and its results on each split."""
    prompt_only = report.get("mode") == "prompt"
    selection_split = "validation" if "prompt" in report else "train"
    statuses = {
        "selected": "Prompt selected on validation"
        if prompt_only
        else "Targets met on both splits",
        "heldout_target_miss": f"Held-out target missed; keeping the {selection_split} cutoff",
        "infeasible": f"No cutoff met the {selection_split} targets",
        "incomplete": "Incomplete evaluation",
    }
    print(f"\nResult: {statuses[report['status']]}")
    objectives = report["objectives"]
    labels = {"mean_reward": "mean reward", "mean_recorded_cost_usd": "cost/task (USD)"}
    if objectives is not None:
        direction = "minimize" if "minimize" in objectives else "maximize"
        print(f"Objective: {direction} {labels[objectives[direction]]}")
        for metric, bounds in objectives.get("constraints", {}).items():
            bound, value = next(iter(bounds.items()))
            print(f"Target: {labels[metric]} {'>=' if bound == 'min' else '<='} {value:g}")
    prompt = report.get("prompt", {})
    if "selected_validation_bce" in prompt:
        print(
            f"Validation BCE: {prompt['original_validation_bce']:.4f} -> "
            f"{prompt['selected_validation_bce']:.4f}"
        )
    selected = report["selected_cutoff"]
    if selected is not None:
        print(f"Cutoff: {report['original_cutoff']} -> {selected} (selected on {selection_split})")
        print("\nOriginal -> selected:")
        print(f"{'Split':<12} {'Tasks':>5}  {'Mean reward':>18}  {'Cost/task (USD)':>22}  Targets")
        for key, label in ((selection_split, selection_split.title()), ("heldout", "Held-out")):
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
        if "prompt" in report.get("artifacts", {}):
            print("Saved the best fully evaluated prompt; the run is incomplete.")
    for name, path in report.get("artifacts", {}).items():
        print(f"{name.title()}: {path}")
    if prompt_only:
        print("\nRouting TOML and cutoff unchanged.")
    else:
        print("\nCosts exclude judge and reflection calls. Routing TOML unchanged.")


def _run_cache_penalty(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Replay recorded Stage sessions at each max_cache_penalty limit."""
    try:
        print(json.dumps(sweep_cache(args.config), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


def _run_paired_workflow(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Run paired-baseline evaluation or decision-model tuning."""
    if args.command == "tune":
        uses_prompt = args.optimize_prompt or args.mode == "prompt"
        if args.mode == "prompt" and args.objectives is not None:
            parser.error("--mode prompt optimizes BCE and does not accept --objectives")
        if args.mode == "threshold" and args.objectives is None:
            parser.error("--mode threshold requires --objectives")
        if uses_prompt and (not args.reflection_model or not args.output_dir):
            parser.error("prompt tuning requires --reflection-model and --output-dir")
        if not uses_prompt and (
            args.reflection_model
            or args.output_dir
            or args.max_metric_calls != 1000
            or args.reflection_timeout != 300.0
        ):
            parser.error("prompt options require --mode prompt or --optimize-prompt")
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
                from .evaluate import evaluate, load_runner

                runner, _ = load_runner(args.routing_toml, args.route)
                report = evaluate(
                    tasks,
                    runner,
                    oracle=args.oracle,
                    timeout=args.timeout,
                    progress=progress,
                )
                success = report["complete"]
            else:
                try:
                    from .tune import tune
                except ModuleNotFoundError as error:
                    if error.name != "tomli":
                        raise
                    raise ValueError("install Python 3.10 TOML support with: uv sync") from None
                workflow: Callable[..., dict[str, Any]] = tune
                options: dict[str, Any] = {"progress": progress}
                if uses_prompt:
                    try:
                        import litellm  # noqa: F401 - Validate optional dependencies before model calls.

                        from .prompt import tune_prompt
                    except ModuleNotFoundError:
                        raise ValueError(
                            "install prompt tuning dependencies with: uv sync --group ssim-prompt"
                        ) from None
                    workflow = tune_prompt

                    def prompt_progress(phase: str, completed: int, total: int) -> None:
                        if not sys.stderr.isatty() and completed < total:
                            return
                        filled = 20 * completed // total
                        print(
                            f"\r{phase} [{'#' * filled}{'-' * (20 - filled)}] {completed}/{total}",
                            end="" if sys.stderr.isatty() else "\n",
                            file=sys.stderr,
                            flush=True,
                        )

                    options = {
                        "reflection_model": args.reflection_model,
                        "reflection_timeout": args.reflection_timeout,
                        "output_dir": args.output_dir,
                        "max_metric_calls": args.max_metric_calls,
                        "progress": prompt_progress,
                    }
                objectives = json.loads(args.objectives) if args.objectives is not None else None
                # LiteLLM can print diagnostics during reflection, even after a successful retry.
                with redirect_stdout(sys.stderr) if uses_prompt and args.json else nullcontext():
                    report = workflow(
                        tasks,
                        args.routing_toml,
                        objectives=objectives,
                        route=args.route,
                        timeout=args.timeout,
                        seed=args.seed,
                        **options,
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


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level SSIM parser with nested tune subcommands."""
    parser = argparse.ArgumentParser(prog="ssim")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("eval", help="evaluate paired task baselines")
    tuning = commands.add_parser(
        "tune", help="tune a decision model or Stage's cache-penalty limit"
    )
    tune_commands = tuning.add_subparsers(dest="tune_command", required=True)
    decision = tune_commands.add_parser("decision", help="tune a decision-model prompt or cutoff")
    cache_penalty = tune_commands.add_parser(
        "cache-penalty",
        help="sweep Stage's max_cache_penalty limit over recorded sessions",
        description=(
            "Replay recorded Stage sessions with the cache-aware check off and at each "
            "max_cache_penalty limit, and print the estimated cost as JSON. The command "
            "calls no model. The JSON config must have exactly these keys: histories (a "
            "JSONL file), label_prefix, models, prices (USD per million tokens), limits, "
            "drop, and rescue. A relative histories path starts at the config file's "
            "directory. docs/tuning/ssim.md explains each key."
        ),
    )
    cache_penalty.add_argument("config", type=Path, metavar="CONFIG.json")
    cache_penalty.set_defaults(dispatch=_run_cache_penalty)
    for command in (evaluation, decision):
        command.add_argument("baselines", nargs=2, metavar="TARGET=FILE")
        command.add_argument("routing_toml", type=Path)
        command.add_argument("--route", help="public route ID; required with multiple routes")
        command.add_argument(
            "--timeout", type=float, default=60.0, help="seconds per routing decision"
        )
        command.set_defaults(dispatch=_run_paired_workflow)
    evaluation.add_argument("--oracle", choices=ORACLES, default="reward_then_cost")
    decision.add_argument("--mode", choices=["threshold", "prompt"], default="threshold")
    decision.add_argument(
        "--objectives",
        help="JSON reward/cost objective and constraints; required for threshold mode",
    )
    decision.add_argument("--seed", type=int, default=0, help="seed for the 80/20 task split")
    decision.add_argument("--json", action="store_true", help="print the full JSON report")
    decision.add_argument(
        "--optimize-prompt", action="store_true", help="optimize instructions before the cutoff"
    )
    decision.add_argument(
        "--reflection-model", help="GEPA/LiteLLM model used to rewrite instructions"
    )
    decision.add_argument(
        "--reflection-timeout",
        type=float,
        default=300.0,
        help="seconds per reflection attempt (default: 300; up to two transient retries)",
    )
    decision.add_argument(
        "--max-metric-calls",
        type=int,
        default=1000,
        help="prompt evaluation budget; excludes final calibration and held-out calls",
    )
    decision.add_argument(
        "--output-dir", type=Path, help="new directory for prompt.txt and result.json"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the selected workflow and print its results."""
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch: Callable[[argparse.Namespace, argparse.ArgumentParser], int] = args.dispatch
    return dispatch(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
