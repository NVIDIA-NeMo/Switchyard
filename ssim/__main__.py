# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a classifier from the repository checkout."""

import argparse
import json
import sys
import time
from pathlib import Path

from switchyard.runner import Runner

from .dataset import load_baseline, pair_baselines
from .evaluate import evaluate
from .oracle import ORACLES


def main(argv: list[str] | None = None) -> int:
    """Run evaluation, print its JSON report and return the exit status."""
    parser = argparse.ArgumentParser(prog="ssim")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("eval", help="evaluate paired task baselines")
    command.add_argument("baselines", nargs=2, metavar="TARGET=FILE")
    command.add_argument("routing_toml", type=Path)
    command.add_argument("--route", help="public route ID; required with multiple routes")
    command.add_argument("--oracle", choices=ORACLES, default="reward_then_cost")
    command.add_argument("--timeout", type=float, default=60.0, help="seconds per routing decision")
    args = parser.parse_args(argv)
    try:
        baselines = {}
        for value in args.baselines:
            target, separator, filename = value.partition("=")
            if not separator or not filename or target in baselines:
                raise ValueError("use two distinct TARGET=FILE baseline arguments")
            baselines[target] = load_baseline(Path(filename))
        tasks = pair_baselines(baselines)
        runner = Runner.load(args.routing_toml, model=args.route)
        started = time.monotonic()

        def progress(completed: int) -> None:
            """Refresh one terminal line; redirected stderr gets only the final count."""
            if not sys.stderr.isatty() and completed < len(tasks):
                return
            filled = 20 * completed // len(tasks)
            bar = "#" * filled + "-" * (20 - filled)
            print(
                f"\rEvaluating [{bar}] {completed}/{len(tasks)} ({time.monotonic() - started:.1f}s)",
                end="" if sys.stderr.isatty() else "\n",
                file=sys.stderr,
                flush=True,
            )

        try:
            report = evaluate(
                tasks, runner, oracle=args.oracle, timeout=args.timeout, progress=progress
            )
        finally:
            if sys.stderr.isatty():
                print(file=sys.stderr)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
