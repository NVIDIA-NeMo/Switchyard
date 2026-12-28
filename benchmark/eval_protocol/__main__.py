"""Calculate a routing comparison from local files."""

import argparse
import json
from pathlib import Path

from benchmark.eval_protocol.metrics import build_report
from benchmark.eval_protocol.schema import RequestCosts, Setup, read_trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    report = parser.add_subparsers(required=True).add_parser("report")
    report.add_argument("--setup", required=True, type=Path)
    report.add_argument("--trials", required=True, type=Path)
    report.add_argument("--request-costs", type=Path, help="JSON array of observed cost summaries")
    report.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        setup = Setup(**json.loads(args.setup.read_text(encoding="utf-8")))
        costs = []
        if args.request_costs:
            rows = json.loads(args.request_costs.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                raise ValueError("request costs must be a JSON array")
            costs = [RequestCosts(**row) for row in rows]
        result = build_report(setup, read_trials(args.trials), costs).to_json()
        args.out.write_text(result, encoding="utf-8")
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
