import json
import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from benchmark.eval_protocol.metrics import build_report
from benchmark.eval_protocol.schema import RequestCosts, Setup, Trial, read_trials

FIXTURE = Path(__file__).parent / "fixtures/eval_protocol"


@pytest.fixture
def example():
    return Setup(**json.loads((FIXTURE / "setup.json").read_text())), read_trials(
        FIXTURE / "trials.jsonl"
    )


def test_hand_calculated_report(example):
    setup, trials = example
    report = build_report(setup, trials)
    assert report.to_json() == build_report(setup, trials[::-1]).to_json()
    assert len(trials) == 12 and report.runs_per_arm == 2
    assert report.request_costs == ()
    for name in ["example", "all"]:
        points = {point.label: point for point in report.panel(name).points}
        assert (points["A"].score, points["A"].cost_usd) == (0.5, 1)
        assert (points["B"].score, points["B"].cost_usd) == (0.5, 3)
        assert (points["router"].score, points["router"].cost_usd) == (0.75, 2)
        assert (points["Random 50/50"].score, points["Random 50/50"].cost_usd) == (0.5, 2)
        assert (points["A pass@2"].score, points["A pass@2"].cost_usd) == (0.5, 2)
        assert [point.label for point in report.panel(name).frontier] == ["A"]
        delta = next(
            row for row in report.paired if row.benchmark == name and row.label == "router"
        )
        assert (delta.reference, delta.score_delta, delta.score_delta_se, delta.cost_ratio) == (
            "A",
            0.25,
            0.25,
            2,
        )
        assert next(row.cost_by_model for row in report.spend if row.benchmark == name) == {
            "A": 0.5,
            "B": 1.5,
        }
    for row in report.headroom:
        assert (row.best_single, row.cross_fit, row.look_ahead_1, row.look_ahead_k) == (
            "A",
            0.5,
            0.5,
            0.5,
        )


def test_single_repeat_paired_comparison(example):
    setup, trials = example
    report = build_report(replace(setup, repeats=[1]), [row for row in trials if row.run == 1])
    for panel in report.panels:
        assert [p.label for p in panel.points if p.group == "look_ahead_oracle"] == [
            "Look-ahead, 1 run"
        ]
        assert not any(p.group in ("pass_at_k", "cross_fit_oracle") for p in panel.points)
    for row in report.headroom:
        assert row.look_ahead_1 == row.look_ahead_k == 0.5
        assert row.cross_fit is None and row.cross_fit_se is None
    deltas = [row for row in report.paired if row.label == "router"]
    assert len(deltas) == 2
    assert all((row.score_delta, row.score_delta_se, row.cost_ratio) == (0.5, 0.5, 2) for row in deltas)


def test_matched_fixture_cli(tmp_path):
    fixture = FIXTURE / "matched"
    output = tmp_path / "report.json"
    subprocess.run(
        [sys.executable, "-S", "-m", "benchmark.eval_protocol", "report",
         "--setup", str(fixture / "setup.json"), "--trials", str(fixture / "trials.jsonl"),
         "--request-costs", str(fixture / "request-costs.json"), "--out", str(output)],
        check=True,
    )
    report = json.loads(output.read_text())
    assert report["runs_per_arm"] == 1
    for panel in report["panels"]:
        arms = [p for p in panel["points"] if p["group"] in ("model", "strategy")]
        assert panel["tasks"] == 4 and len(arms) == 2
        assert all(p["score"] == 0.5 and p["cost_usd"] is None for p in arms)
    assert len(report["paired"]) == 2
    for pair in report["paired"]:
        assert [pair[key] for key in ("task_wins", "task_losses", "task_ties")] == [1, 1, 2]
        assert pair["score_delta"] == 0 and pair["cost_ratio"] is None
    assert [(r["arm"], r["observed_usd"], r["priced_requests"], r["missing_requests"])
            for r in report["request_costs"]] == [("baseline", 3, 6, 2), ("handoff", 3.5, 9, 1)]


def test_validate_request_costs(example):
    setup, trials = example
    row = RequestCosts("example", "A", 0, 4, None)
    with pytest.raises(ValueError, match="contradict complete"):
        build_report(setup, trials, [row])
    trials = [replace(trial, cost_usd=None) for trial in trials]
    for invalid in (replace(row, arm="unknown"), replace(row, priced_requests=-1),
                    replace(row, observed_usd=0), replace(row, priced_requests=1)):
        with pytest.raises(ValueError):
            build_report(setup, trials, [invalid])
    with pytest.raises(ValueError, match="duplicate"):
        build_report(setup, trials, [row, row])
    zero = replace(row, priced_requests=1, observed_usd=0)
    assert build_report(setup, trials, [zero]).request_costs == (zero,)
    assert build_report(setup, trials, [row]).request_costs == (row,)


def test_completed_failure_retains_cost_and_denominator(example):
    setup, trials = example
    trials[-2] = replace(trials[-2], status="failed", score=0)
    report = build_report(setup, trials)
    router = next(point for point in report.panel("example").points if point.label == "router")
    assert (router.score, router.cost_usd) == (0.5, 2)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda rows: [row for row in rows if row.task_id != "red"], "missing 6.*red"),
        (lambda rows: [row for row in rows if row.arm != "router"], "missing 4.*router"),
        (lambda rows: rows[:-1], "missing 1.*blue.*router.*2"),
        (lambda rows: [*rows, rows[0]], "duplicate trial.*red.*A.*1"),
        (lambda rows: [replace(rows[0], run=3), *rows[1:]], "unexpected trial.*red.*A.*3"),
        (lambda rows: [replace(rows[0], status="failed"), *rows[1:]], "failures must score zero"),
        (lambda rows: [replace(rows[0], cost_usd=-1), *rows[1:]], "invalid USD cost"),
    ],
)
def test_invalid_comparison_is_not_reported(example, change, message):
    setup, trials = example
    with pytest.raises(ValueError, match=message):
        build_report(setup, change(trials))


@pytest.mark.parametrize("cost, split", [(None, {}), (3, {}), (3, {"B": 1})])
def test_missing_prices_do_not_reduce_score_coverage(example, cost, split):
    setup, trials = example
    trials[-2] = replace(trials[-2], cost_usd=cost, cost_by_model=split)
    report = build_report(setup, trials)
    router = next(point for point in report.panel("all").points if point.label == "router")
    assert router.score == 0.75
    assert router.cost_usd == (None if cost is None else 2)
    assert not report.spend


def test_cross_fit_does_not_score_on_its_selection_repeat():
    patterns = list(product((0, 1), repeat=2))
    tasks = [str(index) for index in range(16)]
    setup = Setup({"coin": tasks}, {"A": "model", "B": "model"}, [0, 1], "coin flip", "$1/flip")
    trials = [
        Trial("coin", task, arm, "model", run, score, 1)
        for task, pair in zip(tasks, product(patterns, repeat=2), strict=True)
        for arm, scores in zip(setup.arms, pair, strict=True)
        for run, score in enumerate(scores)
    ]
    points = {point.label: point for point in build_report(setup, trials).panel("coin").points}
    assert points["Look-ahead, 1 run"].score == 0.75
    assert points["Look-ahead, 2 runs"].score == 11 / 16
    assert points["Cross-fit, 1 prior run"].score == 0.5
    assert points["A pass@2"].score == 0.75


def test_pool_weights_benchmarks_not_tasks(example):
    setup, trials = example
    setup = replace(setup, benchmarks={**setup.benchmarks, "small": ["blue"]})
    trials += [replace(row, benchmark="small", score=0) for row in trials if row.task_id == "blue"]
    report = build_report(setup, trials)
    router = next(point for point in report.panel("all").points if point.label == "router")
    assert router.score == 0.375
    assert router.score_se is None


def test_report_cli_without_site_packages(tmp_path, example):
    setup, trials = example
    path = tmp_path / "report.json"
    inputs = tmp_path / "trials.jsonl"
    inputs.write_bytes((FIXTURE / "trials.jsonl").read_bytes())
    command = [
        sys.executable,
        "-S",
        "-m",
        "benchmark.eval_protocol",
        "report",
        "--setup",
        str(FIXTURE / "setup.json"),
        "--trials",
        str(inputs),
        "--out",
        str(path),
    ]
    subprocess.run(command, check=True)
    expected = build_report(setup, trials).to_json()
    assert path.read_text() == expected
    inputs.write_text("")
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2 and "missing 12 trial(s)" in result.stderr
    assert path.read_text() == expected
