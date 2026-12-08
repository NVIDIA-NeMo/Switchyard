# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cutoff selection, native parity, and held-out evaluation without live providers."""

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from ssim import tune as tuning
from ssim.__main__ import main, print_tune_summary
from ssim.dataset import Record, pair_baselines
from switchyard.runner import Runner
from tests.test_ssim import deployment
from tests.test_ssim import judge as judge

TARGETS = {"efficient": "a", "capable": "b"}


@pytest.fixture
def decision_route(judge, tmp_path, monkeypatch):
    url, calls = judge
    monkeypatch.setenv("SSIM_TEST_KEY", "test")
    source = (
        deployment(url)
        .replace('classifier_target = "judge"', 'classifier_target = "decision"')
        .replace("base_threshold = 0.5\n", "")
    )
    source += f'''
[routes.classifier.decision]
cutoff = 0.5
[decision_clients.test]
format = "openai_decisions"
endpoint = "{url}/decisions"
api_key_env = "SSIM_TEST_KEY"
timeout_ms = 1000
[decision_targets.decision]
id = "judge/model"
decision_client = "test"
'''
    path = tmp_path / "route.toml"
    path.write_text(source, encoding="utf-8")
    return path, calls


def test_search_objectives_and_split():
    tasks = pair_baselines(
        {
            "a": [Record(str(i), "task", reward, 1) for i, reward in enumerate([1, 1, 0])],
            "b": [Record(str(i), "task", 1, 3) for i in range(3)],
        }
    )
    cases = [
        ({"minimize": "mean_recorded_cost_usd", "constraints": {"mean_reward": {"min": 1}}}, 0.6),
        ({"maximize": "mean_reward", "constraints": {"mean_recorded_cost_usd": {"max": 2}}}, 0.6),
        ({"minimize": "mean_recorded_cost_usd", "constraints": {"mean_reward": {"min": 2}}}, None),
    ]
    for objectives, expected in cases:
        selected, count = tuning.search(
            tasks, [0.1, 0.5, 0.9], TARGETS, 0.6, tuning.Objective.parse(objectives)
        )
        assert selected == expected
        assert count == 6
    # Replace the original when it costs more or misses the reward target.
    for original in (0.1, 1.0):
        selected, _ = tuning.search(
            tasks, [0.1, 0.5, 0.9], TARGETS, original, tuning.Objective.parse(cases[0][0])
        )
        assert selected == 0.5
    train, heldout = tuning.split_tasks(tasks, 0)
    assert tuning.split_tasks(list(reversed(tasks)), 0) == (train, heldout)
    assert len(train) == 2 and len(heldout) == 1
    assert {task.task_id for task in train}.isdisjoint(task.task_id for task in heldout)
    for invalid in (
        {},
        {"minimize": "accuracy"},
        {"maximize": "mean_reward", "constraints": {"mean_reward": {"min": float("nan")}}},
    ):
        with pytest.raises(ValueError):
            tuning.Objective.parse(invalid)


def test_native_cutoff_parity(decision_route):
    path, calls = decision_route
    source = path.read_text(encoding="utf-8")
    for cutoff in (0, 0.5, 1):
        path.write_text(source.replace("cutoff = 0.5", f"cutoff = {cutoff}"), encoding="utf-8")
        runner = Runner.load(path)
        for score, instruction in ((0, "easy"), (0.5, "MID_TASK"), (1, "HARD_TASK")):
            outcome = runner.decide(
                {"messages": [{"role": "user", "content": [{"type": "text", "text": instruction}]}]}
            )
            assert outcome.selected_model_ids[0] == tuning.selections([score], cutoff, TARGETS)[0]
    assert len(calls) == 9


def test_summary_cutoff_round_trip(capsys):
    original, selected = 0.987654321, 0.1234564
    print_tune_summary(
        {
            "status": "selected",
            "objectives": {"maximize": "mean_reward"},
            "original_cutoff": original,
            "selected_cutoff": selected,
            "errors": [],
        }
    )
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("Cutoff:"))
    assert float(line.split()[1]) == original
    copied = float(line.split()[3])
    assert copied == selected
    assert tuning.selections([selected], copied, TARGETS) == [TARGETS["efficient"]]


@pytest.mark.parametrize("status", ["selected", "infeasible", "heldout_target_miss", "incomplete"])
def test_tune_cli(decision_route, tmp_path, status, capsys, monkeypatch):
    path, calls = decision_route
    # Infer the decision judge and its default cutoff from the target.
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "[routes.classifier.decision]\ncutoff = 0.5\n", ""
        ),
        encoding="utf-8",
    )
    a = [Record(str(i), "HARD_TASK", 0, 1) for i in range(5)]
    b = [Record(str(i), "HARD_TASK", 1, 3) for i in range(5)]
    train, heldout = tuning.split_tasks(pair_baselines({"a": a, "b": b}), 0)
    i = int(train[0].task_id)
    a[i] = Record(str(i), "MID_TASK", 0, 1)
    b[i] = Record(str(i), "MID_TASK", 1, 3)
    i = int(heldout[0].task_id)
    a[i] = Record(str(i), "LOW_TASK", 0, 1)
    b[i] = Record(str(i), "LOW_TASK", int(status != "heldout_target_miss"), 3)
    if status == "incomplete":
        i = int(train[0].task_id)
        a[i] = Record(str(i), "FAIL_REQUEST", 0, 1)
        b[i] = Record(str(i), "FAIL_REQUEST", 1, 3)
    objectives = {
        "minimize": "mean_recorded_cost_usd",
        "constraints": {"mean_reward": {"min": 2 if status == "infeasible" else 1}},
    }
    for name, records in (("a", a), ("b", b)):
        (tmp_path / f"{name}.json").write_text(
            json.dumps([asdict(record) for record in records]), encoding="utf-8"
        )
    original = path.read_bytes()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ssim",
            "tune",
            f"b={tmp_path / 'b.json'}",
            f"a={tmp_path / 'a.json'}",
            str(path),
            "--mode",
            "threshold",
            "--json",
            "--objectives",
            json.dumps(objectives),
        ],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.stdout, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == status, result.stderr
    assert set(report["split"]) == {"train", "heldout"}
    assert result.returncode == int(status != "selected")
    assert report["setting_path"] == ["routes", "classifier", "decision", "cutoff"]
    assert "excludes judge cost" in report["cost_scope"]
    assert len(calls) == (4 if status in ("infeasible", "incomplete") else 5)
    assert all(call["model"] == "judge/model" for call in calls)
    assert path.read_bytes() == original
    assert "Trial" not in result.stderr
    monkeypatch.setattr(tuning, "tune", lambda *args, **kwargs: report)
    assert (
        main(
            [
                "tune",
                f"a={tmp_path / 'a.json'}",
                f"b={tmp_path / 'b.json'}",
                str(path),
                "--objectives",
                json.dumps(objectives),
            ]
        )
        == result.returncode
    )
    summary = capsys.readouterr().out
    assert "Routing TOML unchanged" in summary
    assert "task_id" not in summary
    assert len(summary.splitlines()) < 15
    if status in ("selected", "heldout_target_miss"):
        assert "0.6 -> 0.0 (selected on train)" in summary
        assert "Train" in summary and "Held-out" in summary
        assert ("Missed" in summary) == (status == "heldout_target_miss")
        assert report["selected_cutoff"] == 0
        assert report["candidate_count"] == 4  # Held-out score 0.25 never enters the grid.
        assert report["original_cutoff"] == 0.6
        assert "LOW_TASK" in json.dumps(calls[-1])
        assert report["heldout"]["original"]["routed"]["mean_reward"] == 0
        assert report["train"]["selected"]["routed"]["mean_reward"] == 1
        assert report["heldout"]["selected"]["constraints"]["mean_reward"] == (status == "selected")
    elif status == "incomplete":
        assert "Incomplete evaluation" in summary
        assert "Errors: 1" in summary
        assert report["selected_cutoff"] is None
        assert report["errors"]
        assert "private-provider-body" not in result.stdout
    else:
        assert "No cutoff met the train targets" in summary


def test_tune_preflight_and_missing_score(decision_route, monkeypatch):
    path, calls = decision_route
    tasks = pair_baselines(
        {name: [Record(str(i), "easy", 1, 1) for i in range(2)] for name in ("a", "b")}
    )
    source = path.read_text(encoding="utf-8")
    for invalid, message in (
        (
            source.replace('classifier_target = "decision"', 'classifier_target = "judge"').replace(
                "[routes.classifier.decision]\ncutoff = 0.5\n", "base_threshold = 0.5\n"
            ),
            "LLM-as-judge tuning is not supported yet",
        ),
        (
            source.replace("[targets.b]", '[targets.b]\nsystem_prompt = "changed"'),
            "recorded outcomes cannot score target prompt or tool rewrites",
        ),
        (
            source.replace(
                'classify_trigger = "new_session"', 'classify_trigger = "every_request"'
            ),
            'whole-task baselines require classify_trigger = "new_session"',
        ),
        (
            source.replace('classify_trigger = "new_session"\n', ""),
            'whole-task baselines require classify_trigger = "new_session"',
        ),
    ):
        path.write_text(invalid, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            tuning.tune(tasks, path, objectives={"maximize": "mean_reward"})
    assert calls == []
    path.write_text(source, encoding="utf-8")
    collect = tuning.collect

    def missing_score(*args, **kwargs):
        rows, signals = collect(*args, **kwargs)
        signals[0].pop("capable_score")
        return rows, signals

    monkeypatch.setattr(tuning, "collect", missing_score)
    report = tuning.tune(tasks, path, objectives={"maximize": "mean_reward"})
    assert report["status"] == "incomplete"
    assert report["selected_cutoff"] is None
    assert report["errors"][0]["error"] == "decision model returned no valid probability/cutoff"
    assert len(calls) == 1


def test_cost_per_solve_constraints_and_heldout(decision_route, capsys):
    path, calls = decision_route
    tasks = pair_baselines(
        {
            "a": [Record(str(i), "HARD_TASK", 0.5, 0) for i in range(5)],
            "b": [Record(str(i), "HARD_TASK", 1, 2) for i in range(5)],
        }
    )
    objective = {"minimize": "cost_per_solve_usd"}
    free = tuning.tune(tasks, path, objectives=objective)
    assert free["status"] == "selected"
    assert free["heldout"]["selected"]["routed"]["cost_per_solve_usd"] == 0

    constrained = tuning.tune(
        tasks, path, objectives={**objective, "constraints": {"mean_reward": {"min": 0.9}}}
    )
    assert constrained["status"] == "selected"
    assert constrained["heldout"]["selected"]["routed"]["cost_per_solve_usd"] == 2

    _, (heldout,) = tuning.split_tasks(tasks, 0)
    for name in heldout.outcomes:
        heldout.outcomes[name] = Record(heldout.task_id, "HARD_TASK", 0, 1)
    miss = tuning.tune(tasks, path, objectives=objective)
    assert miss["status"] == "heldout_target_miss"
    assert miss["heldout"]["selected"]["routed"]["cost_per_solve_usd"] is None
    print_tune_summary(miss)
    summary = capsys.readouterr().out
    assert "Cost/solve (USD)" in summary and "n/a" in summary

    heldout.outcomes["a"] = Record(heldout.task_id, "HARD_TASK", 2, 1)
    count = len(calls)
    with pytest.raises(ValueError, match="between 0 and 1"):
        tuning.tune(tasks, path, objectives=objective)
    assert len(calls) == count
