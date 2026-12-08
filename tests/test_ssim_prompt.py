# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt selection through GEPA and native routing, using local provider responses."""

import json
import math
from dataclasses import asdict, replace

import pytest

pytest.importorskip("gepa")
pytest.importorskip("tomlkit")

from gepa.lm import LM
from litellm.exceptions import RateLimitError, Timeout

from ssim import prompt
from ssim.__main__ import main
from ssim.dataset import Record, pair_baselines
from ssim.tune import split_tasks
from tests.test_ssim import judge as judge
from tests.test_ssim_tune import decision_route as decision_route


@pytest.fixture
def prompt_case(decision_route, monkeypatch):
    path, calls = decision_route
    path.write_text(
        path.read_text().replace("cutoff = 0.5", 'cutoff = 0.5\ninstructions = "Choose a model."')
    )
    baselines = {
        name: [
            Record(
                str(i),
                f"PROMPT_TASK_{i} {'HARD_TASK' if i % 2 else 'easy'}",
                int(name == "b" or not i % 2),
                3 if name == "b" else 1,
            )
            for i in range(15)
        ]
        for name in ("a", "b")
    }
    reflections = []

    def reflect(self, request):
        reflections.append(request)
        return "```\nIMPROVED: Select capable for hard tasks, otherwise efficient.\n```"

    monkeypatch.setattr(LM, "__call__", reflect)
    return path, calls, pair_baselines(baselines), reflections


def test_labels_and_bce():
    tasks = pair_baselines(
        {
            "a": [Record("pass", "p", 1, 1), Record("fail", "f", 0, 1), Record("tie", "t", 0, 1)],
            "b": [Record("pass", "p", 1, 3), Record("fail", "f", 1, 3), Record("tie", "t", 0, 1)],
        }
    )
    assert [prompt.oracle_label(t, "b") for t in tasks] == [0, 1, None]
    assert prompt.bce(0.8, 1) == pytest.approx(-math.log(0.8))
    assert prompt.bce(0.8, 0) == pytest.approx(-math.log(0.2))
    assert all(math.isfinite(prompt.bce(p, y)) for p in (0, 1) for y in (0, 1))


@pytest.mark.parametrize("status", ["selected", "infeasible", "heldout_target_miss", "incomplete"])
def test_prompt_cli_native_gepa(prompt_case, tmp_path, status, capsys):
    path, calls, tasks, reflections = prompt_case
    development, heldout = split_tasks(tasks, 0)
    train, validation = split_tasks(development, 0)
    # Ties stay in cost/reward metrics but never enter BCE feedback or selection.
    tied = validation[0]
    tied.outcomes["b"] = replace(tied.outcomes["a"])
    if status == "heldout_target_miss":
        for task in heldout:
            for target in task.outcomes:
                task.outcomes[target] = replace(task.outcomes[target], observed_reward=0)
    if status == "incomplete":
        task = validation[1]
        for target in task.outcomes:
            task.outcomes[target] = replace(task.outcomes[target], task_instruction="FAIL_REQUEST")
        tasks[tasks.index(task)] = replace(task, task_instruction="FAIL_REQUEST")
    for target in ("a", "b"):
        (tmp_path / f"{target}.json").write_text(
            json.dumps([asdict(t.outcomes[target]) for t in tasks])
        )
    original = path.read_bytes()
    out = tmp_path / "result"
    code = main(
        [
            "tune",
            f"a={tmp_path / 'a.json'}",
            f"b={tmp_path / 'b.json'}",
            str(path),
            "--optimize-prompt",
            "--reflection-model",
            "openai/test-reflector",
            "--max-metric-calls",
            "45",
            "--output-dir",
            str(out),
            "--objectives",
            json.dumps(
                {
                    "minimize": "mean_recorded_cost_usd",
                    "constraints": {"mean_reward": {"min": 2 if status == "infeasible" else 1}},
                }
            ),
        ]
    )
    report = json.loads((out / "result.json").read_text())
    assert report["status"] == status, report
    assert code == (status != "selected")
    assert report["prompt"]["metric_calls"] <= 45
    assert path.read_bytes() == original
    summary = capsys.readouterr().out
    assert "private-provider-body" not in summary
    assert "Iteration" not in summary
    assert set(report["split"]) == {"train", "validation", "heldout"}
    if status == "incomplete":
        assert report["errors"] and not reflections
        assert not (out / "prompt.txt").exists()
        return
    selected = (out / "prompt.txt").read_text()
    assert selected.startswith("IMPROVED")
    assert report["prompt"]["selected_validation_bce"] < report["prompt"]["original_validation_bce"]
    assert report["validation"]["original"]["counts"]["tasks"] == len(validation)
    assert report["hashes"]["selected_prompt"] == prompt.digest(selected)
    for request in reflections:
        assert any(task.task_instruction in request for task in train)
        assert all(task.task_instruction not in request for task in [*validation, *heldout])
    # Each task input is called once per prompt, including validation reused by threshold fitting.
    keys = [(json.dumps(call["input"]), json.dumps(call["questions"])) for call in calls]
    assert len(keys) == len(set(keys))
    if status == "infeasible":
        assert "heldout" not in report
        assert all(task.task_instruction not in json.dumps(calls) for task in heldout)
    else:
        assert "Validation BCE:" in summary and "selected on validation" in summary
        assert report["selected_cutoff"] == 0.5
        assert report["heldout"]["selected"]["constraints"]["mean_reward"] == (status == "selected")
        assert report["validation"]["selected"]["counts"]["ties"] == 1


def test_budget_and_original_tie(prompt_case, tmp_path, monkeypatch):
    path, calls, tasks, reflections = prompt_case
    # No improvement: the original must remain selected, including at the initial-only budget.
    monkeypatch.setattr(LM, "__call__", lambda self, request: "```\nEquivalent instructions.\n```")
    for budget in (3, 25):
        report = prompt.tune_prompt(
            tasks,
            path,
            objectives={"maximize": "mean_reward"},
            reflection_model="openai/test",
            output_dir=tmp_path / str(budget),
            max_metric_calls=budget,
        )
        assert report["status"] == "selected", report
        assert report["prompt"]["metric_calls"] <= budget
        assert (tmp_path / str(budget) / "prompt.txt").read_text() == "Choose a model."
        assert (
            report["prompt"]["selected_validation_bce"]
            == report["prompt"]["original_validation_bce"]
        )


def test_preflight_and_reflection_error(prompt_case, tmp_path, monkeypatch):
    path, calls, tasks, reflections = prompt_case
    kwargs = {
        "objectives": {"maximize": "mean_reward"},
        "reflection_model": "openai/test",
        "output_dir": tmp_path / "out",
    }
    with pytest.raises(ValueError, match="initial labeled validation"):
        prompt.tune_prompt(tasks, path, max_metric_calls=1, **kwargs)
    with pytest.raises(ValueError, match="reflection timeout"):
        prompt.tune_prompt(tasks, path, reflection_timeout=float("nan"), **kwargs)
    with pytest.raises(ValueError, match="distinct task inputs"):
        prompt.tune_prompt([replace(t, task_instruction="same") for t in tasks], path, **kwargs)
    tied_tasks = [replace(t, outcomes={"a": t.outcomes["a"], "b": t.outcomes["a"]}) for t in tasks]
    with pytest.raises(ValueError, match="non-tied"):
        prompt.tune_prompt(tied_tasks, path, **kwargs)
    source = path.read_text()
    path.write_text(source.replace('instructions = "Choose a model."\n', ""))
    with pytest.raises(ValueError, match="explicit decision.instructions"):
        prompt.tune_prompt(tasks, path, **kwargs)
    assert calls == []
    path.write_text(source)

    def fail(self, request):
        raise RuntimeError("private-provider-body and secret credential")

    monkeypatch.setattr(LM, "__call__", fail)
    report = prompt.tune_prompt(tasks, path, **kwargs)
    assert report["status"] == "incomplete"
    assert report["selected_cutoff"] is None
    assert "private-provider-body" not in json.dumps(report)
    assert report["errors"] == [{"error": "reflection failed (RuntimeError)"}]
    assert (tmp_path / "out/prompt.txt").read_text() == "Choose a model."


@pytest.mark.parametrize("reply,improve_first", [(None, False), ("```\n\n```", True)])
def test_invalid_reflection_preserves_candidate(
    prompt_case, tmp_path, monkeypatch, reply, improve_first
):
    path, calls, tasks, _ = prompt_case
    reflection_calls = []

    def reflect(self, request):
        reflection_calls.append(request)
        if improve_first and len(reflection_calls) == 1:
            return "```\nIMPROVED: Select capable for hard tasks, otherwise efficient.\n```"
        return reply

    monkeypatch.setattr(LM, "__call__", reflect)
    output = tmp_path / "out"
    report = prompt.tune_prompt(
        tasks,
        path,
        reflection_model="openai/test",
        output_dir=output,
        objectives={"maximize": "mean_reward"},
        max_metric_calls=90,
    )
    assert report["status"] == "incomplete"
    assert report["errors"] == [{"error": "reflection returned empty or missing instructions"}]
    assert len(reflection_calls) == (2 if improve_first else 1)
    assert report["prompt"]["candidate_count"] == (2 if improve_first else 1)
    saved = (output / "prompt.txt").read_text()
    assert saved.startswith("IMPROVED") if improve_first else saved == "Choose a model."
    assert report["hashes"]["selected_prompt"] == prompt.digest(saved)
    assert report["selected_cutoff"] is None and "heldout" not in report
    heldout = set(report["split"]["heldout"])
    assert all(t.task_instruction not in json.dumps(calls) for t in tasks if t.task_id in heldout)
    assert json.loads((output / "result.json").read_text()) == report


@pytest.mark.parametrize("error_type,exhaust", [(RateLimitError, False), (Timeout, True)])
def test_reflection_transient_retries(prompt_case, tmp_path, monkeypatch, error_type, exhaust):
    path, _, tasks, _ = prompt_case
    attempts, delays = [], []

    def reflect(self, request):
        attempts.append(request)
        assert self.completion_kwargs["timeout"] == 321
        assert self.num_retries == 0  # SSIM owns retries, not both layers.
        if exhaust or len(attempts) < 3:
            raise error_type(message="private-provider-body", model="test", llm_provider="openai")
        return "```\nIMPROVED: Select capable for hard tasks, otherwise efficient.\n```"

    monkeypatch.setattr(LM, "__call__", reflect)
    monkeypatch.setattr(prompt.time, "sleep", delays.append)
    output = tmp_path / "out"
    report = prompt.tune_prompt(
        tasks,
        path,
        reflection_model="openai/test",
        output_dir=output,
        timeout=10,
        reflection_timeout=321,
        max_metric_calls=25,
    )
    assert report["status"] == ("incomplete" if exhaust else "selected")
    assert len(attempts) == 3 and delays == [1, 2]
    assert "private-provider-body" not in json.dumps(report)
    assert bool(report["errors"]) == exhaust
    assert (output / "prompt.txt").exists()


def test_prompt_only_cli(prompt_case, tmp_path, monkeypatch, capsys):
    path, calls, tasks, reflections = prompt_case
    # Duplicate inputs exercise grouping through the CLI and reflection path.
    for target in ("a", "b"):
        records = [asdict(t.outcomes[target]) for t in tasks]
        records += [{**record, "task_id": f"copy-{record['task_id']}"} for record in records]
        (tmp_path / f"{target}.json").write_text(json.dumps(records))

    def no_threshold(*args, **kwargs):
        pytest.fail("prompt-only mode must not search cutoffs")

    monkeypatch.setattr(prompt, "search", no_threshold)
    output = tmp_path / "prompt-only"
    args = [
        "tune",
        f"a={tmp_path / 'a.json'}",
        f"b={tmp_path / 'b.json'}",
        str(path),
        "--mode",
        "prompt",
        "--reflection-model",
        "openai/test-reflector",
        "--reflection-timeout",
        "321",
        "--max-metric-calls",
        "45",
        "--output-dir",
        str(output),
    ]
    assert main(args) == 0
    report = json.loads((output / "result.json").read_text())
    assert report["mode"] == "prompt" and report["status"] == "selected"
    assert report["prompt"]["reflection_timeout"] == 321
    assert report["objectives"] is None and report["selected_cutoff"] is None
    assert report["prompt"]["selected_validation_bce"] < report["prompt"]["original_validation_bce"]
    assert (output / "prompt.txt").read_text().startswith("IMPROVED")
    cohorts = {
        name: {task_id.removeprefix("copy-") for task_id in ids}
        for name, ids in report["split"].items()
    }
    assert sum(len(ids) for ids in report["split"].values()) == 2 * len(tasks)
    assert cohorts["train"].isdisjoint(cohorts["validation"] | cohorts["heldout"])
    assert cohorts["validation"].isdisjoint(cohorts["heldout"])
    heldout = [t.task_instruction for t in tasks if t.task_id in cohorts["heldout"]]
    assert reflections and all(text not in request for request in reflections for text in heldout)
    assert all(text not in json.dumps(calls) for text in heldout)
    summary = capsys.readouterr().out
    assert "Prompt selected on validation" in summary and "Validation BCE:" in summary
    assert "Objective:" not in summary and "Targets met" not in summary
    count = len(calls)
    for invalid in (
        args + ["--objectives", '{"maximize":"mean_reward"}'],
        [a if a != "prompt" else "threshold" for a in args],
    ):
        with pytest.raises(SystemExit) as error:
            main(invalid)
        assert error.value.code == 2
    assert len(calls) == count


def test_gepa_selects_lower_cost_per_solve_even_with_worse_bce(prompt_case, tmp_path):
    path, _, tasks, reflections = prompt_case
    for task in tasks:
        hard = "HARD_TASK" in task.task_instruction
        task.outcomes["a"] = replace(task.outcomes["a"], observed_reward=0 if hard else 0.9)
        task.outcomes["b"] = replace(task.outcomes["b"], observed_cost=1.5 if hard else 10)

    report = prompt.tune_prompt(
        tasks,
        path,
        objectives={"minimize": "cost_per_solve_usd"},
        reflection_model="openai/test",
        output_dir=tmp_path / "ratio",
        max_metric_calls=45,
    )
    assert report["status"] == "selected", report
    assert (tmp_path / "ratio/prompt.txt").read_text().startswith("IMPROVED")
    assert any("recorded_outcomes" in request for request in reflections)
    assert report["prompt"]["original_validation_cost_per_solve_usd"] == pytest.approx(3 / 1.8)
    assert report["prompt"]["selected_validation_cost_per_solve_usd"] == pytest.approx(3.5 / 2.8)
    before, after = (report["heldout"][key]["routed"] for key in ("original", "selected"))
    assert after["total_recorded_cost_usd"] > before["total_recorded_cost_usd"]
    assert after["cost_per_solve_usd"] < before["cost_per_solve_usd"]
    # All oracle labels prefer the higher reward on B, including the expensive easy tasks.
    validation = [task for task in tasks if task.task_id in report["split"]["validation"]]
    improved_bce = sum(
        prompt.bce(0.9 if "HARD_TASK" in t.task_instruction else 0.1, 1) for t in validation
    )
    assert improved_bce / len(validation) > prompt.bce(0.5, 1)


def test_gepa_zero_solves_cannot_select_prompt(prompt_case, tmp_path):
    path, _, tasks, _ = prompt_case
    for task in tasks:
        for name, record in task.outcomes.items():
            task.outcomes[name] = replace(record, observed_reward=0, observed_cost=0)
    report = prompt.tune_prompt(
        tasks,
        path,
        objectives={"minimize": "cost_per_solve_usd"},
        reflection_model="openai/test",
        output_dir=tmp_path / "zero",
        max_metric_calls=3,
    )
    assert report["status"] == "infeasible"
    assert report["prompt"]["selected_validation_cost_per_solve_usd"] is None
    assert "prompt" not in report["artifacts"] and "heldout" not in report
