# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pairing, oracle semantics, and native CLI execution against a local judge."""

import json
import subprocess
import sys
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest

from ssim.__main__ import main
from ssim.dataset import Record, load_baseline, pair_baselines
from ssim.evaluate import evaluate
from ssim.oracle import maximum_reward, minimum_cost, reward_then_cost
from switchyard.runner import Runner


def test_pairing_and_oracles(tmp_path):
    a = [Record("one", "café", 1, 1), Record("two", "hard", 0, 1)]
    b = [Record("two", "hard", 1, 3), Record("one", "café", 1, 3)]
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps([asdict(r) for r in a], ensure_ascii=False), encoding="utf-8")
    tasks = pair_baselines({"a": load_baseline(path), "b": b})
    assert [t.task_id for t in tasks] == ["one", "two"]
    assert maximum_reward(tasks[0].outcomes) == {"a", "b"}
    assert reward_then_cost(tasks[0].outcomes) == {"a"}
    assert reward_then_cost(tasks[1].outcomes) == {"b"}
    assert minimum_cost(tasks[1].outcomes) == {"a"}
    tied = {"a": a[0], "b": a[0]}
    assert reward_then_cost(tied) == {"a", "b"}
    for invalid in ([], [a[0]], [a[0], a[0]], [Record("one", "different", 1, 1), a[1]]):
        with pytest.raises(ValueError):
            pair_baselines({"a": a, "b": invalid})


@pytest.mark.parametrize(
    "field,value",
    [
        ("task_id", ""),
        ("task_instruction", None),
        ("observed_cost", -1),
        ("observed_reward", True),
        ("observed_reward", float("nan")),
        ("observed_cost", float("inf")),
    ],
)
def test_invalid_records(field, value):
    row = asdict(Record("id", "task", 1, 1))
    row[field] = value
    with pytest.raises(ValueError):
        Record(**row)


@pytest.fixture
def judge():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(request)
            if "SLOW_TASK" in json.dumps(request):
                time.sleep(0.2)
            fail = "FAIL_REQUEST" in json.dumps(request)
            verdict = {
                "crux": "task",
                "primary_rule": "SUP-1",
                "capability_boundary": "supported",
                "p_solve": 0.1 if "HARD_TASK" in json.dumps(request) else 0.9,
            }
            if (
                request.get("response_format", {})
                .get("json_schema", {})
                .get("schema", {})
                .get("properties", {})
                .get("target")
            ):
                verdict = {
                    "target": "capable" if "HARD_TASK" in json.dumps(request) else "efficient"
                }
            payload = {
                "id": "judge",
                "model": request["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(verdict)},
                        "finish_reason": "stop",
                    }
                ],
            }
            if self.path.endswith("/decisions"):
                choice = "capable" if "HARD_TASK" in json.dumps(request) else "efficient"
                score = 0.5 if "MID_TASK" in json.dumps(request) else float(choice == "capable")
                if "LOW_TASK" in json.dumps(request):
                    score = 0.25
                if "PROMPT_TASK" in json.dumps(request.get("input")):
                    improved = "IMPROVED" in json.dumps(request.get("questions"))
                    hard = "HARD_TASK" in json.dumps(request.get("input"))
                    score = (0.9 if hard else 0.1) if improved else 0.5
                payload = {
                    "model": request["model"],
                    "answers": [
                        {
                            "type": "choice",
                            "name": "route",
                            "choice": choice,
                            "confidence": 1.0,
                            "probabilities": [
                                {
                                    "value": "capable",
                                    "probability": score,
                                },
                                {
                                    "value": "efficient",
                                    "probability": 1 - score,
                                },
                            ],
                        }
                    ],
                    "usage": {
                        "input_tokens": 2,
                        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                        "output_tokens": 1,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 3,
                    },
                }
            body = json.dumps(
                {"error": {"message": "private-provider-body"}} if fail else payload
            ).encode()
            self.send_response(400 if fail else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass

        def log_message(self, format, a=None, b=None, c=None):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def deployment(url):
    return f'''
schema_version = 1
[llm_clients.test]
format = "openai_chat"
base_url = "{url}"
max_retries = 0
[targets.judge]
id = "judge/model"
llm_client = "test"
[targets.a]
id = "a/model"
llm_client = "test"
[targets.b]
id = "b/model"
llm_client = "test"
[routes.classifier]
id = "auto"
type = "llm_classifier"
classifier_target = "judge"
weak_target = "a"
strong_target = "b"
base_threshold = 0.5
classify_trigger = "new_session"
fail_open = false
'''


@pytest.mark.parametrize(
    "mode,fail",
    [
        ("capability", False),
        ("capability", True),
        ("custom", False),
        ("decision", False),
        ("direct", False),
    ],
)
def test_native_cli(judge, tmp_path, monkeypatch, mode, fail):
    url, calls = judge
    instructions = ["easy", "HARD_TASK", "FAIL_REQUEST" if fail else "tie"]
    for target, rewards, costs in [("a", [1, 0, 0], [1, 1, 2]), ("b", [1, 1, 0], [3, 3, 2])]:
        records = [
            Record(str(i), prompt, rewards[i], costs[i]) for i, prompt in enumerate(instructions)
        ]
        (tmp_path / f"{target}.json").write_text(json.dumps([asdict(r) for r in records]))
    config = tmp_path / "routing.toml"
    source = deployment(url)
    if mode == "custom":
        source = (
            source.split("classifier_target =")[0]
            + """
mode = "custom"
models = {judge=["judge"], capable=["b"], efficient=["a"], any=["a", "b"]}
default_target = "capable"
prompt = "Select a target."
response_schema = '{"type":"object","properties":{"target":{"type":"string","enum":["capable","efficient"]}},"required":["target"],"additionalProperties":false}'
policy = {type="target_selector", selector="/target"}
"""
        )
    elif mode in ("decision", "direct"):
        monkeypatch.setenv("SSIM_TEST_KEY", "test")
        if mode == "direct":
            source = (
                source.split("classifier_target =")[0]
                + """
mode = "direct"
models = {judge=["decision"], capable=["b"], efficient=["a"], any=["a", "b"]}
default_target = "capable"
"""
            )
        else:
            source = (
                source.replace(
                    'classifier_target = "judge"', 'classifier_target = "decision"'
                ).replace("base_threshold = 0.5\n", "")
                + """
[routes.classifier.decision]
cutoff = 0.5
"""
            )
        source += f'''
[decision_clients.test]
format = "openai_decisions"
endpoint = "{url}/decisions"
api_key_env = "SSIM_TEST_KEY"
timeout_ms = 1000
[decision_targets.decision]
id = "judge/model"
decision_client = "test"
'''
    config.write_text(source)
    assert Runner.load(config).classifier_mode == ("capability" if mode == "decision" else mode)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ssim",
            "eval",
            f"a={tmp_path / 'a.json'}",
            f"b={tmp_path / 'b.json'}",
            str(config),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == int(fail), result.stderr
    assert "Evaluating [####################] 3/3" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    report = json.loads(result.stdout)
    assert report["counts"] == {
        "tasks": 3,
        "scored": 3 - int(fail),
        "errors": int(fail),
        "ties": 1,
        "accuracy_tasks": 2,
    }
    assert report["oracle_accuracy"] == 1
    assert report["complete"] is not fail
    assert report["routed"]["mean_recorded_cost_usd"] == 2
    assert report["baselines"]["a"]["mean_reward"] == pytest.approx(1 / (3 - int(fail)))
    assert report["routing_cost_usd"] is None
    assert report["routing_seconds"] > 0
    assert [c["model"] for c in calls] == ["judge/model"] * 3
    assert "private-provider-body" not in result.stdout


@pytest.mark.parametrize(
    "settings,format,rewrite",
    [
        ("extra_body = {temperature = 0.2}\n", "openai_chat", False),
        (
            'omit_body_fields = ["messages"]\n'
            'extra_body = {messages = [{role = "user", content = "REPLACED_TASK_NOT_IN_BASELINE"}]}\n',
            "openai_chat",
            True,
        ),
        (
            'extra_body = {toolConfig = {tools = [{toolSpec = {name = "lookup", '
            'inputSchema = {json = {type = "object"}}}}]}}\n',
            "amazon_converse",
            True,
        ),
    ],
    ids=["unchanged", "messages", "converse-tools"],
)
def test_eval_rejects_target_input_rewrites(judge, tmp_path, capsys, settings, format, rewrite):
    url, calls = judge
    path = tmp_path / "route.toml"
    source = deployment(url).replace(
        '[targets.a]\nid = "a/model"\nllm_client = "test"',
        '[targets.a]\nid = "a/model"\nllm_client = "answer"\n' + settings,
    )
    source += f'\n[llm_clients.answer]\nformat = "{format}"\nbase_url = "{url}"\n'
    path.write_text(source)
    for target, reward, cost in [("a", 1, 0.1), ("b", 0, 0.9)]:
        records = [
            asdict(Record(task, "ORIGINAL_TASK_" + task, reward, cost)) for task in ("a", "b")
        ]
        (tmp_path / f"{target}.json").write_text(json.dumps(records))
    args = ["eval", f"a={tmp_path / 'a.json'}", f"b={tmp_path / 'b.json'}", str(path)]
    if rewrite:
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2
        assert (
            "recorded outcomes cannot score target prompt or tool rewrites"
            in capsys.readouterr().err
        )
        assert not calls
    else:
        assert main(args) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["complete"]
        assert report["counts"]["scored"] == 2
        assert report["routed"] == {"mean_reward": 1.0, "mean_recorded_cost_usd": 0.1}


def test_route_validation_and_rewritten_input(judge, tmp_path):
    url, calls = judge
    path = tmp_path / "route.toml"
    path.write_text(
        deployment(url).replace("[targets.a]", '[targets.a]\nsystem_prompt = "changed"')
    )
    tasks = pair_baselines({"a": [Record("id", "easy", 1, 1)], "b": [Record("id", "easy", 1, 3)]})
    runner = Runner.load(path)
    report = evaluate(tasks, runner)
    assert not report["complete"]
    assert report["counts"]["scored"] == 0
    assert "rewritten" in report["results"][0]["error"]
    assert runner.usage_stats()["total"]["attempts"] == 1
    with pytest.raises(ValueError, match="baseline targets"):
        evaluate(
            pair_baselines({"x": [Record("id", "easy", 1, 1)], "y": [Record("id", "easy", 1, 3)]}),
            Runner.load(path),
        )
    path.write_text(
        deployment(url) + '\n[routes.fixed]\nid="fixed"\ntype="passthrough"\ntarget="a"\n'
    )
    with pytest.raises(ValueError, match="multiple routes"):
        Runner.load(path)
    runner = Runner.load(path, model="fixed")
    assert runner.classifier_mode is None
    decision = runner.decide(
        {
            "model": "fixed",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "easy"}]}],
        }
    )
    assert decision.selected_model_ids == ["a"]
    assert decision.response is None
    with pytest.raises(ValueError, match="LLM classifier"):
        evaluate(tasks, runner)
    assert len(calls) == 1


def test_fallback_is_an_error(judge, tmp_path):
    url, _ = judge
    path = tmp_path / "route.toml"
    path.write_text(deployment(url).replace("fail_open = false", "fail_open = true"))
    tasks = pair_baselines(
        {
            "a": [Record("ok", "easy", 1, 1), Record("bad", "FAIL_REQUEST", 0, 1)],
            "b": [Record("ok", "easy", 1, 3), Record("bad", "FAIL_REQUEST", 1, 3)],
        }
    )
    report = evaluate(tasks, Runner.load(path))
    errors = [row["error"] for row in report["results"]]
    assert errors == [None, "router fell back to its default target"]


def test_empty_selection_is_an_error():
    class EmptyRunner:
        model, targets = "auto", ["a", "b"]
        classifier_mode = "capability"

        def decide(self, request, headers=None, timeout=None):
            return SimpleNamespace(selected_model_ids=[], metadata=None)

    tasks = pair_baselines({"a": [Record("id", "easy", 1, 1)], "b": [Record("id", "easy", 1, 3)]})
    progress = []
    report = evaluate(tasks, EmptyRunner(), progress=progress.append)
    assert progress == [0, 1]
    assert report["results"][0]["error"] == "selected target has no baseline outcome"


@pytest.mark.parametrize("explicit_mode", [False, True])
def test_escalation_rejected_before_calls(judge, tmp_path, explicit_mode):
    url, calls = judge
    config = deployment(url)
    for line in (
        "base_threshold = 0.5\n",
        'classify_trigger = "new_session"\n',
        "fail_open = false\n",
    ):
        config = config.replace(line, "")
    config += "\nescalation = { confirmations = 1 }\n"
    if explicit_mode:
        config += 'mode = "escalation"\n'
    path = tmp_path / "route.toml"
    path.write_text(config)
    tasks = pair_baselines({"a": [Record("id", "easy", 1, 1)], "b": [Record("id", "easy", 1, 3)]})
    with pytest.raises(ValueError, match="escalation"):
        evaluate(tasks, Runner.load(path))
    assert calls == []


def test_decision_timeout(judge, tmp_path):
    url, _ = judge
    path = tmp_path / "route.toml"
    path.write_text(deployment(url))
    tasks = pair_baselines(
        {
            "a": [Record("id", "SLOW_TASK", 1, 1)],
            "b": [Record("id", "SLOW_TASK", 1, 3)],
        }
    )
    report = evaluate(tasks, Runner.load(path), timeout=0.05)
    assert not report["complete"]
    assert report["results"][0]["error"] == "routing timed out"
    assert report["routing_seconds"] < 1
