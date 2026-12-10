# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run `ssim tune cache-penalty` end to end on one synthetic Stage session."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_tune_cache_penalty_reports_each_limit_without_the_native_extension(tmp_path):
    # Every reply has 500 tokens. Every prompt has 20,000 tokens, except the last one:
    # that prompt shrinks to 4,000, as it does after a context compaction. After each
    # model's first call, `small` reads 18,700 prompt tokens from its cache and `large`
    # reads 91.25% of its prompt from its cache.
    # Calls are numbered from 0. Call 9 moves from `small` to `large`. The nine calls
    # before it give the check the history it needs: three calls and two returns on
    # `large`, and three stays on `small`. Calls 10 and 11 stay on `large`.
    order = ["large", "small", "small", "large", "small", "small", "large", "small", "small"]
    calls = []
    for index, model in enumerate([*order, "large", "large", "large"]):
        prompt = 4_000 if index == 11 else 20_000
        cached = 0 if index < 2 else prompt * 73 // 80 if model == "large" else 18_700
        calls.append(
            {
                "t": float(index),
                "target": "capable" if model == "large" else "efficient",
                "conf": 0.6,
                "model": model,
                "usage": {"input": prompt, "cached": cached, "written": 0, "output": 500},
            }
        )
    session = {"label": "check-off", "session": "s1", "complete": True, "calls": calls}
    (tmp_path / "histories.jsonl").write_text(json.dumps(session) + "\n", encoding="utf-8")
    small = {"input": 1, "output": 1, "cache_read": 0, "cache_write": 1}
    config = {
        "histories": "histories.jsonl",
        "label_prefix": "",
        "models": {"capable": "large", "efficient": "small"},
        "prices": {"small": small, "large": {kind: 10 * rate for kind, rate in small.items()}},
        "limits": [1.2, 1.25],
        "drop": 1,
        "rescue": 0,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    # A `None` entry in `sys.modules` makes every import of that module fail.
    script = (
        "import runpy, sys\n"
        "sys.modules['switchyard'] = sys.modules['switchyard_rust'] = None\n"
        f"sys.argv = ['ssim', 'tune', 'cache-penalty', {str(tmp_path / 'config.json')!r}]\n"
        "runpy.run_module('ssim', run_name='__main__')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    arms = json.loads(result.stdout)["arms"]

    # With the check off, the report has the recorded bill. `large` bills 0.205 for its
    # first call, 0.0225 for each call with a 20,000-token prompt after it, and 0.0085
    # for the last call. `small` bills 0.0205 for its first call and 0.0018 for each of
    # five more.
    recorded = {
        "cost_per_session": 0.333,
        "sessions_changed": 0,
        "calls_changed": 0,
        "blocked_to_capable": 0,
        "blocked_to_efficient": 0,
    }
    # The move on call 9 bills 2,250 tokens. A stay's tokens bill 1,800 at the same
    # rates, so the cache penalty is exactly 1.25. A limit of 1.2 blocks the move, and
    # `small` serves call 9 for 0.0018. With `drop` at 1, `small` also serves call 10.
    # The shrunken prompt makes call 11 a hard override, so `large` serves it.
    blocked = {
        "cost_per_session": 0.2916,
        "sessions_changed": 1,
        "calls_changed": 2,
        "blocked_to_capable": 1,
        "blocked_to_efficient": 0,
    }
    # A limit of 1.25 equals the penalty, so the move goes through.
    assert arms.keys() == {"off", "1.2", "1.25"}
    for name, expected in (("off", recorded), ("1.2", blocked), ("1.25", recorded)):
        assert arms[name] == pytest.approx(expected), name


def test_tune_help_lists_nested_subcommands_and_rejects_unknown():
    help_result = subprocess.run(
        [sys.executable, "-m", "ssim", "tune", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "{decision,cache-penalty}" in help_result.stdout

    bad_result = subprocess.run(
        [sys.executable, "-m", "ssim", "tune", "unknown"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_result.returncode == 2
    assert "invalid choice: 'unknown'" in bad_result.stderr
