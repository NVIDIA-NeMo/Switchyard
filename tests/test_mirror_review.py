# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler

import pytest

CLI = Path(__file__).resolve().parents[1] / "examples/mirror-review/mirror_review.py"
TRACE = "example-trace"
PROJECT = "example-project"
TERMINAL_STATUS = "switchyard.response.terminal_status"


def run(*args, env=None):
    return subprocess.run(
        [sys.executable, str(CLI), *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
    )


def span(id, *, name="chat", parent=None, role=None, outcome=None, **fields):
    attrs = fields.pop("attributes", {})
    if role:
        attrs.setdefault(TERMINAL_STATUS, "completed")
        attrs.update({"switchyard.call_role": role, "gen_ai.request.model": f"model-{role}"})
    if outcome:
        attrs["switchyard.mirror.outcome"] = outcome
    return {"id": id, "name": name, "parent_id": parent, "attributes": attrs, **fields}


@pytest.fixture
def pair():
    history = [{"type": "function_call_output", "output": "private-history"}]
    tool = {"type": "function_call", "name": "read", "arguments": '{"b":2,"a":1}'}
    return [
        span(
            "p1",
            role="primary",
            outcome="admitted",
            input={"model": "strong", "input": history},
            output=[tool],
        ),
        span("a1", name="switchyard.mirror", parent="p1", outcome="ok"),
        span(
            "m1",
            role="mirror",
            parent="a1",
            input={"model": "cheap", "input": history},
            output=[dict(tool, arguments='{ "a": 1, "b": 2 }')],
        ),
    ]


def fixture(tmp_path, spans):
    file = tmp_path / "trace.json"
    file.write_text(json.dumps({"trace_id": TRACE, "observations": spans}))
    return file


def report(*args, env=None):
    result = run(*args, env=env)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_pairs_by_parent_and_reports_coverage(tmp_path, pair):
    rows = pair + [
        span("p2", role="primary", outcome="admitted"),
        span("a2", name="switchyard.mirror", parent="p2", outcome="timeout"),
        span("p3", role="primary", outcome="admitted"),
        span("a3", name="switchyard.mirror", parent="p3", outcome="provider_state"),
        span("p4", role="primary", outcome="overloaded"),
        span("p5", role="primary", outcome="admitted"),
        span("a5", name="switchyard.mirror", parent="p5", outcome="error"),
        span("p6", role="primary", outcome="admitted"),
        span("m6", role="mirror", parent="p6"),
        span("p7", role="primary", outcome="admitted"),
        span("a7", name="switchyard.mirror", parent="p7", outcome="ok"),
        span("m7a", role="mirror", parent="a7"),
        span("m7b", role="mirror", parent="a7"),
        span("p8", role="primary", outcome="admitted"),
        span("a8", name="switchyard.mirror", parent="p8", outcome="ok"),
        span("m8", role="mirror", parent="a8"),
    ]
    result = report("--json-file", fixture(tmp_path, rows[::-1]))
    assert result["coverage"] == {
        "paired": 2,
        "timeout": 1,
        "skipped": 1,
        "overloaded": 1,
        "failed": 1,
        "missing_telemetry": 1,
        "ambiguous": 1,
    }
    assert result["unlinked_mirror_observations"] == ["m6"]
    assert result["turns"][0]["mirror"]["id"] == "m1"
    assert result["turns"][-1]["mirror"]["id"] == "m8"
    assert "private-history" not in json.dumps(result)
    assert all("content" not in turn for turn in result["turns"])


@pytest.fixture
def parallel_pair(pair):
    primary, attempt, mirror = pair
    attempt["attributes"].update(selected_target="qwen")
    mirror["attributes"]["gen_ai.request.model"] = "qwen-model"
    primary.update(
        start_time="2026-12-14T00:00:00Z",
        end_time="2026-12-14T00:00:02Z",
        cost={"total": 0.03},
    )
    for index, model, target, status in [
        (2, "luna-model", "luna", "ok"),
        (3, "other-model", "other", "overloaded"),
    ]:
        pair.append(
            span(
                f"a{index}",
                name="switchyard.mirror",
                parent="p1",
                outcome=status,
                attributes={"selected_target": target, "gen_ai.request.model": model},
            )
        )
        if status == "ok":
            alternate = deepcopy(mirror)
            alternate.update(id=f"m{index}", parent_id=f"a{index}")
            alternate["attributes"]["gen_ai.request.model"] = model
            alternate["output"][0]["arguments"] = '{"a": 5}'
            pair.append(alternate)
    for row in pair[1:]:
        row.update(start_time=primary["start_time"], end_time=primary["end_time"])
    return pair


def test_parallel_alternatives_scan_content_and_ledger(tmp_path, parallel_pair):
    path = fixture(tmp_path, parallel_pair)
    source = ["--json-file", path]
    result = report(*source, "--scan")
    assert result["coverage"] == {"paired": 2, "overloaded": 1}
    (turn,) = result["turns"]
    assert turn["primary"]["id"] == "p1"
    alts = {row["mirror_target"]: row for row in turn["mirror_alternatives"]}
    assert alts["qwen"]["agreement"] == "same"
    assert alts["luna"]["agreement"] == "different"
    assert alts["other"]["mirror_model"] == "other-model" and "mirror" not in alts["other"]
    assert [row["mirror_attempt_id"] for row in result["shortlist"]] == ["a2"]
    assert "private-history" not in json.dumps(result)
    assert result["metrics"]["primary"]["cost"] == {"count": 1, "total": 0.03}
    assert result["bucket_summary"][0]["primary_cost_total"] == 0.03

    ledger = tmp_path / "reviews.jsonl"
    select = [*source, "--content-turn", "p1"]
    missing = run(*select, "--ledger", ledger, "--record-verdict", "both_reasonable")
    assert missing.returncode == 1 and "--mirror-attempt" in missing.stderr and not ledger.exists()
    for attempt, verdict in [
        ("a1", "primary_preferred"),
        ("a2", "mirror_preferred"),
        ("a1", "both_reasonable"),
    ]:
        result = report(
            *select, "--mirror-attempt", attempt, "--ledger", ledger, "--record-verdict", verdict
        )
        alts = result["turns"][0]["mirror_alternatives"]
        assert [row["mirror_attempt_id"] for row in alts if "content" in row] == [attempt]
    summary = report("--summarize-ledger", ledger)
    assert summary["unique_turns"] == 1 and summary["unique_pairs"] == 2
    assert summary["overall"]["turns"] == 1 and summary["overall"]["pairs"] == 2
    assert summary["overall"]["verdicts"] == {"both_reasonable": 1, "mirror_preferred": 1}
    assert summary["overall"]["primary_cost_total"] == 0.03
    assert {row["mirror_model"] for row in summary["by_model_pair"]} == {"qwen-model", "luna-model"}


@pytest.mark.parametrize("side,status", [(0, "incomplete"), (2, "incomplete"), (2, None)])
def test_terminal_status_is_required_for_comparison(tmp_path, pair, side, status):
    if status is None:
        pair[side]["attributes"].pop(TERMINAL_STATUS)
    else:
        pair[side]["attributes"][TERMINAL_STATUS] = status
    pair[2]["output"][0]["arguments"] = '{"a":5}'
    source = ["--json-file", fixture(tmp_path, pair)]
    overview = report(*source)
    assert overview["coverage"] == {"paired": 1}
    assert overview["turns"][0]["comparison_status"] == (status or "unknown")

    scanned = report(*source, "--scan")
    assert scanned["evidence_coverage"]["comparable"] == 0
    assert not scanned["shortlist"] and not scanned["bucket_summary"]
    assert "agreement" not in scanned["turns"][0]

    selected = report(*source, "--content-turn", "p1")["turns"][0]["content"]
    assert "tool_proposals" not in selected and "visible_text" not in selected
    timeline = report(*source, "--timeline", f"{TRACE}:p1", "--scan")
    assert "incomplete_comparison_evidence" in timeline["gaps"]
    assert not timeline["first_observed_divergence"]


def test_incomplete_mirror_does_not_disqualify_sibling(tmp_path, parallel_pair):
    parallel_pair[4]["attributes"][TERMINAL_STATUS] = "incomplete"
    result = report("--json-file", fixture(tmp_path, parallel_pair), "--scan")
    alts = {row["mirror_attempt_id"]: row for row in result["turns"][0]["mirror_alternatives"]}
    assert alts["a1"]["agreement"] == "same"
    assert alts["a2"]["comparison_status"] == "incomplete" and "agreement" not in alts["a2"]
    assert result["evidence_coverage"]["comparable"] == 1
    assert not result["shortlist"]


@pytest.mark.parametrize(
    "case",
    [
        "overloaded",
        "failed",
        "incomplete",
        "unknown",
        "mismatched",
        "missing_output",
        "bad_tool",
        "bad_message",
    ],
)
def test_quality_verdict_requires_evidence_for_selected_attempt(tmp_path, parallel_pair, case):
    attempt, mirror = parallel_pair[3:5]
    if case == "failed":
        attempt["attributes"]["switchyard.mirror.outcome"] = "error"
    elif case == "incomplete":
        mirror["attributes"][TERMINAL_STATUS] = "incomplete"
    elif case == "unknown":
        mirror["attributes"].pop(TERMINAL_STATUS)
    elif case == "mismatched":
        mirror["input"] = {"model": "cheap", "input": "different history"}
    elif case == "missing_output":
        mirror.pop("output")
    elif case == "bad_tool":
        mirror["output"][0]["arguments"] = "not json"
    elif case == "bad_message":
        mirror["output"].append({"type": "message", "content": [{"type": "output_text"}]})
    attempt_id = "a3" if case == "overloaded" else "a2"
    file = fixture(tmp_path, parallel_pair)
    ledger = tmp_path / "reviews.jsonl"
    selection = ["--json-file", file, "--content-turn", "p1", "--mirror-attempt"]
    selected = report(*selection, attempt_id)["turns"][0]["mirror_alternatives"]
    assert any(alt["mirror_attempt_id"] == attempt_id and "content" in alt for alt in selected)
    for verdict in ("primary_preferred", "mirror_preferred", "both_reasonable"):
        rejected = run(*selection, attempt_id, "--ledger", ledger, "--record-verdict", verdict)
        assert rejected.returncode == 1 and attempt_id in rejected.stderr
        assert "insufficient_evidence" in rejected.stderr and not ledger.exists()
    report(*selection, "a1", "--ledger", ledger, "--record-verdict", "both_reasonable")
    prior = ledger.read_bytes()
    rejected = run(
        *selection, attempt_id, "--ledger", ledger, "--record-verdict", "both_reasonable"
    )
    assert rejected.returncode == 1 and ledger.read_bytes() == prior
    report(*selection, attempt_id, "--ledger", ledger, "--record-verdict", "insufficient_evidence")
    summary = report("--summarize-ledger", ledger)
    assert summary["unique_pairs"] == 2
    assert summary["overall"]["verdicts"] == {"both_reasonable": 1}
    assert summary["overall"]["quality_exclusions"] == {"insufficient_evidence": 1}
    assert "private-history" not in ledger.read_text(encoding="utf-8")


@pytest.mark.parametrize("target", [None, "qwen"])
def test_parallel_attempts_require_distinct_target_identity(tmp_path, parallel_pair, target):
    parallel_pair[3]["attributes"]["selected_target"] = target
    result = report("--json-file", fixture(tmp_path, parallel_pair), "--scan")
    assert result["coverage"] == {"ambiguous": 1}
    assert result["evidence_coverage"]["checked_pairs"] == 0


@pytest.mark.parametrize(
    "message_fields",
    [
        {},
        {"content": ""},
        {"content": [None]},
        {"content": [{}]},
        {"content": [{"type": "output_text"}]},
        {"content": [{"type": "output_text", "text": 0}]},
        {"content": [{"type": "refusal"}]},
        {"content": [{"type": "refusal", "refusal": None}]},
    ],
)
def test_malformed_message_prevents_comparison(tmp_path, pair, message_fields):
    pair[2]["output"].append({"type": "message", **message_fields})
    result = report("--json-file", fixture(tmp_path, pair), "--content-turn", "p1")
    turn = result["turns"][0]
    assert turn["content"]["mirror_output"]["state"] == "malformed"
    assert result["evidence_coverage"]["comparable"] == 0
    assert "agreement" not in turn
    assert turn["quality_exclusion"] == "outputs_unavailable"


@pytest.mark.parametrize("item", [{}, {"type": 1}, {"type": ""}, {"type": " "}])
def test_invalid_output_type_blocks_agreement_and_verdict(tmp_path, pair, item):
    pair[0]["output"] = []
    pair[2]["output"] = [item]
    file = fixture(tmp_path, pair)
    turn = report("--json-file", file, "--scan")["turns"][0]
    assert turn["mirror"]["capture"]["output"]["state"] == "malformed"
    assert "agreement" not in turn
    ledger = tmp_path / "reviews.jsonl"
    selection = ["--json-file", file, "--content-turn", "p1"]
    rejected = run(*selection, "--ledger", ledger, "--record-verdict", "both_reasonable")
    assert rejected.returncode == 1 and "insufficient_evidence" in rejected.stderr
    assert not ledger.exists()


@pytest.mark.parametrize(
    "content,visible_text",
    [
        ([], "none"),
        ([{"type": "output_text", "text": ""}], "same"),
        ([{"type": "refusal", "refusal": ""}], "same"),
    ],
)
def test_valid_empty_message_is_comparable(tmp_path, pair, content, visible_text):
    for side in (0, 2):
        pair[side]["output"] = [{"type": "message", "content": content}]
    turn = report("--json-file", fixture(tmp_path, pair), "--content-turn", "p1")["turns"][0]
    assert turn["content"]["visible_text"] == visible_text
    assert turn["agreement"] == "same"
    assert turn["quality_exclusion"] is None


def test_arguments_compared_as_json_and_history_is_opt_in(tmp_path, pair):
    file = fixture(tmp_path, pair)
    result = report("--json-file", file, "--content-turn", "p1")
    content = result["turns"][0]["content"]
    assert content["input_parity"] == "match_except_model"
    assert content["tool_proposals"] == "same"
    assert content["contains_tool_results"] is True
    assert "private-history" not in json.dumps(result)
    result = report("--json-file", file, "--content-turn", "p1", "--include-input")
    assert "private-history" in json.dumps(result["turns"][0]["content"]["shared_input"])


@pytest.mark.parametrize(
    "case", ["missing", "size_limit", "different", "malformed", "no_model", "changed_tool"]
)
def test_does_not_guess_about_missing_or_different_evidence(tmp_path, pair, case):
    if case == "missing":
        pair[2].pop("input")
        pair[2].pop("output")
    elif case == "size_limit":
        pair[2].pop("output")
        pair[2]["attributes"]["switchyard.output.value.omitted"] = "size_limit"
    elif case == "different":
        pair[2]["input"]["input"] = "other"
    elif case == "malformed":
        pair[2]["output"][0]["arguments"] = "broken json"
    elif case == "no_model":
        pair[2]["input"].pop("model")
    elif case == "changed_tool":
        pair[2]["output"][0]["arguments"] = '{"a":2}'
    content = report("--json-file", fixture(tmp_path, pair), "--content-turn", "p1")["turns"][0][
        "content"
    ]
    assert content["input_parity"] == {
        "missing": "unverified",
        "different": "different",
        "no_model": "unverified",
    }.get(case, "match_except_model")
    assert content.get("tool_proposals") == {
        "malformed": "unverified",
        "changed_tool": "different",
    }.get(case)
    if case == "size_limit":
        assert content["mirror_output"]["state"] == "size_limit"
    if case == "changed_tool":
        proposals = content["mirror_output"]["tool_calls"]
        assert proposals["value"][0]["arguments"] == {"a": 2}
        assert proposals["truncated"] is False


@pytest.fixture
def langfuse(pair, monkeypatch):
    monkeypatch.syspath_prepend(str(CLI.parent))
    from trace_sources import timestamp

    requests = []
    rows = [
        {
            "id": item["id"],
            "name": item["name"],
            "parentObservationId": item["parent_id"],
            "projectId": PROJECT,
            "traceId": TRACE,
            "metadata": json.dumps(
                {f"attributes.{key}": value for key, value in item["attributes"].items()}
            ),
            "input": json.dumps(item.get("input")),
            "output": item.get("output"),
        }
        for item in pair[::-1]
    ]
    for index in range(2, 6):
        rows.extend(
            dict(
                row,
                id=row["id"].replace("1", str(index)),
                parentObservationId=(row["parentObservationId"] or "").replace("1", str(index))
                or None,
            )
            for row in rows[:3]
        )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path)
            query = {key: values[0] for key, values in parse_qs(path.query).items()}
            requests.append((path.path, query, self.headers.get("Authorization")))
            if self.server.redirect:
                self.send_response(302)
                self.send_header("Location", self.server.redirect)
                self.end_headers()
                return
            data = [
                row
                for row in self.server.rows
                if not query.get("traceId") or row["traceId"] == query["traceId"]
            ]
            if "toStartTime" in query:
                end = timestamp(query["toStartTime"])
                data = [r for r in data if timestamp(r["startTime"]) < end]
            if "fromStartTime" in query:
                start = timestamp(query["fromStartTime"])
                data = [r for r in data if timestamp(r["startTime"]) >= start]
            if not query.get("traceId") and "filter" in query and not self.server.ignore_filter:
                for f in json.loads(query["filter"]):
                    assert (f["type"], f["column"], f["operator"]) == (
                        "stringObject",
                        "metadata",
                        "=",
                    )
                    data = [
                        r for r in data if json.loads(r["metadata"]).get(f["key"]) == f["value"]
                    ]
            if "io" in query["fields"]:
                ids = json.loads(query["filter"])[0]["value"]
                selected = [row for row in data if row["id"] in ids]
                if self.server.ignore_filter:
                    selected.append(rows[1])  # Attempt span was not requested.
                response = {"data": selected, "meta": {"cursor": None}}
            elif "toStartTime" in query:
                start = int(query.get("cursor", "0"))
                end = start + 2
                response = {
                    "data": data[start:end],
                    "meta": {"cursor": str(end) if end < len(data) else None},
                }
            elif "cursor" in query:
                response = {"data": data[1:], "meta": {"cursor": None}}
            else:
                response = {"data": data[:1], "meta": {"cursor": "next"}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.rows = rows
        server.redirect = None
        server.ignore_filter = False
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server, requests
        finally:
            server.shutdown()
            thread.join()


def langfuse_env(server):
    return dict(
        os.environ,
        LANGFUSE_BASE_URL=f"http://127.0.0.1:{server.server_port}",
        LANGFUSE_PUBLIC_KEY="public",
        LANGFUSE_SECRET_KEY="secret",
    )


@pytest.mark.parametrize(
    "base_url, bypass_proxy",
    [
        ("http://localhost", True),
        ("http://127.0.0.1", True),
        ("http://[::1]", True),
        ("https://langfuse.example.invalid", False),
    ],
)
def test_langfuse_opener_policy(monkeypatch, base_url, bypass_proxy):
    monkeypatch.syspath_prepend(str(CLI.parent))
    import trace_sources

    monkeypatch.setenv("LANGFUSE_BASE_URL", base_url)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "test-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "test-secret")
    build = MagicMock()
    monkeypatch.setattr(trace_sources, "build_opener", build)
    response = build.return_value.open.return_value.__enter__.return_value
    response.read.return_value = b'{"data": [], "meta": {}}'

    assert trace_sources.turn_trace_ids(PROJECT, "session", "turn") == []
    handlers = build.call_args.args
    assert any(isinstance(handler, trace_sources._NoRedirect) for handler in handlers)
    proxies = [handler.proxies for handler in handlers if isinstance(handler, ProxyHandler)]
    assert proxies == ([{}] if bypass_proxy else [])


def test_adapter_matches_local_file_and_only_fetches_selected_io(tmp_path, pair, langfuse):
    server, requests = langfuse
    args = [
        "--langfuse",
        f"https://ui.example.invalid/project/{PROJECT}/traces/{TRACE}",
        "--project",
        PROJECT,
    ]
    env = langfuse_env(server)
    rows = [
        dict(
            row,
            id=f"{row['id'][0]}{index}",
            parent_id=f"{row['parent_id'][0]}{index}" if row["parent_id"] else None,
        )
        for index in range(1, 6)
        for row in pair
    ]
    file = fixture(tmp_path, rows)
    assert report(*args, env=env) == report("--json-file", file)
    assert len(requests) == 2
    assert all("io" not in query["fields"] for _, query, _ in requests)
    requests.clear()
    opts = ["--content-turn", "p1", "--include-input"]
    assert report(*args, *opts, env=env) == report("--json-file", file, *opts)
    assert len(requests) == 3
    assert json.loads(requests[-1][1]["filter"])[0]["value"] == ["m1", "p1"]
    assert all(
        path == "/api/public/v2/observations" and auth == "Basic cHVibGljOnNlY3JldA=="
        for path, _, auth in requests
    )
    requests.clear()
    assert report(*args, "--scan", env=env) == report("--json-file", file, "--scan")
    batches = [
        json.loads(query["filter"])[0]["value"]
        for _, query, _ in requests
        if "io" in query["fields"]
    ]
    assert [len(batch) for batch in batches] == [8, 2]
    assert {span_id for batch in batches for span_id in batch} == {
        f"{role}{i}" for role in ("p", "m") for i in range(1, 6)
    }


def test_scan_rejects_io_outside_batch(langfuse):
    server, _ = langfuse
    server.ignore_filter = True
    result = run("--langfuse", TRACE, "--project", PROJECT, "--scan", env=langfuse_env(server))
    assert result.returncode == 1
    assert "did not honor the content selection" in result.stderr
    assert not result.stdout


def test_rejects_wrong_project_and_credential_redirect(langfuse):
    server, requests = langfuse
    env = langfuse_env(server)
    bad = run(
        "--langfuse",
        f"https://ui.example.invalid/project/other/traces/{TRACE}",
        "--project",
        PROJECT,
        env=env,
    )
    assert bad.returncode == 1 and not requests
    server.redirect = env["LANGFUSE_BASE_URL"] + "/redirect-target"
    redirected = run("--langfuse", TRACE, "--project", PROJECT, env=env)
    assert redirected.returncode == 1 and "HTTP 302" in redirected.stderr
    assert len(requests) == 1


def test_scan_prioritizes_actions_without_printing_content(tmp_path, pair):
    def text(value):
        return [{"type": "message", "content": [{"type": "output_text", "text": value}]}]

    def tool(name):
        return [{"type": "function_call", "name": name, "arguments": '{"path":"private-path"}'}]

    rows = []
    for i, (a, b) in enumerate(
        [
            (text("private-text-a"), text("private-text-b")),
            (tool("private-tool"), tool("write")),
            (text("private-final-answer"), tool("private-tool")),
            (tool("private-tool"), tool("private-tool")),
        ]
    ):
        rows.extend(
            [
                dict(pair[0], id=f"p{i}", output=a),
                dict(pair[1], id=f"a{i}", parent_id=f"p{i}"),
                dict(pair[2], id=f"m{i}", parent_id=f"a{i}", output=b),
            ]
        )
    result = report("--json-file", fixture(tmp_path, rows), "--scan")
    assert result["evidence_coverage"] == {
        "scope": "trace",
        "paired": 4,
        "checked_pairs": 4,
        "verified_inputs": 4,
        "both_outputs_available": 4,
        "comparable": 4,
    }
    assert result["shortlist_candidates"] == 3
    assert [candidate["primary_id"] for candidate in result["shortlist"]] == ["p1", "p2", "p0"]
    assert result["shortlist"][0]["reasons"] == [
        "only_one_proposed_file_changes",
        "different_tool_types_names_or_order",
    ]
    assert result["shortlist"][1]["roles_proposing_tools"] == ["mirror"]
    assert "private-" not in json.dumps(result)
    assert all("content" not in turn for turn in result["turns"])


def test_missing_inputs_reported_separately_from_output_coverage(tmp_path, pair):
    pair[0].pop("input")
    pair[0]["attributes"].update(
        {
            "switchyard.input.value.omitted": "size_limit",
            "switchyard.input.value.size_bytes": 665000,
        }
    )
    pair[2]["output"][0]["arguments"] = '{"path":"private-argument"}'
    file = fixture(tmp_path, pair)
    overview = report("--json-file", file)
    assert overview["evidence_coverage"]["verified_inputs"] is None
    assert overview["turns"][0]["primary"]["capture"]["input"] == {
        "state": "size_limit",
        "reason": "size_limit",
        "size_bytes": 665000,
    }
    assert overview["turns"][0]["mirror"]["capture"]["input"] == {"state": "not_checked"}
    scanned = report("--json-file", file, "--scan")
    assert scanned["evidence_coverage"] == {
        "scope": "trace",
        "paired": 1,
        "checked_pairs": 1,
        "verified_inputs": 0,
        "both_outputs_available": 1,
        "comparable": 0,
    }
    assert scanned["shortlist"] == []
    selected = report("--json-file", file, "--content-turn", "p1", "--include-input")
    assert "shared_input" not in selected["turns"][0]["content"]
    assert "private-argument" not in json.dumps(selected)


def test_large_matched_request_and_output_preview_are_bounded(tmp_path, pair):
    history = "private-large-request" * 33000
    for span_row, suffix in ((pair[0], "primary-change"), (pair[2], "mirror-change")):
        span_row["input"]["input"] = history
        span_row["output"].append(
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "x" * 24000 + suffix + "z" * 24000},
                ],
            }
        )
    result = report("--json-file", fixture(tmp_path, pair), "--content-turn", "p1")
    content = result["turns"][0]["content"]
    assert content["input_parity"] == "match_except_model"
    assert content["parity_evidence"] == "captured_inputs"
    assert content["tool_proposals"] == "same"
    assert "private-large-request" not in json.dumps(result)
    for role in ("primary", "mirror"):
        assert "tool_calls" not in content[f"{role}_output"]
        preview = content[f"{role}_output"]["text"]
        assert preview["truncated"] and len(preview["json_excerpt"]) <= 2048
        assert "-change" in preview["json_excerpt"]
    assert len(json.dumps(result)) < 7000


def test_duplicate_ids_and_unknown_turn_fail(tmp_path, pair):
    duplicate = run("--json-file", fixture(tmp_path, pair + pair[:1]))
    assert duplicate.returncode == 1 and "Duplicate observation IDs" in duplicate.stderr
    wrong_turn = run("--json-file", fixture(tmp_path, pair), "--content-turn", "m1")
    assert wrong_turn.returncode == 1 and "primary span ID" in wrong_turn.stderr


@pytest.mark.parametrize(
    ("name", "changes", "label"),
    [
        ("edit", {}, "edit:same_arguments"),
        ("edit", {"filePath": "secret-other"}, "edit:different_file"),
        ("edit", {"oldString": "secret-other"}, "edit:same_file_different_matched_text"),
        ("edit", {"newString": "secret-other"}, "edit:same_match_different_replacement"),
        ("read", {"filePath": "secret-other", "limit": 20}, "read:different_file"),
        ("read", {"offset": 7}, "read:same_file_different_range"),
        ("secret-tool", {"limit": 5}, "different_arguments"),
    ],
)
def test_argument_labels_do_not_reveal_content(tmp_path, pair, name, changes, label):
    args = {"filePath": "secret-file", "oldString": "secret-match", "newString": "secret-new"}
    for row, fields in [(pair[0], args), (pair[2], args | changes)]:
        row["output"] = [{"type": "function_call", "name": name, "arguments": json.dumps(fields)}]
    file = fixture(tmp_path, pair)
    result = report("--json-file", file, "--scan")
    assert result["argument_counts"] == {label: 1}
    assert result["turns"][0]["argument_comparisons"] == [label]
    assert "secret-" not in json.dumps(result)
    if label.endswith(":different_file"):
        assert "target" in result["shortlist"][0]["review_question"]


def test_context_requires_consent_parity_and_selects_one_excerpt(tmp_path, pair):
    history = [
        {"role": "user", "content": "older-private-instruction"},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "latest-instruction" + "x" * 1500 + "tail-marker"}
            ],
        },
        {"type": "function_call_output", "output": "latest-private-result"},
    ]
    for row in (pair[0], pair[2]):
        row["input"]["input"] = history
    file = fixture(tmp_path, pair)
    for opts in ([], ["--scan"]):
        assert run("--json-file", file, *opts, "--context", "instruction").returncode == 2
    opts = ["--json-file", file, "--content-turn", "p1"]
    assert "context" not in report(*opts)["turns"][0]["content"]
    instruction = report(*opts, "--context", "instruction")["turns"][0]["content"]["context"]
    assert instruction["truncated"] and len(instruction["excerpt"]) == 1024
    assert instruction["excerpt"].startswith("latest-instruction")
    assert "private" not in str(instruction) and "tail-marker" not in str(instruction)
    tool = report(*opts, "--context", "tool-result")["turns"][0]["content"]["context"]
    assert tool["excerpt"] == "latest-private-result"
    history.append({"role": "user", "content": "new question"})
    fixture(tmp_path, pair)
    tool = report(*opts, "--context", "tool-result")["turns"][0]["content"]["context"]
    assert tool == {"source": "tool-result", "state": "unavailable"}
    pair[2]["input"]["input"] = "different task"
    fixture(tmp_path, pair)
    selected = report(*opts, "--context", "tool-result")["turns"][0]["content"]
    assert "context" not in selected and "matching captured requests" in selected["review_question"]


def test_scan_ranks_different_read_target_above_range(tmp_path, pair):
    rows = []
    for i, change in enumerate([{"limit": 10}, {"path": "secret-other-file"}]):
        for row in pair:
            item = dict(
                row,
                id=f"{row['id']}{i}",
                parent_id=f"{row['parent_id']}{i}" if row["parent_id"] else None,
            )
            if "output" in row:
                args = {"path": "secret-file"}
                if row["id"] == "m1":
                    args.update(change)
                item["output"] = [dict(row["output"][0], arguments=json.dumps(args))]
            rows.append(item)
    result = report("--json-file", fixture(tmp_path, rows), "--scan")
    assert [entry["argument_comparisons"] for entry in result["shortlist"]] == [
        ["read:different_file"],
        ["read:same_file_different_range"],
    ]


def test_reports_latency_and_optional_cost_without_fetching_io(tmp_path, pair, langfuse):
    server, requests = langfuse
    pair[0].update(
        start_time="2026-12-14T00:00:00.000Z",
        end_time="2026-12-14T00:00:02.500Z",
        cost={"input": 10**400, "output": 0.005, "total": 0.015},
    )
    pair[2].update(
        start_time="2026-12-14T00:00:00.010Z",
        end_time="2026-12-14T00:00:01.010Z",
    )
    file = fixture(tmp_path, pair)
    local = report("--json-file", file)
    assert local["turns"][0]["primary"]["latency_ms"] == 2500
    assert local["turns"][0]["primary"]["cost"] == {"output": 0.005, "total": 0.015}
    assert local["turns"][0]["mirror"]["latency_ms"] == 1000
    assert "cost" not in local["turns"][0]["mirror"]
    assert local["metrics"] == {
        "paired": 1,
        "primary": {
            "latency_ms": {"count": 1, "median": 2500, "total": 2500},
            "cost": {"count": 1, "total": 0.015},
        },
        "mirror": {
            "latency_ms": {"count": 1, "median": 1000, "total": 1000},
        },
    }
    server.rows = [
        {
            "id": item["id"],
            "name": item["name"],
            "parentObservationId": item["parent_id"],
            "projectId": PROJECT,
            "traceId": TRACE,
            "startTime": item.get("start_time", ""),
            "endTime": item.get("end_time"),
            "inputCost": (item.get("cost") or {}).get("input"),
            "outputCost": (item.get("cost") or {}).get("output"),
            "totalCost": (item.get("cost") or {}).get("total"),
            "metadata": json.dumps(
                {f"attributes.{key}": value for key, value in item["attributes"].items()}
            ),
        }
        for item in pair
    ]
    requests.clear()
    remote = report("--langfuse", TRACE, "--project", PROJECT, env=langfuse_env(server))
    assert remote == local
    assert all("io" not in query["fields"] for _, query, _ in requests)


def test_bucket_summary_groups_by_input_stage_and_action(tmp_path, pair):
    def make_turn(index, tokens, history, primary_out, mirror_out, p_ms, m_ms, p_cost):
        p = dict(
            pair[0],
            id=f"p{index}",
            start_time="2026-12-14T00:00:00.000Z",
            end_time=f"2026-12-14T00:00:{p_ms / 1000:06.3f}Z",
            cost={"total": p_cost},
            attributes={
                **pair[0]["attributes"],
                "gen_ai.usage.input_tokens": tokens,
            },
            input={"model": "strong", "input": history},
            output=primary_out,
        )
        a = dict(pair[1], id=f"a{index}", parent_id=f"p{index}")
        m = dict(
            pair[2],
            id=f"m{index}",
            parent_id=f"a{index}",
            start_time="2026-12-14T00:00:00.000Z",
            end_time=f"2026-12-14T00:00:{m_ms / 1000:06.3f}Z",
            input={"model": "cheap", "input": history},
            output=mirror_out,
        )
        return [p, a, m]

    text_a = [{"type": "message", "content": [{"type": "output_text", "text": "private-a"}]}]
    text_b = [{"type": "message", "content": [{"type": "output_text", "text": "private-b"}]}]
    edit_call = [{"type": "function_call", "name": "edit", "arguments": '{"path":"secret"}'}]
    rows = make_turn(
        1, 8000, [{"role": "user", "content": "hi"}], text_a, text_b, 4000, 1000, 0.02
    ) + make_turn(
        2,
        80000,
        [{"type": "function_call_output", "output": "res"}],
        edit_call,
        edit_call,
        6000,
        2000,
        0.05,
    )
    result = report("--json-file", fixture(tmp_path, rows), "--scan")
    assert "private-" not in json.dumps(result)
    assert "secret" not in json.dumps(result)
    by_shape = {row["action_shape"]: row for row in result["bucket_summary"]}
    assert by_shape["text_only"] == {
        "input_band": "small",
        "turn_stage": "initial",
        "action_shape": "text_only",
        "pairs": 1,
        "agreement": {"different": 1},
        "primary_median_latency_ms": 4000,
        "mirror_median_latency_ms": 1000,
        "median_latency_saved_ms": 3000,
        "primary_cost_total": 0.02,
    }
    assert by_shape["file_edit"]["input_band"] == "large"
    assert by_shape["file_edit"]["turn_stage"] == "tool_followup"
    assert by_shape["file_edit"]["agreement"] == {"same": 1}


@pytest.mark.parametrize("alias", ["same_path", "symlink", "hardlink"])
def test_ledger_rejects_input_trace_alias(tmp_path, pair, alias):
    trace = fixture(tmp_path, pair)
    original = trace.read_bytes()
    ledger = tmp_path / "reviews.jsonl"
    if alias == "symlink":
        ledger.symlink_to(trace)
    elif alias == "hardlink":
        ledger.hardlink_to(trace)
    else:
        ledger = trace

    result = run(
        "--json-file",
        trace,
        "--content-turn",
        "p1",
        "--ledger",
        ledger,
        "--record-verdict",
        "both_reasonable",
    )

    assert trace.read_bytes() == original
    assert result.returncode == 2
    assert "--ledger and --json-file must refer to different files" in result.stderr


def test_opt_in_ledger_records_metadata_only_and_summarizes_trends(tmp_path, pair):
    pair[0].update(
        start_time="2026-12-14T00:00:00.000Z",
        end_time="2026-12-14T00:00:05.000Z",
        cost={"total": 0.03},
        attributes={**pair[0]["attributes"], "gen_ai.usage.input_tokens": 20000},
    )
    pair[2].update(
        start_time="2026-12-14T00:00:00.000Z",
        end_time="2026-12-14T00:00:02.000Z",
    )
    file = fixture(tmp_path, pair)
    ledger = tmp_path / "verdicts.jsonl"
    # Validation: --record-verdict requires --ledger and --content-turn.
    assert (
        run(
            "--json-file", file, "--content-turn", "p1", "--record-verdict", "both_reasonable"
        ).returncode
        == 2
    )
    assert run("--json-file", file, "--ledger", ledger).returncode == 2

    # First verdict, then updated verdict for the same turn (deduplicated on summary).
    first = report(
        "--json-file",
        file,
        "--content-turn",
        "p1",
        "--ledger",
        ledger,
        "--record-verdict",
        "primary_preferred",
        "--reason-tag",
        "factual_slip",
    )
    assert first["ledger_recorded"] == {"path": str(ledger), "verdict": "primary_preferred"}
    ledger.write_bytes(ledger.read_bytes().removesuffix(b"\n"))
    report(
        "--json-file",
        file,
        "--content-turn",
        "p1",
        "--ledger",
        ledger,
        "--record-verdict",
        "both_reasonable",
        "--reason-tag",
        "concise",
    )
    raw_ledger = ledger.read_text(encoding="utf-8")
    assert "private-history" not in raw_ledger
    assert len(raw_ledger.splitlines()) == 2

    summary = report("--summarize-ledger", ledger)
    assert summary["total_entries"] == 2
    assert summary["unique_turns"] == 1
    assert summary["overall"] == {
        "turns": 1,
        "judged": 1,
        "verdicts": {"both_reasonable": 1},
        "acceptable_rate": 1.0,
        "ledgered_statuses": {"paired": 1},
        "quality_exclusions": {},
        "primary_median_latency_ms": 5000,
        "mirror_median_latency_ms": 2000,
        "median_latency_saved_ms": 3000,
        "primary_cost_total": 0.03,
        "reason_tags": {"concise": 1},
    }
    assert len(summary["by_model_pair"]) == 1
    assert summary["by_bucket"][0]["input_band"] == "medium"
    assert summary["by_bucket"][0]["action_shape"] == "read_only_tools"

    bad_tag = run(
        "--json-file",
        file,
        "--content-turn",
        "p1",
        "--ledger",
        ledger,
        "--record-verdict",
        "both_reasonable",
        "--reason-tag",
        "Contains Spaces!",
    )
    assert bad_tag.returncode == 1 and "Reason tag" in bad_tag.stderr


def test_rollup_checks_latest_record_without_rewriting_legacy_ledger(tmp_path, pair):
    file = fixture(tmp_path, pair)
    ledger = tmp_path / "reviews.jsonl"
    record = ["--json-file", file, "--content-turn", "p1", "--ledger", ledger, "--record-verdict"]
    report(*record, "both_reasonable")
    good = json.loads(ledger.read_text(encoding="utf-8"))
    # Old rows do not prove completion. Simulate an older diagnostic keyed by
    # attempt only; a row containing both IDs links it to the same alternative.
    legacy = {key: value for key, value in good.items() if key != "quality_evidence"}
    diagnostic = dict(legacy, mirror_id=None, status="failed", verdict="insufficient_evidence")
    legacy_pair = dict(legacy, trace_id="legacy", primary_id="legacy-p")
    overload = dict(legacy, status="overloaded", mirror_id=None, mirror_attempt_id="a2")
    original = "".join(json.dumps(row) + "\n" for row in (good, diagnostic, legacy_pair, overload))
    ledger.write_text(original, encoding="utf-8")

    summary = report("--summarize-ledger", ledger)
    assert ledger.read_text(encoding="utf-8") == original
    assert summary["unique_pairs"] == 3
    assert summary["overall"]["ledgered_statuses"] == {"failed": 1, "paired": 1, "overloaded": 1}
    assert summary["overall"]["quality_exclusions"] == {
        "insufficient_evidence": 1,
        "legacy_unverified": 1,
        "unpaired": 1,
    }
    for group in [summary["overall"], *summary["by_model_pair"], *summary["by_bucket"]]:
        assert group["judged"] == 0 and group["acceptable_rate"] is None

    report(*record, "primary_preferred")
    refreshed = report("--summarize-ledger", ledger)
    assert refreshed["unique_pairs"] == 3
    assert refreshed["overall"]["judged"] == 1
    assert refreshed["overall"]["acceptable_rate"] == 0


def test_primary_metrics_can_come_from_different_alternatives(monkeypatch):
    monkeypatch.syspath_prepend(str(CLI.parent))
    from trends import _latency_and_cost_stats

    primary = {"trace_id": "t", "primary_id": "p"}
    rows = [dict(primary, primary_latency_ms=45), dict(primary, primary_cost=0.03)]
    for ordered in (rows, rows[::-1]):
        assert _latency_and_cost_stats(ordered) == {
            "primary_median_latency_ms": 45,
            "primary_cost_total": 0.03,
        }


def test_recent_pairs_snapshot_ties_failures_and_filtered_io(langfuse):
    server, requests = langfuse

    def time(second):
        return f"2026-12-14T00:00:{second:02d}Z"

    rows = []
    for trace, start, end, outcome in [
        ("older", 1, 2, "ok"),
        ("a", 3, 4, "ok"),
        ("b", 3, 4, "ok"),
        ("c", 3, 4, "ok"),
        ("timeout", 5, 6, "timeout"),
        ("pending", 7, 9, "ok"),
        ("at_cutoff", 9, 9, "ok"),
        ("skip", 8, 8, "overloaded"),
        ("partial", 8, 8, "ok"),
        ("legacy", 8, 8, "ok"),
    ]:
        group = [
            dict(r, startTime=time(start), endTime=time(end), traceId=trace)
            for r in server.rows[:3]
        ]
        group[1]["metadata"] = json.dumps({"attributes.switchyard.mirror.outcome": outcome})
        if trace in {"partial", "legacy"}:
            attrs = json.loads(group[2]["metadata"])
            if trace == "partial":
                attrs[f"attributes.{TERMINAL_STATUS}"] = "incomplete"
            else:
                attrs.pop(f"attributes.{TERMINAL_STATUS}")
            group[2]["metadata"] = json.dumps(attrs)
        if trace == "skip":
            group = group[2:]
            attrs = json.loads(group[0]["metadata"])
            attrs["attributes.switchyard.mirror.outcome"] = outcome
            group[0]["metadata"] = json.dumps(attrs)
        rows.extend(group)
    server.rows = sorted(rows, key=lambda r: r["startTime"], reverse=True)
    opts = [
        "--latest",
        "2",
        "--as-of",
        "2026-12-14T00:00:09.00Z",
        "--project",
        PROJECT,
        "--primary-model",
        "model-primary",
        "--mirror-model",
        "model-mirror",
    ]
    env = langfuse_env(server)
    meta = report(*opts, env=env)
    selection = meta["selection"]
    assert [r["trace_id"] for r in selection["pairs"]] == ["c", "b"]
    assert selection["distinct_traces"] == 2
    assert selection["non_selected_statuses"] == {
        "timeout": 1,
        "not_completed_as_of": 1,
        "generation_incomplete": 1,
        "generation_unknown": 1,
    }
    assert selection["unattributed_mirror_statuses"] == {"overloaded": 1}
    assert all("io" not in q["fields"] for _, q, _ in requests)
    requests.clear()
    result = report(*opts, "--scan", env=env)
    assert result["selection"] == selection
    assert result["evidence_coverage"]["verified_inputs"] == 2
    assert result["argument_counts"] == {"read:same_arguments": 2}
    assert {q["traceId"] for _, q, _ in requests if "io" in q["fields"]} == {"b", "c"}
    assert all(
        set(json.loads(q["filter"])[0]["value"]) == {"m1", "p1"}
        for _, q, _ in requests
        if "io" in q["fields"]
    )
    assert "private-history" not in json.dumps(result)
    server.rows = list(reversed(server.rows))
    error = run(*opts, env=env)
    assert error.returncode == 1 and not error.stdout and "recency" in error.stderr


@pytest.fixture
def rc_bundle(tmp_path, pair):
    # Same span IDs (including mirror/attempt IDs) can occur in different traces.
    attrs = {"gen_ai.conversation.id": "s", "switchyard.turn.id": "rc"}

    def time(s):
        return f"2026-12-14T00:00:{s:02d}Z"

    groups = []
    primary_ids = ["18d129170021b510", "b3652f68841d5ed5", "38514d9b70d9213a"]
    for i, primary_id in enumerate(primary_ids):
        p, a, m = deepcopy(pair)
        p.update(id=primary_id, start_time=time(2 + i * 5))
        a["parent_id"] = primary_id
        p["attributes"].update(attrs, **{"switchyard.request.id": f"r{i}"})
        p["output"][0].update(call_id=f"c{i}", name="private-sol-tool")
        m["output"][0].update(call_id=f"unused{i}", name="private-mirror-tool")
        if i == 1:
            m["output"] = [
                {"type": "message", "content": [{"type": "output_text", "text": "private-summary"}]}
            ]
        for s in [m, p]:
            s["input"]["input"] = (
                [{"type": "function_call_output", "call_id": "c0", "output": "private-evidence"}]
                if i
                else []
            )
        groups.append({"trace_id": f"t{i}", "observations": [m, p, a]})
    groups[0]["observations"].extend(
        [
            span(
                "turn",
                name="switchyard.user_turn",
                attributes=attrs
                | {
                    "switchyard.turn.end_reason": "answer",
                    "switchyard.turn.request_count": 3,
                    "switchyard.turn.tool_count": 2,
                },
                start_time=time(0),
                end_time=time(20),
            ),
            span("other-turn", role="primary", attributes=attrs | {"switchyard.turn.id": "other"}),
            span(
                "other-session",
                role="primary",
                attributes=attrs | {"gen_ai.conversation.id": "other"},
            ),
        ]
    )
    for i in range(2):
        groups[0]["observations"].append(
            span(
                f"tool{i}",
                name="switchyard.tool_execution",
                start_time=time(4),
                end_time=time(5),
                attributes=attrs
                | {
                    "gen_ai.tool.call.id": f"c0-{i}" if i else "c0",
                    "switchyard.tool.parallel_batch": "batch",
                },
            )
        )
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps({"traces": groups[::-1]}))
    return path, groups, primary_ids


def langfuse_rows(groups):
    return [
        {
            "id": s["id"],
            "name": s["name"],
            "traceId": t["trace_id"],
            "projectId": PROJECT,
            "parentObservationId": s["parent_id"],
            "startTime": s.get("start_time", ""),
            "endTime": s.get("end_time"),
            "totalCost": s.get("cost", {}).get("total"),
            "metadata": json.dumps({f"attributes.{k}": v for k, v in s["attributes"].items()}),
            "input": s.get("input"),
            "output": s.get("output"),
        }
        for t in groups
        for s in t["observations"]
    ]


def test_recent_pairs_can_select_two_alternatives_from_one_primary(parallel_pair, langfuse):
    server, requests = langfuse
    server.rows = langfuse_rows([{"trace_id": TRACE, "observations": parallel_pair}])
    opts = ["--project", PROJECT, "--latest", "2", "--as-of", "2026-12-14T00:00:03Z"]
    env = langfuse_env(server)
    result = report(*opts, "--scan", env=env)
    assert result["selection"]["non_selected_statuses"] == {"overloaded": 1}
    assert {row["mirror_attempt_id"] for row in result["selection"]["pairs"]} == {"a1", "a2"}
    assert len(result["reports"][0]["turns"]) == 1
    assert result["evidence_coverage"]["comparable"] == 2
    assert result["metrics"]["primary"]["latency_ms"]["count"] == 1
    assert result["bucket_summary"][0]["primary_cost_total"] == 0.03
    assert [
        set(json.loads(q["filter"])[0]["value"]) for _, q, _ in requests if "io" in q["fields"]
    ] == [{"p1", "m1", "m2"}]
    filtered = report(*opts, "--mirror-model", "other-model", env=env)["selection"]
    assert filtered["pairs"] == [] and filtered["non_selected_statuses"] == {"overloaded": 1}
    assert filtered["unattributed_mirror_statuses"] == {}


def test_grouped_turn_keeps_primary_evidence_from_each_alternative(monkeypatch):
    monkeypatch.syspath_prepend(str(CLI.parent))
    from mirror_review import _group_turns

    def primary(input_state, output_state):
        return {
            "id": "p1",
            "capture": {"input": {"state": input_state}, "output": {"state": output_state}},
        }

    history = {
        "primary": primary("captured", "unavailable"),
        "_history_ids": {("function_call", "previous")},
    }
    proposal = {
        "primary": primary("unavailable", "captured"),
        "primary_proposal": {"tool_count": 1, "visible_text": False},
        "_primary_calls": [("function_call", "call1")],
    }
    for rows in ([history, proposal], [proposal, history]):
        (turn,) = _group_turns(rows)
        assert turn["primary"] == primary("captured", "captured")
        assert turn["primary_proposal"] == proposal["primary_proposal"]
        assert turn["_primary_calls"] == proposal["_primary_calls"]
        assert turn["_history_ids"] == history["_history_ids"]


def test_timeline_links_primary_once_with_multiple_alternatives(rc_bundle, langfuse):
    path, groups, ids = rc_bundle
    mirror, _, attempt = groups[0]["observations"][:3]
    attempt["attributes"]["selected_target"] = "qwen"
    also = deepcopy(mirror)
    also.update(id="m2", parent_id="a2")
    groups[0]["observations"].extend(
        [
            span(
                "a2",
                name="switchyard.mirror",
                parent=ids[0],
                outcome="ok",
                attributes={"selected_target": "luna"},
            ),
            also,
        ]
    )
    for group in groups:
        for row in group["observations"]:
            row.setdefault("start_time", group["observations"][1]["start_time"])
    path.write_text(json.dumps({"traces": groups}))
    server, requests = langfuse
    server.rows = sorted(langfuse_rows(groups), key=lambda row: row["startTime"], reverse=True)
    for opts in [("--whole-turn", "s", "rc"), ("--timeline", f"t0:{ids[0]}")]:
        result = report("--json-file", path, *opts, "--scan")
        remote = report("--project", PROJECT, *opts, "--scan", env=langfuse_env(server))
        if opts[0] == "--whole-turn":
            assert remote == result
            assert result["coverage"] == "complete"
            assert result["timeline"][1]["executions"][0]["primary_proposal"] == {
                "trace_id": "t0",
                "id": ids[0],
            }
        else:
            assert {k: v for k, v in remote.items() if k != "selection"} == {
                k: v for k, v in result.items() if k != "selection"
            }
            assert len(result["tool_result_links"]) == 1
            primary_reads = [
                json.loads(q["filter"])[0]["value"]
                for _, q, _ in requests
                if q.get("traceId") == "t0" and "io" in q["fields"]
            ]
            assert sum(ids[0] in batch for batch in primary_reads) == 1
        step = [row for row in result["timeline"] if row.get("id") == ids[0]]
        assert len(step) == 1
        assert step[0]["primary_proposal"]["tool_count"] == 1
        assert len(step[0]["mirror_alternatives"]) == 2
        assert result["first_observed_divergence"] == [{"trace_id": "t0", "id": ids[0]}]
        requests.clear()


def test_whole_turn_rc_and_langfuse_parity(rc_bundle, langfuse):
    path, groups, ids = rc_bundle
    server, requests = langfuse
    server.rows = langfuse_rows(groups)
    opts = ["--whole-turn", "s", "rc"]
    local = ["--json-file", path, *opts]
    remote = ["--project", PROJECT, *opts]
    env = langfuse_env(server)
    meta = report(*local)
    assert meta == report(*remote, env=env)
    assert meta["coverage"] == "complete" and meta["boundary"]["end_reason"] == "answer"
    assert all("io" not in q["fields"] for _, q, _ in requests)
    assert all(
        "attributes.switchyard.turn.id" in q["expandMetadata"].split(",") for _, q, _ in requests
    )
    assert "primary_proposal" not in json.dumps(meta) and "first_observed_divergence" not in meta
    result = report(*local, "--scan")
    assert result == report(*remote, "--scan", env=env)
    assert "private-" not in json.dumps(result) and "unused" not in json.dumps(result)
    assert result["mode"] == "alternatives_on_primary_history"
    first, parallel, summary, later = result["timeline"]
    assert [r["id"] for r in [first, summary, later]] == ids
    assert result["first_observed_divergence"] == [{"id": ids[0], "trace_id": "t0"}]
    assert first["result_seen_in"] == {"c0": {"trace_id": "t1", "id": ids[1]}}
    assert parallel["kind"] == "parallel_tools" and len(parallel["executions"]) == 2
    assert parallel["executions"][0]["primary_proposal"] == {"trace_id": "t0", "id": ids[0]}
    assert (
        summary["text_in_place_of_tools"] == "mirror" and summary["shared_history_has_tool_results"]
    )
    assert later["mirror_proposal"]["tool_count"] == 1
    assert [
        set(json.loads(q["filter"])[0]["value"]) for _, q, _ in requests if "io" in q["fields"]
    ] == [{p, "m1"} for p in ids]
    server.ignore_filter = True
    assert "metadata filter" in run(*remote, env=env).stderr


def test_whole_turn_result_links_match_tool_type(rc_bundle):
    path, groups, ids = rc_bundle
    for row in groups[1]["observations"][:2]:
        row["input"]["input"][0]["type"] = "custom_tool_call_output"
    path.write_text(json.dumps({"traces": groups}))
    result = report("--json-file", path, "--whole-turn", "s", "rc", "--scan")
    assert result["timeline"][0]["result_seen_in"] == {"c0": {"trace_id": "t2", "id": ids[2]}}


def test_primary_only_timeline_reports_malformed_output(rc_bundle):
    path, groups, _ = rc_bundle
    rows = groups[0]["observations"]
    rows[1]["output"] = [{"type": "message"}]
    groups[0]["observations"] = [rows[1], *rows[3:]]
    path.write_text(json.dumps({"traces": groups}))
    result = report("--json-file", path, "--whole-turn", "s", "rc", "--scan")
    first = result["timeline"][0]
    assert first["primary"]["capture"]["output"] == {"state": "malformed"}
    assert "primary_proposal" not in first


@pytest.fixture
def proxy_bundle(rc_bundle):
    path, groups, ids = rc_bundle
    for group in groups:
        group["observations"] = group["observations"][:3]
        for span_ in group["observations"]:
            for key in ("switchyard.turn.id", "switchyard.request.id", "gen_ai.conversation.id"):
                span_["attributes"].pop(key, None)
    for span_ in groups[2]["observations"][:2]:
        span_["input"]["input"].append(
            {"type": "function_call_output", "call_id": "c1", "output": "private-second-result"}
        )
    # A later, unrelated message carries a matching historical result and one
    # ID that only Qwen proposed. Neither can add it to Sol's chain.
    unrelated = deepcopy(groups[2])
    unrelated["trace_id"] = "unrelated"
    for span_ in unrelated["observations"]:
        span_["start_time"] = "2026-12-14T00:00:10Z"
    p = unrelated["observations"][1]
    p["output"] = []
    p["input"]["input"].extend(
        [
            {"role": "user", "content": "private-new-prompt"},
            {
                "type": "function_call_output",
                "call_id": "unused0",
                "output": "private-mirror-result",
            },
        ]
    )
    groups.append(unrelated)
    path.write_text(json.dumps({"traces": groups[::-1]}))
    return path, groups, ids


def test_proxy_timeline_crosses_traces_with_no_host_ids(proxy_bundle, langfuse):
    path, groups, ids = proxy_bundle
    server, requests = langfuse
    for group in groups:
        for row in group["observations"]:
            row.setdefault("start_time", group["observations"][1]["start_time"])
            if not row["start_time"]:
                row["start_time"] = group["observations"][1]["start_time"]
    path.write_text(json.dumps({"traces": groups}))
    server.rows = sorted(langfuse_rows(groups), key=lambda row: row["startTime"], reverse=True)
    opts = ["--timeline", f"t1:{ids[1]}"]
    remote = ["--project", PROJECT, *opts]
    local = ["--json-file", path, *opts]
    env = langfuse_env(server)
    meta = report(*remote, env=env)
    assert meta == report(*local)
    assert [row["id"] for row in meta["timeline"]] == ids[1:2]
    assert "links_not_checked" in meta["gaps"]
    assert all(q["traceId"] == "t1" and "io" not in q["fields"] for _, q, _ in requests)

    local_result = report(*local, "--scan")
    result = report(*remote, "--scan", "--window-minutes", "1", env=env)
    result_cutoff = result["selection"].pop("to")
    assert result["selection"].pop("from") and result_cutoff
    assert result == local_result
    assert result["source"] == "proxy_observed" and result["coverage"] == "partial"
    assert result["boundary"] == {}
    assert [row["id"] for row in result["timeline"]] == ids
    assert [row["kind"] for row in result["timeline"]] == ["model_decision"] * 3
    assert [link["call_id"] for link in result["tool_result_links"]] == ["c0", "c1"]
    assert result["timeline"][1]["text_in_place_of_tools"] == "mirror"
    assert result["first_observed_divergence"] == [{"trace_id": "t0", "id": ids[0]}]
    assert "private-" not in json.dumps(result)
    assert [
        json.loads(q["filter"])[0]["value"]
        for _, q, _ in requests
        if q.get("traceId") == "unrelated" and "io" in q["fields"]
    ] == [[ids[2]]]

    # A follow-up starting exactly at the remote window's upper bound is outside it.
    for row in server.rows:
        if row["traceId"] == "t2":
            row["startTime"] = result_cutoff
    server.rows.sort(key=lambda row: row["startTime"], reverse=True)
    limited = report(*remote, "--scan", "--window-minutes", "1", env=env)
    assert [row["id"] for row in limited["timeline"]] == ids[:2]


@pytest.mark.parametrize("conflict", ["duplicate", "tied", "session", "missing"])
def test_proxy_timeline_rejects_uncertain_links(proxy_bundle, conflict):
    path, groups, ids = proxy_bundle
    source, follow, unrelated = (groups[i]["observations"][1] for i in (0, 1, 3))
    if conflict == "duplicate":
        unrelated["output"] = deepcopy(source["output"])
    elif conflict == "tied":
        unrelated["input"] = deepcopy(follow["input"])
        unrelated["start_time"] = follow["start_time"]
    elif conflict == "session":
        source["attributes"]["gen_ai.conversation.id"] = "one"
        follow["attributes"]["gen_ai.conversation.id"] = "two"
    else:
        for group in groups[1:3]:
            group["observations"][1]["attributes"]["switchyard.input.value.omitted"] = "size_limit"
    path.write_text(json.dumps({"traces": groups}))
    result = report("--json-file", path, "--timeline", f"t0:{ids[0]}", "--scan")
    assert [row["id"] for row in result["timeline"]] == ids[:1]
    assert not result["tool_result_links"]
    assert {
        "duplicate": "ambiguous_tool_links",
        "tied": "ambiguous_tool_links",
        "session": "conflicting_host_identity",
        "missing": "unlinked_tool_evidence",
    }[conflict] in result["gaps"]


def test_proxy_timeline_groups_results_in_one_request_and_keeps_skipped_pairs(proxy_bundle):
    path, groups, ids = proxy_bundle
    source = groups[0]["observations"][1]
    source["output"].append(
        {
            "type": "custom_tool_call",
            "call_id": "custom-1",
            "name": "private-tool",
            "input": "private-args",
        }
    )
    follow = groups[1]["observations"][1]
    follow["input"]["input"].append(
        {"type": "custom_tool_call_output", "call_id": "custom-1", "output": "private-result"}
    )
    follow["input"]["previous_response_id"] = "private-response"
    follow["attributes"]["switchyard.mirror.outcome"] = "provider_state"
    groups[1]["observations"] = [follow]
    path.write_text(json.dumps({"traces": groups}))
    result = report("--json-file", path, "--timeline", f"t0:{ids[0]}", "--scan")
    first, second, last = result["timeline"]
    assert first["primary_proposal"]["tool_count"] == 2
    assert second["status"] == "skipped" and second["mirror_outcome"] == "provider_state"
    assert "mirror_proposal" not in second and last["id"] == ids[2]
    linked = [link for link in result["tool_result_links"] if link["proposal"]["id"] == ids[0]]
    assert len(linked) == 2 and {link["result_seen_in"]["id"] for link in linked} == {ids[1]}
    assert "private-" not in json.dumps(result)


def test_partial_turns_and_explicit_legacy_selection(rc_bundle):
    path, groups, ids = rc_bundle
    legacy = [
        "--json-file",
        path,
        "--timeline-span",
        f"t1:{ids[1]}",
        "--timeline-span",
        f"t2:{ids[2]}",
    ]
    result = report(*legacy, "--scan")
    assert result["coverage"] == "partial" and result["gaps"] == [
        "explicit_selection",
        "missing_turn_boundary",
    ]
    assert [r["id"] for r in result["timeline"]] == ids[1:]
    assert run(*legacy, "--timeline-span", "t1:m1").returncode == 1
    assert run(*legacy, "--timeline-span", "t0:other-session").returncode == 1
    assert run(*legacy, "--content-turn", ids[1]).returncode == 2
    # A missing request, unpaired primary, and omitted capture are distinct gaps.
    groups.pop()
    groups[0]["observations"][0]["attributes"]["switchyard.input.value.omitted"] = "size_limit"
    groups[1]["observations"].pop(0)
    path.write_text(json.dumps({"traces": groups}))
    result = report("--json-file", path, "--whole-turn", "s", "rc", "--scan")
    assert set(result["gaps"]) == {
        "request_count_mismatch",
        "unpaired_observations",
        "incomplete_comparison_evidence",
    }
    assert result["timeline"][0]["mirror"]["capture"]["input"]["state"] == "size_limit"
    assert result["first_observed_divergence"] == []


def test_host_boundary_and_retry_headers_through_timeline(tmp_path, pair, monkeypatch):
    monkeypatch.syspath_prepend(str(CLI.parent))
    from host_turn import HostTurn

    tracer = MagicMock()
    with pytest.raises(ValueError):
        HostTurn(tracer, "session", " \t ")
    turn = HostTurn(tracer, "session", " turn-7 ")
    assert turn.turn_id == "turn-7"
    boundary_call = tracer.start_span.call_args
    attrs = dict(boundary_call.kwargs["attributes"])
    assert attrs == {"gen_ai.conversation.id": "session", "switchyard.turn.id": turn.turn_id}
    headers = turn.request_headers()
    assert headers["x-switchyard-turn-id"] == turn.turn_id
    with turn.tool_span("call-1"):
        pass
    tool_call = tracer.start_as_current_span.call_args
    assert tool_call.kwargs["record_exception"] is False
    turn.end("cancelled")
    attrs.update(dict(c.args for c in tracer.start_span.return_value.set_attribute.call_args_list))
    tracer.start_span.return_value.end.assert_called_once()
    time = "2026-12-15T10:00:00Z"
    rows = [
        span("b", name=boundary_call.args[0], start_time=time, end_time=time, attributes=attrs),
        span(
            "tool",
            name=tool_call.args[0],
            start_time=time,
            end_time=time,
            attributes=tool_call.kwargs["attributes"],
        ),
    ]
    # A transport retry is another pair, but only one logical host request.
    for n in [1, 2]:
        p, a, m = deepcopy(pair)
        p.update(id=f"p{n}", start_time=time)
        p["attributes"].update(
            tool_call.kwargs["attributes"],
            **{"switchyard.request.id": headers["x-switchyard-request-id"]},
        )
        a.update(id=f"a{n}", parent_id=p["id"])
        m.update(id=f"m{n}", parent_id=a["id"])
        rows.extend([p, a, m])
    opts = ["--whole-turn", "session", turn.turn_id]
    result = report("--json-file", fixture(tmp_path, rows), *opts)
    assert result["coverage"] == "complete" and result["boundary"]["end_reason"] == "cancelled"
    rows[1]["end_time"] = "2026-12-15T10:00:01Z"
    result = report("--json-file", fixture(tmp_path, rows), *opts)
    assert "inconsistent_turn_boundary" in result["gaps"]
    result = report("--json-file", fixture(tmp_path, rows[:1] + rows[2:]), *opts)
    assert result["gaps"] == ["tool_count_mismatch"]
