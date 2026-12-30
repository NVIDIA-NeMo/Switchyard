# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bucket paired turns by routing signals and summarize opt-in verdict ledgers."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from trace_sources import MAX_PAGE_BYTES, TraceError

FILE_MUTATORS = {"apply_patch", "edit", "multiedit", "patch", "write"}
READ_ONLY_TOOLS = {
    "glob",
    "grep",
    "obsidian_read",
    "obsidian_search",
    "read",
    "webfetch",
    "websearch",
}
SHELL_TOOLS = {"bash", "execute", "shell", "terminal"}
VERDICTS = (
    "primary_preferred",
    "mirror_preferred",
    "both_reasonable",
    "insufficient_evidence",
)
REASON_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def validate_reason_tag(tag: str) -> str:
    if not REASON_TAG_RE.fullmatch(tag):
        raise TraceError(
            "Reason tag must be 1-64 lowercase letters, digits, hyphens, or underscores."
        )
    return tag


def input_band(tokens: object) -> str:
    if type(tokens) is not int or tokens < 0:
        return "unknown"
    if tokens < 16_000:
        return "small"
    if tokens < 64_000:
        return "medium"
    return "large"


def action_shape(primary_calls: list[dict[str, Any]], mirror_calls: list[dict[str, Any]]) -> str:
    names = [
        (call.get("name") or "").lower()
        for call in primary_calls + mirror_calls
        if isinstance(call, dict)
    ]
    if not names:
        return "text_only"
    if any(name in FILE_MUTATORS for name in names):
        return "file_edit"
    if any(name in SHELL_TOOLS for name in names):
        return "shell_or_exec"
    if all(name in READ_ONLY_TOOLS for name in names):
        return "read_only_tools"
    return "other_tools"


def turn_buckets(primary_summary: dict[str, Any], content: dict[str, Any] | None) -> dict[str, str]:
    tokens = (primary_summary.get("usage") or {}).get("input_tokens")
    stage = "unknown"
    shape = "unknown"
    if isinstance(content, dict):
        if "contains_tool_results" in content:
            stage = "tool_followup" if content["contains_tool_results"] else "initial"
        primary_out = content.get("primary_output")
        mirror_out = content.get("mirror_output")
        if (
            isinstance(primary_out, dict)
            and isinstance(mirror_out, dict)
            and primary_out.get("state") == "captured"
            and mirror_out.get("state") == "captured"
        ):
            shape = action_shape(
                primary_out.get("tool_calls", []),
                mirror_out.get("tool_calls", []),
            )
    return {
        "input_band": input_band(tokens),
        "turn_stage": stage,
        "action_shape": shape,
    }


def _finite_number(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _latency_and_cost_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    primary_ms = {}
    primary_costs = {}
    for row in rows:
        key = (row["trace_id"], row["primary_id"])
        if (ms := _finite_number(row.get("primary_latency_ms"))) is not None:
            primary_ms[key] = ms
        if (cost := _finite_number(row.get("primary_cost"))) is not None:
            primary_costs[key] = cost
    mirror_ms = [
        ms for row in rows if (ms := _finite_number(row.get("mirror_latency_ms"))) is not None
    ]
    saved_ms = [
        p - m
        for row in rows
        if (p := _finite_number(row.get("primary_latency_ms"))) is not None
        and (m := _finite_number(row.get("mirror_latency_ms"))) is not None
    ]
    mirror_costs = [c for row in rows if (c := _finite_number(row.get("mirror_cost"))) is not None]
    stats: dict[str, Any] = {}
    if primary_ms:
        stats["primary_median_latency_ms"] = round(statistics.median(primary_ms.values()))
    if mirror_ms:
        stats["mirror_median_latency_ms"] = round(statistics.median(mirror_ms))
    if saved_ms:
        stats["median_latency_saved_ms"] = round(statistics.median(saved_ms))
    if primary_costs:
        stats["primary_cost_total"] = round(sum(primary_costs.values()), 6)
    if mirror_costs:
        stats["mirror_cost_total"] = round(sum(mirror_costs), 6)
    return stats


def summarize_buckets(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets = row["buckets"]
        key = (buckets["input_band"], buckets["turn_stage"], buckets["action_shape"])
        grouped[key].append(row)
    summary = []
    for (band, stage, shape), group in sorted(
        grouped.items(), key=lambda item: (-len(item[1]), item[0])
    ):
        agreements = Counter(row.get("agreement", "unverified") for row in group)
        entry: dict[str, Any] = {
            "input_band": band,
            "turn_stage": stage,
            "action_shape": shape,
            "pairs": len(group),
            "agreement": dict(agreements),
            **_latency_and_cost_stats(group),
        }
        summary.append(entry)
    return summary


def quality_exclusion(turn: dict[str, Any]) -> str | None:
    status = turn.get("status")
    if isinstance(status, str) and status != "paired":
        return "unpaired"
    evidence = turn.get("quality_evidence")
    if status != "paired" or not isinstance(evidence, dict):
        return "legacy_unverified"
    if evidence.get("completion") != "completed":
        return "generation_not_completed"
    if turn.get("input_parity") != "match_except_model":
        return "input_parity_unverified"
    if evidence.get("both_outputs_captured") is not True:
        return "outputs_unavailable"
    if evidence.get("tool_proposals_verified") is not True:
        return "tool_proposals_unverified"
    return None


def build_ledger_entry(
    trace_id: str,
    turn: dict[str, Any],
    verdict: str,
    reason_tag: str | None = None,
) -> dict[str, Any]:
    if verdict not in VERDICTS:
        raise TraceError(f"Unsupported verdict: {verdict}")
    if reason_tag is not None:
        validate_reason_tag(reason_tag)
    primary = turn["primary"]
    mirror = turn.get("mirror") or {}
    if verdict != "insufficient_evidence" and (reason := quality_exclusion(turn)):
        attempt = turn.get("mirror_attempt_id") or primary["id"]
        detail = {
            "unpaired": f"attempt status is {turn.get('status')}",
            "generation_not_completed": f"generation status is {turn.get('comparison_status')}",
        }.get(reason, reason.replace("_", " "))
        raise TraceError(f"Cannot judge {attempt}: {detail}. Use insufficient_evidence instead.")
    entry: dict[str, Any] = {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trace_id": trace_id,
        "primary_id": primary["id"],
        "mirror_id": mirror.get("id"),
        "primary_model": primary.get("model"),
        "mirror_model": turn.get("mirror_model") or mirror.get("model"),
        "status": turn.get("status"),
        "mirror_outcome": turn.get("mirror_outcome"),
        "input_parity": turn.get("input_parity", "unverified"),
        "quality_evidence": turn["quality_evidence"],
        "primary_latency_ms": primary.get("latency_ms"),
        "mirror_latency_ms": mirror.get("latency_ms"),
        "primary_cost": (primary.get("cost") or {}).get("total"),
        "mirror_cost": (mirror.get("cost") or {}).get("total"),
        "buckets": turn.get("buckets")
        or {"input_band": "unknown", "turn_stage": "unknown", "action_shape": "unknown"},
        "argument_comparisons": turn.get("argument_comparisons", []),
        "verdict": verdict,
    }
    if attempt := turn.get("mirror_attempt_id"):
        entry["mirror_attempt_id"] = attempt
    if target := turn.get("mirror_target"):
        entry["mirror_target"] = target
    if reason_tag is not None:
        entry["reason_tag"] = reason_tag
    return entry


def append_ledger_entry(path: Path, entry: dict[str, Any]) -> None:
    line = (json.dumps(entry, separators=(",", ":")) + "\n").encode("utf-8")
    with path.open("a+b") as stream:
        if stream.tell():
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                line = b"\n" + line
        stream.write(line)


def _rollup_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    verdicts: Counter[str] = Counter()
    exclusions: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    for row in rows:
        status = row.get("status")
        statuses[status if isinstance(status, str) else "unknown"] += 1
        verdict = row["verdict"]
        exclusion = verdict if verdict == "insufficient_evidence" else quality_exclusion(row)
        if exclusion:
            exclusions[exclusion] += 1
        else:
            verdicts[verdict] += 1
            if isinstance(tag := row.get("reason_tag"), str):
                reasons[tag] += 1
    judged = sum(verdicts.values())
    acceptable = verdicts["mirror_preferred"] + verdicts["both_reasonable"]
    turns = len({(row["trace_id"], row["primary_id"]) for row in rows})
    result: dict[str, Any] = {
        "turns": turns,
        "judged": judged,
        "verdicts": dict(verdicts),
        "acceptable_rate": round(acceptable / judged, 3) if judged else None,
        "ledgered_statuses": dict(statuses),
        "quality_exclusions": dict(exclusions),
        **_latency_and_cost_stats(rows),
    }
    if len(rows) != turns:
        result["pairs"] = len(rows)
    if reasons:
        result["reason_tags"] = dict(reasons)
    return result


def summarize_ledger(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        raw = stream.read(MAX_PAGE_BYTES + 1)
    if len(raw) > MAX_PAGE_BYTES:
        raise TraceError("Ledger file exceeds the size limit.")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise TraceError("Ledger file is not valid UTF-8.") from None

    entries = []
    mirror_ids_by_attempt: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except (ValueError, RecursionError):
            raise TraceError(f"Invalid JSON on ledger line {line_number}.") from None
        if not isinstance(row, dict):
            raise TraceError(f"Expected a JSON object on ledger line {line_number}.")
        trace_id = row.get("trace_id")
        primary_id = row.get("primary_id")
        verdict = row.get("verdict")
        if (
            not isinstance(trace_id, str)
            or not isinstance(primary_id, str)
            or verdict not in VERDICTS
        ):
            raise TraceError(f"Malformed ledger entry on line {line_number}.")
        mirror_id, attempt_id = row.get("mirror_id"), row.get("mirror_attempt_id")
        if any(
            value is not None and not isinstance(value, str) for value in (mirror_id, attempt_id)
        ):
            raise TraceError(f"Malformed mirror ID on ledger line {line_number}.")
        if mirror_id and attempt_id:
            mirror_ids_by_attempt[(trace_id, primary_id, attempt_id)].add(mirror_id)
        entries.append(row)

    latest_by_pair: dict[tuple[str, str, tuple[str, str] | None], dict[str, Any]] = {}
    for row in entries:
        trace_id, primary_id = row["trace_id"], row["primary_id"]
        mirror_id, attempt_id = row.get("mirror_id"), row.get("mirror_attempt_id")
        if not mirror_id and attempt_id:
            # Only co-occurring IDs can link an attempt-only row to a mirror call.
            linked = mirror_ids_by_attempt.get((trace_id, primary_id, attempt_id), set())
            if len(linked) == 1:
                mirror_id = next(iter(linked))
        alternative = (
            ("mirror", mirror_id)
            if mirror_id
            else (("attempt", attempt_id) if attempt_id else None)
        )
        latest_by_pair[(trace_id, primary_id, alternative)] = row
    unique = list(latest_by_pair.values())
    by_model: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_bucket: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in unique:
        pm = row.get("primary_model") or "unknown"
        mm = row.get("mirror_model") or "unknown"
        by_model[(pm, mm)].append(row)
        raw_buckets = row.get("buckets")
        buckets: dict[str, Any] = raw_buckets if isinstance(raw_buckets, dict) else {}
        by_bucket[
            (
                pm,
                mm,
                str(buckets.get("input_band", "unknown")),
                str(buckets.get("turn_stage", "unknown")),
                str(buckets.get("action_shape", "unknown")),
            )
        ].append(row)

    return {
        "ledger": str(path),
        "total_entries": len(entries),
        "unique_turns": len({key[:2] for key in latest_by_pair}),
        "unique_pairs": len(unique),
        "overall": _rollup_group(unique),
        "by_model_pair": [
            {"primary_model": pm, "mirror_model": mm, **_rollup_group(group)}
            for (pm, mm), group in sorted(
                by_model.items(), key=lambda item: (-len(item[1]), item[0])
            )
        ],
        "by_bucket": [
            {
                "primary_model": pm,
                "mirror_model": mm,
                "input_band": band,
                "turn_stage": stage,
                "action_shape": shape,
                **_rollup_group(group),
            }
            for (pm, mm, band, stage, shape), group in sorted(
                by_bucket.items(), key=lambda item: (-len(item[1]), item[0])
            )
        ],
    }
