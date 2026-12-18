# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare Switchyard's passive mirror calls without replaying them."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any

from host_turn import TOOL_SPAN, TURN_SPAN
from timeline import SpanKey, alternatives, assemble_timeline, call_evidence, proxy_links
from trace_sources import (
    SESSION_ID,
    TURN_ID,
    Observation,
    Trace,
    TraceError,
    identifier,
    read_json_trace,
    read_json_traces,
    read_langfuse,
    recent_observations,
    timestamp,
    turn_trace_ids,
)
from trends import (
    FILE_MUTATORS,
    VERDICTS,
    append_ledger_entry,
    build_ledger_entry,
    quality_exclusion,
    summarize_buckets,
    summarize_ledger,
    turn_buckets,
)
from turn_evidence import argument_comparisons, context_excerpt, review_question

ROLE = "switchyard.call_role"
OUTCOME = "switchyard.mirror.outcome"
ATTEMPT = "switchyard.mirror"
TERMINAL_STATUS = "switchyard.response.terminal_status"
CONTENT_BATCH_PAIRS = 4
PREVIEW_CHARS = 2048
SHORTLIST_PRIORITY = {
    "only_one_proposed_file_changes": 0,
    "only_one_proposed_tools": 1,
    "different_tool_types_names_or_order": 2,
    "different_tool_arguments": 3,
    "different_visible_text": 4,
}
SKIPS = {
    "unsupported_format",
    "model_override",
    "provider_state",
    "provider_tools",
    "requires_caller_auth",
    "request_preparation_failed",
    "different_request_body",
    "invalid_endpoint",
}


def _terminal_status(span: Observation) -> str:
    status = span.attributes.get(TERMINAL_STATUS)
    if isinstance(status, str) and status in {
        "completed",
        "incomplete",
        "failed",
        "missing_terminal",
    }:
        return status
    return "unknown"


@dataclass
class Pair:
    primary: Observation
    mirror: Observation | None
    status: str
    outcome: str | None
    attempt: Observation | None = None

    @property
    def comparison_status(self) -> str:
        if self.status != "paired" or self.mirror is None:
            return "unpaired"
        statuses = {_terminal_status(self.primary), _terminal_status(self.mirror)}
        for status in ("failed", "missing_terminal", "incomplete", "unknown"):
            if status in statuses:
                return status
        return "completed"

    @property
    def target(self) -> str | None:
        target = self.attempt.attributes.get("selected_target") if self.attempt else None
        return target if isinstance(target, str) and target else None

    @property
    def model(self) -> str | None:
        return next(
            (
                model
                for span in (self.mirror, self.attempt)
                if span and isinstance(model := span.attributes.get("gen_ai.request.model"), str)
            ),
            None,
        )

    @property
    def key(self) -> tuple[str, str]:
        return self.primary.id, self.attempt.id if self.attempt else ""

    def alternative_ref(self) -> dict[str, str]:
        result = {"mirror_attempt_id": self.attempt.id} if self.attempt else {}
        if self.target:
            result["mirror_target"] = self.target
        if self.model:
            result["mirror_model"] = self.model
        return result


def pair_calls(trace: Trace) -> tuple[list[Pair], list[str]]:
    ids = {span.id for span in trace.observations}
    if len(ids) != len(trace.observations):
        raise TraceError("Duplicate observation IDs; cannot pair this trace safely.")
    primaries = [span for span in trace.observations if span.attributes.get(ROLE) == "primary"]
    children: dict[str | None, list[Observation]] = defaultdict(list)
    for span in trace.observations:
        children[span.parent_id].append(span)
    pairs = []
    linked: set[str] = set()
    for primary in sorted(primaries, key=lambda span: (span.start_time, span.id)):
        attempts = sorted(
            (span for span in children[primary.id] if span.name == ATTEMPT),
            key=lambda span: span.id,
        )
        mirrors_by_attempt = [
            [span for span in children[attempt.id] if span.attributes.get(ROLE) == "mirror"]
            for attempt in attempts
        ]
        linked.update(attempt.id for attempt in attempts)
        linked.update(span.id for mirrors in mirrors_by_attempt for span in mirrors)
        choices = [
            Pair(primary, mirrors[0] if len(mirrors) == 1 else None, "ambiguous", None, attempt)
            for attempt, mirrors in zip(attempts, mirrors_by_attempt, strict=True)
        ] or [Pair(primary, None, "missing_telemetry", None)]
        targets = {pair.target for pair in choices}
        if len(choices) > 1 and (None in targets or len(targets) != len(choices)):
            pairs.append(Pair(primary, None, "ambiguous", None))
            continue
        for pair, mirrors in zip(choices, mirrors_by_attempt or [[]], strict=True):
            outcome = (pair.attempt or primary).attributes.get(OUTCOME)
            pair.outcome = outcome if isinstance(outcome, str) else None
            if len(mirrors) > 1:
                pair.status = "ambiguous"
            elif pair.outcome == "ok" and pair.mirror:
                pair.status = "paired"
            elif pair.outcome in SKIPS:
                pair.status = "skipped"
            elif pair.outcome in {"timeout", "overloaded", "primary_not_sent"}:
                pair.status = pair.outcome
            elif pair.outcome in {"error", "incomplete_stream"}:
                pair.status = "failed"
            else:
                pair.status = "missing_telemetry"
            pairs.append(pair)
    unlinked = sorted(
        span.id
        for span in trace.observations
        if span.id not in linked and (span.name == ATTEMPT or span.attributes.get(ROLE) == "mirror")
    )
    return pairs, unlinked


def _json_key(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _parse_arguments(arguments: object) -> tuple[object, bool]:
    if not isinstance(arguments, str):
        return None, False
    try:
        parsed = json.loads(arguments)
        json.dumps(parsed, allow_nan=False)
    except (ValueError, RecursionError):
        return None, False
    return parsed, isinstance(parsed, dict)


def _omission(span: Observation, field: str) -> dict[str, Any]:
    prefix = f"switchyard.{field}.value"
    details: dict[str, Any] = {}
    # Only emit recognized telemetry values; attributes are untrusted too.
    if span.attributes.get(f"{prefix}.omitted") == "size_limit":
        details["reason"] = "size_limit"
    size = span.attributes.get(f"{prefix}.size_bytes")
    if type(size) is int and size >= 0:
        details["size_bytes"] = size
    return details


def _availability(span: Observation, field: str, *, checked: bool) -> dict[str, Any]:
    omission = _omission(span, field)
    if omission.get("reason") == "size_limit":
        return {"state": "size_limit", **omission}
    if not checked:
        return {"state": "not_checked"}
    value = span.input if field == "input" else span.output
    valid = (
        isinstance(value, dict) and isinstance(value.get("model"), str) and bool(value["model"])
        if field == "input"
        else isinstance(value, list) and all(isinstance(item, dict) for item in value)
    )
    return {"state": "captured" if valid else "unavailable" if value is None else "malformed"}


def _output(span: Observation) -> dict[str, Any]:
    availability = _availability(span, "output", checked=True)
    if availability["state"] != "captured" or not isinstance(span.output, list):
        return availability
    calls = []
    text = []
    other: Counter[str] = Counter()
    for item in span.output:
        kind = item.get("type")
        if not isinstance(kind, str) or not kind.strip():
            return {"state": "malformed"}
        if kind in ("function_call", "custom_tool_call"):
            if kind == "function_call":
                arguments, valid = _parse_arguments(item.get("arguments"))
            else:
                arguments = item.get("input")
                valid = isinstance(arguments, str)
            name = item.get("name")
            proposal = {"type": kind, "name": name if isinstance(name, str) else None}
            if valid:
                proposal["arguments"] = arguments
            else:
                proposal["arguments_unavailable"] = True
            calls.append(proposal)
        elif kind == "message":
            content = item.get("content")
            if not isinstance(content, list):
                return {"state": "malformed"}
            for part in content:
                if not isinstance(part, dict) or part.get("type") not in ("output_text", "refusal"):
                    return {"state": "malformed"}
                value = part.get("text" if part["type"] == "output_text" else "refusal")
                if not isinstance(value, str):
                    return {"state": "malformed"}
                text.append({"type": part["type"], "text": value})
        else:
            other[kind] += 1
    return {
        "state": "captured",
        "tool_calls": calls,
        "text": text,
        "other_item_counts": dict(other),
    }


def _output_capture(output: dict[str, Any]) -> dict[str, Any]:
    return {key: output[key] for key in ("state", "reason", "size_bytes") if key in output}


def _latency_ms(span: Observation) -> int | None:
    if not span.start_time or not span.end_time:
        return None
    try:
        duration = (timestamp(span.end_time) - timestamp(span.start_time)).total_seconds()
    except TraceError:
        return None
    return round(duration * 1000) if duration >= 0 else None


def _metrics_summary(pairs: list[Pair]) -> dict[str, Any]:
    paired = [pair for pair in pairs if pair.status == "paired"]
    summary: dict[str, Any] = {"paired": len(paired)}
    for role in ("primary", "mirror"):
        # Alternatives reuse the primary observation. Span IDs alone can repeat across traces.
        spans = {
            id(span): span
            for pair in paired
            if (span := pair.primary if role == "primary" else pair.mirror)
        }.values()
        latencies = [ms for span in spans if (ms := _latency_ms(span)) is not None]
        costs = [
            span.cost["total"]
            for span in spans
            if isinstance(span.cost, dict) and "total" in span.cost
        ]
        role_summary: dict[str, Any] = {}
        if latencies:
            role_summary["latency_ms"] = {
                "count": len(latencies),
                "median": round(statistics.median(latencies)),
                "total": sum(latencies),
            }
        if costs:
            role_summary["cost"] = {
                "count": len(costs),
                "total": round(sum(costs), 6),
            }
        if role_summary:
            summary[role] = role_summary
    return summary


def _span_summary(span: Observation) -> dict[str, Any]:
    attrs = span.attributes
    result: dict[str, Any] = {
        "id": span.id,
        "model": attrs.get("gen_ai.request.model"),
        "start_time": span.start_time,
        "outcome": attrs.get("outcome"),
        "terminal_status": _terminal_status(span),
    }
    if attrs.get(ROLE) == "primary" and isinstance(attrs.get(OUTCOME), str):
        result["mirror_admission"] = attrs[OUTCOME]
    for key, attr in (("turn_id", TURN_ID), ("session_id", SESSION_ID)):
        if isinstance(attrs.get(attr), str):
            result[key] = attrs[attr]
    if (latency := _latency_ms(span)) is not None:
        result["latency_ms"] = latency
    if span.cost:
        result["cost"] = span.cost
    for key in (
        "input_tokens",
        "output_tokens",
        "reasoning.output_tokens",
        "cache_read.input_tokens",
    ):
        value = attrs.get(f"gen_ai.usage.{key}")
        if type(value) is int and value >= 0:
            result.setdefault("usage", {})[key] = value
    return result


def _content_review(pair: Pair, include_input: bool, context: str | None = None) -> dict[str, Any]:
    if pair.mirror is None:
        return {"input_parity": "unverified"}
    spans = (pair.primary, pair.mirror)
    report: dict[str, Any] = {
        "input_parity": "unverified",
        "comparison_status": pair.comparison_status,
        "input_capture": {
            role: _availability(span, "input", checked=True)
            for role, span in zip(("primary", "mirror"), spans, strict=True)
        },
    }
    bodies = [
        {key: value for key, value in span.input.items() if key != "model"}
        for span in spans
        if isinstance(span.input, dict)
    ]
    if len(bodies) == 2 and all(
        state["state"] == "captured" for state in report["input_capture"].values()
    ):
        report["input_parity"] = (
            "match_except_model" if _json_key(bodies[0]) == _json_key(bodies[1]) else "different"
        )
        if report["input_parity"] == "match_except_model":
            report["parity_evidence"] = "captured_inputs"
            history = bodies[0].get("input")
            report["contains_tool_results"] = isinstance(history, list) and any(
                isinstance(item, dict)
                and item.get("type") in ("function_call_output", "custom_tool_call_output")
                for item in history
            )
            if include_input:
                report["shared_input"] = bodies[0]
            if context:
                report["context"] = context_excerpt(bodies[0], context)
    primary, mirror = map(_output, spans)
    report.update(primary_output=primary, mirror_output=mirror)
    if (
        pair.comparison_status == "completed"
        and report["input_parity"] == "match_except_model"
        and (primary["state"] == mirror["state"] == "captured")
    ):
        primary_calls, mirror_calls = primary["tool_calls"], mirror["tool_calls"]
        report["argument_comparisons"] = argument_comparisons(primary_calls, mirror_calls)
        if any(
            not call["name"] or call.get("arguments_unavailable")
            for call in primary_calls + mirror_calls
        ):
            report["tool_proposals"] = "unverified"
        elif primary_calls or mirror_calls:
            report["tool_proposals"] = (
                "same" if _json_key(primary_calls) == _json_key(mirror_calls) else "different"
            )
        else:
            report["tool_proposals"] = "none"
        if primary["text"] or mirror["text"]:
            report["visible_text"] = "same" if primary["text"] == mirror["text"] else "different"
        else:
            report["visible_text"] = "none"
    return report


def _shortlist_entry(primary_id: str, content: dict[str, Any]) -> dict[str, Any] | None:
    if "tool_proposals" not in content:
        return None
    outputs = {role: content[f"{role}_output"] for role in ("primary", "mirror")}
    tool_roles = [role for role, output in outputs.items() if output["tool_calls"]]
    write_roles = [
        role
        for role, output in outputs.items()
        if any((call["name"] or "").lower() in FILE_MUTATORS for call in output["tool_calls"])
    ]
    reasons = []
    if len(write_roles) == 1:
        reasons.append("only_one_proposed_file_changes")
    if len(tool_roles) == 1:
        reasons.append("only_one_proposed_tools")
    elif len(tool_roles) == 2:
        primary, mirror = (
            [(call["type"], call["name"]) for call in output["tool_calls"]]
            for output in outputs.values()
        )
        if primary != mirror and all(name for _, name in primary + mirror):
            reasons.append("different_tool_types_names_or_order")
        elif content["tool_proposals"] == "different":
            reasons.append("different_tool_arguments")
    if content["visible_text"] == "different":
        reasons.append("different_visible_text")
    if not reasons:
        return None
    return {
        "primary_id": primary_id,
        "reasons": reasons,
        "argument_comparisons": content["argument_comparisons"],
        "review_question": review_question(content),
        "roles_proposing_tools": tool_roles,
        "roles_proposing_file_changes": write_roles,
        "contains_tool_results": content["contains_tool_results"],
        "tool_proposals": content["tool_proposals"],
        "visible_text": content["visible_text"],
    }


def _previews(primary: object, mirror: object) -> tuple[dict[str, Any], dict[str, Any]]:
    a, b = (json.dumps(value, sort_keys=True, separators=(",", ":")) for value in (primary, mirror))
    if max(len(a), len(b)) <= PREVIEW_CHARS:
        return {"value": primary, "truncated": False}, {"value": mirror, "truncated": False}
    first_difference = next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )
    offset = max(0, first_difference - PREVIEW_CHARS // 4)

    def excerpt(text: str) -> dict[str, Any]:
        return {
            "json_excerpt": text[offset : offset + PREVIEW_CHARS],
            "offset": offset,
            "truncated": True,
        }

    return excerpt(a), excerpt(b)


def _selected_content(content: dict[str, Any]) -> dict[str, Any]:
    primary, mirror = (content[f"{role}_output"] for role in ("primary", "mirror"))
    for field, comparison in (("tool_calls", "tool_proposals"), ("text", "visible_text")):
        a, b = primary.pop(field, None), mirror.pop(field, None)
        if content.get(comparison) in ("different", "unverified"):
            primary[field], mirror[field] = _previews(a, b)
        elif content["comparison_status"] != "completed":
            # Explicit inspection can show observed content without comparing it.
            for output, value in ((primary, a), (mirror, b)):
                if value:
                    output[field] = _previews(value, value)[0]
    return content


def _load_content(
    spans: dict[str, Observation], load: Callable[[set[str]], Trace]
) -> dict[str, Observation]:
    if not spans:
        return {}
    fetched = load(set(spans)).observations
    by_id = {span.id: span for span in fetched}
    if len(by_id) != len(fetched):
        raise TraceError("Duplicate content observations; cannot verify this turn safely.")
    if any(
        span_id not in spans or row.parent_id != spans[span_id].parent_id
        for span_id, row in by_id.items()
    ):
        raise TraceError("Content observations do not match the selected span links.")

    return {
        key: replace(spans[key], input=row.input, output=row.output) for key, row in by_id.items()
    }


def _with_content(pairs: list[Pair], load: Callable[[set[str]], Trace] | None) -> list[Pair]:
    if load is None:
        return pairs
    spans = {span.id: span for pair in pairs for span in (pair.primary, pair.mirror) if span}
    content = _load_content(spans, load)
    return [
        replace(
            pair,
            primary=content.get(pair.primary.id, pair.primary),
            mirror=content.get(pair.mirror.id, pair.mirror) if pair.mirror else None,
        )
        for pair in pairs
    ]


def _bucket_row(trace_id: str, turn: dict[str, Any]) -> dict[str, Any]:
    primary = turn["primary"]
    mirror = turn.get("mirror") or {}
    return {
        "trace_id": trace_id,
        "primary_id": primary["id"],
        "buckets": turn["buckets"],
        "agreement": turn.get("agreement", "unverified"),
        "primary_latency_ms": primary.get("latency_ms"),
        "mirror_latency_ms": mirror.get("latency_ms"),
        "primary_cost": (primary.get("cost") or {}).get("total"),
        "mirror_cost": (mirror.get("cost") or {}).get("total"),
    }


def _agreement(content: dict[str, Any]) -> str:
    tools = content.get("tool_proposals")
    text = content.get("visible_text")
    if tools == "unverified":
        return "unverified"
    if tools == "different" or text == "different":
        return "different"
    return "same"


def _group_turns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["primary"]["id"]].append(row)
    turns = []
    for group in groups.values():
        if len(group) == 1:
            turns.append(group[0])
            continue
        primary_fields = ("primary", "primary_proposal", "_primary_calls", "_history_ids")
        # Separate batches can retrieve different fields of the same primary span.
        primary = group[0]["primary"].copy()
        capture_order = ("not_checked", "unavailable", "malformed", "size_limit", "captured")
        primary["capture"] = {
            field: max(
                (row["primary"]["capture"][field] for row in group),
                key=lambda capture: capture_order.index(capture["state"]),
            )
            for field in ("input", "output")
        }
        turns.append(
            {
                "primary": primary,
                **{key: row[key] for row in group for key in primary_fields[1:] if key in row},
                "mirror_alternatives": [
                    {key: value for key, value in row.items() if key not in primary_fields}
                    for row in group
                ],
            }
        )
    return turns


def review(
    trace: Trace,
    pairs: list[Pair],
    unlinked: list[str],
    content_turn: str | None = None,
    include_input: bool = False,
    *,
    scan: bool = False,
    context: str | None = None,
    load: Callable[[set[str]], Trace] | None = None,
    timeline: bool = False,
    mirror_attempt: str | None = None,
) -> dict[str, Any]:
    turns: dict[tuple[str, str], dict[str, Any]] = {}
    for pair in pairs:
        turn: dict[str, Any] = {
            "status": pair.status,
            "comparison_status": pair.comparison_status,
            "mirror_outcome": pair.outcome,
            **pair.alternative_ref(),
        }
        for role, span in (("primary", pair.primary), ("mirror", pair.mirror)):
            if span is not None:
                turn[role] = _span_summary(span)
                turn[role]["capture"] = {
                    field: _availability(span, field, checked=False)
                    for field in ("input", "output")
                }
        turns[pair.key] = turn

    paired = [pair for pair in pairs if pair.status == "paired"]
    selected_turn = None
    if content_turn:
        choices = [pair for pair in pairs if pair.primary.id == content_turn]
        if not choices:
            raise TraceError("--content-turn must match a primary span ID in this trace.")
        if mirror_attempt:
            choices = [pair for pair in choices if pair.key[1] == mirror_attempt]
            if not choices:
                raise TraceError("--mirror-attempt must match an attempt for the selected primary.")
        if len(choices) > 1:
            raise TraceError("Select one of this primary's alternatives with --mirror-attempt.")
        selected_turn = choices[0]
    if scan:
        selected = [
            pair if pair.comparison_status == "completed" else replace(pair, mirror=None)
            for pair in pairs
            if timeline or pair.comparison_status == "completed"
        ]
    elif selected_turn and selected_turn.status == "paired":
        selected = [selected_turn]
    else:
        selected = []
    if selected_turn and not selected:
        turn = turns[selected_turn.key]
        turn["quality_evidence"] = {
            "completion": turn["comparison_status"],
            "both_outputs_captured": False,
            "tool_proposals_verified": False,
        }
        turn["quality_exclusion"] = quality_exclusion(turn)
        turn["content"] = {
            "input_parity": "unverified",
            "review_question": "Need an unambiguous completed pair.",
        }

    evidence: dict[str, Any] = {
        "scope": "trace" if scan else "selected_turn" if content_turn else "not_checked",
        "paired": len(paired),
        "checked_pairs": len(selected),
        "verified_inputs": 0 if scan or content_turn else None,
        "both_outputs_available": 0 if scan or content_turn else None,
        "comparable": 0 if scan or content_turn else None,
    }
    shortlist = []
    argument_counts: Counter[str] = Counter()
    bucket_rows: list[dict[str, Any]] = []
    for offset in range(0, len(selected), CONTENT_BATCH_PAIRS):
        for pair in _with_content(selected[offset : offset + CONTENT_BATCH_PAIRS], load):
            turn = turns[pair.key]
            if timeline and pair.mirror is None:
                primary = pair.primary
                output = _output(primary)
                turn["primary"]["capture"] = {
                    "input": _availability(primary, "input", checked=True),
                    "output": _output_capture(output),
                }
                turn.update(
                    call_evidence(
                        primary,
                        None,
                        {
                            "primary_output": output,
                            "input_capture": {"primary": turn["primary"]["capture"]["input"]},
                        },
                    )
                )
                continue
            content = _content_review(pair, include_input, context)
            if timeline:
                turn.update(call_evidence(pair.primary, pair.mirror, content))
            for role in ("primary", "mirror"):
                output = content[f"{role}_output"]
                turn[role]["capture"] = {
                    "input": content["input_capture"][role],
                    "output": _output_capture(output),
                }
            turn["input_parity"] = content["input_parity"]
            turn["buckets"] = turn_buckets(turn["primary"], content)
            if content["input_parity"] == "match_except_model":
                evidence["verified_inputs"] += 1
                turn["parity_evidence"] = content["parity_evidence"]
            both_outputs_captured = all(
                content[f"{role}_output"]["state"] == "captured" for role in ("primary", "mirror")
            )
            if both_outputs_captured:
                evidence["both_outputs_available"] += 1
            if "tool_proposals" in content:
                evidence["comparable"] += 1
                turn["argument_comparisons"] = content["argument_comparisons"]
                turn["agreement"] = _agreement(content)
                argument_counts.update(content["argument_comparisons"])
                bucket_rows.append(_bucket_row(trace.id, turn))
            if scan:
                if entry := _shortlist_entry(pair.primary.id, content):
                    shortlist.append({**entry, **pair.alternative_ref()})
            else:
                turn["quality_evidence"] = {
                    "completion": turn["comparison_status"],
                    "both_outputs_captured": both_outputs_captured,
                    "tool_proposals_verified": content.get("tool_proposals")
                    in {"none", "same", "different"},
                }
                turn["quality_exclusion"] = quality_exclusion(turn)
                content["review_question"] = review_question(content)
                turn["content"] = _selected_content(content)

    result: dict[str, Any] = {
        "trace_id": trace.id,
        "coverage": dict(Counter(pair.status for pair in pairs)),
        "comparison_coverage": dict(Counter(pair.comparison_status for pair in paired)),
        "evidence_coverage": evidence,
        "metrics": _metrics_summary(pairs),
        "unlinked_mirror_observations": unlinked,
        "turns": _group_turns(list(turns.values())),
    }
    if scan:
        shortlist.sort(
            key=lambda entry: (
                SHORTLIST_PRIORITY[entry["reasons"][0]],
                not any(
                    label.endswith(":different_file") for label in entry["argument_comparisons"]
                ),
            )
        )
        result.update(
            shortlist=shortlist[:10],
            shortlist_candidates=len(shortlist),
            argument_counts=dict(argument_counts),
            bucket_summary=summarize_buckets(bucket_rows),
        )
    return result


def latest_review(
    project: str,
    count: int,
    as_of: datetime,
    *,
    scan: bool,
    primary_model: str | None,
    mirror_model: str | None,
) -> dict[str, Any]:
    traces: dict[str, dict[str, list[Pair]]] = {}
    selected: list[tuple[datetime, str, str, str, Pair]] = []
    excluded: Counter[str] = Counter()
    unknown_mirror: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    oldest = boundary = None
    for start, trace_id, primary_id in recent_observations(project, as_of):
        if boundary is not None and start < boundary:
            break
        if primary_id is None:
            continue
        key = (trace_id, primary_id)
        if key in seen:
            raise TraceError("Duplicate primary during recent-pair discovery.")
        seen.add(key)
        if trace_id not in traces:
            trace = read_langfuse(trace_id, project)
            trace.observations = [s for s in trace.observations if timestamp(s.start_time) < as_of]
            pairs, _ = pair_calls(trace)
            by_primary: dict[str, list[Pair]] = defaultdict(list)
            for pair in pairs:
                by_primary[pair.primary.id].append(pair)
            traces[trace_id] = by_primary
        choices = traces[trace_id].get(primary_id)
        if not choices or timestamp(choices[0].primary.start_time) != start:
            raise TraceError("Primary changed during discovery; retry with the same cutoff.")
        if (
            primary_model
            and choices[0].primary.attributes.get("gen_ai.request.model") != primary_model
        ):
            continue
        for pair in choices:
            model = pair.model
            if mirror_model and model is not None and model != mirror_model:
                continue
            oldest = start
            status = pair.status
            spans = [span for span in (pair.primary, pair.attempt, pair.mirror) if span]
            if any(not span.end_time or timestamp(span.end_time) >= as_of for span in spans):
                status = "not_completed_as_of"
            elif status == "paired" and pair.comparison_status != "completed":
                status = f"generation_{pair.comparison_status}"
            if mirror_model and model is None:
                unknown_mirror[status] += 1
            elif status != "paired":
                excluded[status] += 1
            else:
                selected.append((start, trace_id, primary_id, pair.key[1], pair))
                if len(selected) == count:
                    boundary = start

    selected = sorted(selected, key=lambda row: row[:4], reverse=True)[:count]
    groups: dict[str, list[Pair]] = defaultdict(list)
    for _, trace_id, _, _, pair in selected:
        groups[trace_id].append(pair)
    reports = []
    argument_counts: Counter[str] = Counter()
    checked: Counter[str] = Counter()
    for trace_id, group in groups.items():
        report = review(
            Trace(trace_id, []),
            group,
            [],
            scan=scan,
            load=partial(read_langfuse, trace_id, project),
        )
        report["evidence_coverage"]["scope"] = "selected_pairs" if scan else "not_checked"
        reports.append(report)
        argument_counts.update(report.get("argument_counts", {}))
        if scan:
            checked.update({k: v for k, v in report["evidence_coverage"].items() if type(v) is int})
    selected_pairs = [row[-1] for row in selected]
    result: dict[str, Any] = {
        "selection": {
            "as_of": as_of.isoformat(),
            "window_start": oldest.isoformat() if oldest else None,
            "requested": count,
            "selected": len(selected),
            "distinct_traces": len(groups),
            "primary_model": primary_model,
            "mirror_model": mirror_model,
            "non_selected_statuses": dict(excluded),
            "unattributed_mirror_statuses": dict(unknown_mirror),
            "pairs": [
                {
                    "trace_id": t,
                    "primary_id": p,
                    "start_time": s.isoformat(),
                    **pair.alternative_ref(),
                }
                for s, t, p, _, pair in selected
            ],
        },
        "metrics": _metrics_summary(selected_pairs),
        "reports": reports,
    }
    if scan:
        all_bucket_rows = [
            _bucket_row(report["trace_id"], {**alt, "primary": turn["primary"]})
            for report in reports
            for turn in report["turns"]
            for alt in alternatives(turn)
            if "agreement" in alt and "buckets" in alt
        ]
        result.update(
            argument_counts=dict(argument_counts),
            bucket_summary=summarize_buckets(all_bucket_rows),
            evidence_coverage={
                k: checked[k]
                for k in (
                    "paired",
                    "checked_pairs",
                    "verified_inputs",
                    "both_outputs_available",
                    "comparable",
                )
            },
        )
    return result


def _span_key(reference: str) -> SpanKey:
    trace, _, primary = reference.partition(":")
    return identifier(trace), identifier(primary)


def _decisions(trace: Trace, pairs: list[Pair], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    primaries = {pair.primary.id: pair.primary for pair in pairs}
    decisions = []
    for row in rows:
        primary = primaries[row["primary"]["id"]]
        decisions.append(
            {
                "kind": "model_decision",
                "trace_id": trace.id,
                "id": primary.id,
                "start_time": primary.start_time,
                "request_id": primary.attributes.get("switchyard.request.id"),
                **row,
            }
        )
    return decisions


def proxy_review(
    project: str | None,
    path: Path | None,
    reference: str,
    *,
    scan: bool,
    minutes: int,
) -> dict[str, Any]:
    anchor = _span_key(reference)
    if path is not None:
        traces = read_json_traces(path, content=scan)
    else:
        assert project is not None
        traces = [read_langfuse(anchor[0], project)]
    if len({t.id for t in traces}) != len(traces):
        raise TraceError("Duplicate trace IDs in the timeline source.")
    groups = {t.id: (t, pair_calls(t)[0]) for t in traces}
    seed_pairs = groups[anchor[0]][1] if anchor[0] in groups else []
    seed = next((p for p in seed_pairs if p.primary.id == anchor[1]), None)
    if seed is None:
        raise TraceError("--timeline must identify an existing primary in its trace.")

    window: dict[str, Any] = {}
    allowed = {anchor}
    if scan and project is not None:
        start = timestamp(seed.primary.start_time)
        delta = timedelta(minutes=minutes)
        since, cutoff = start - delta, start + delta
        window = {"from": since.isoformat(), "to": cutoff.isoformat()}
        for _, trace_id, span_id in recent_observations(project, cutoff, since=since):
            if span_id:
                allowed.add((trace_id, span_id))
                if len(allowed) > 100:
                    raise TraceError(
                        "Timeline scan exceeds 100 primary candidates; reduce --window-minutes."
                    )
        for trace_id in sorted({key[0] for key in allowed} - groups.keys()):
            trace = read_langfuse(trace_id, project)
            groups[trace_id] = (trace, pair_calls(trace)[0])
    elif scan:
        allowed = {
            (trace_id, p.primary.id) for trace_id, (_, pairs) in groups.items() for p in pairs
        }

    # Cross-trace discovery reads only primary content. Load mirrors after the
    # connected decisions have been selected, and reuse the primary snapshots.
    candidates: dict[SpanKey, Observation] = {}
    for trace, pairs in groups.values():
        chosen = {p.primary.id: p.primary for p in pairs if (trace.id, p.primary.id) in allowed}
        if scan and project is not None:
            load = partial(read_langfuse, trace.id, project)
            spans = list(chosen.items())
            for i in range(0, len(spans), CONTENT_BATCH_PAIRS):
                chosen.update(_load_content(dict(spans[i : i + CONTENT_BATCH_PAIRS]), load))
        candidates.update({(trace.id, span_id): span for span_id, span in chosen.items()})
    if candidates.keys() != allowed:
        raise TraceError("Primary observations changed during discovery; retry the timeline scan.")

    members, links, gaps = (
        proxy_links(candidates, anchor) if scan else ({anchor}, [], ["links_not_checked"])
    )
    decisions: list[dict[str, Any]] = []
    for trace, pairs in groups.values():
        group = [
            replace(p, primary=candidates[trace.id, p.primary.id])
            for p in pairs
            if (trace.id, p.primary.id) in members
        ]
        if not group:
            continue
        if scan and project is not None:
            for i in range(0, len(group), CONTENT_BATCH_PAIRS):
                batch = group[i : i + CONTENT_BATCH_PAIRS]
                mirrors = {
                    p.mirror.id: p.mirror
                    for p in batch
                    if p.mirror and p.comparison_status == "completed"
                }
                by_id = _load_content(mirrors, partial(read_langfuse, trace.id, project))
                group[i : i + CONTENT_BATCH_PAIRS] = [
                    replace(p, mirror=by_id.get(p.mirror.id, p.mirror)) if p.mirror else p
                    for p in batch
                ]
        rows = review(trace, group, [], scan=scan, timeline=True)["turns"]
        decisions.extend(_decisions(trace, group, rows))
    result = assemble_timeline(decisions, [], [], session=None, turn_id=None, scan=scan, proxy=True)
    selection = {"primary_candidates": len(candidates), **window}
    if scan:
        missing = sum(
            any(
                _availability(span, field, checked=True)["state"] != "captured"
                for field in ("input", "output")
            )
            for span in candidates.values()
        )
        selection["candidates_missing_capture"] = missing
        if missing:
            gaps.append("incomplete_link_evidence")
    result["gaps"].extend(gaps)
    result.update(
        source="proxy_observed",
        anchor={"trace_id": anchor[0], "id": anchor[1]},
        selection=selection,
        tool_result_links=links,
    )
    return result


def whole_turn_review(
    project: str | None,
    path: Path | None,
    scope: list[str] | None,
    references: list[str],
    *,
    scan: bool,
) -> dict[str, Any]:
    session, turn_id = scope if scope else (None, None)
    selected: set[tuple[str, str]] = set()
    for ref in references:
        key = _span_key(ref)
        if key in selected:
            raise TraceError("Duplicate --timeline-span reference.")
        selected.add(key)
    if path is not None:
        traces = read_json_traces(path, content=scan)
    else:
        assert project is not None
        project = identifier(project)
        ids = (
            turn_trace_ids(project, session, turn_id)
            if session and turn_id
            else sorted({trace for trace, _ in selected})
        )
        traces = [read_langfuse(trace_id, project) for trace_id in ids]
    if len({t.id for t in traces}) != len(traces):
        raise TraceError("Duplicate trace IDs in the timeline source.")

    steps: list[dict[str, Any]] = []
    host, unlinked = [], []
    groups: list[tuple[Trace, list[Pair]]] = []
    found: set[tuple[str, str]] = set()
    known_sessions, known_turns = set(), set()

    def in_scope(span: Observation) -> bool:
        return bool(
            scope
            and span.attributes.get(SESSION_ID) == session
            and span.attributes.get(TURN_ID) == turn_id
        )

    for trace in traces:
        pairs, orphan_ids = pair_calls(trace)
        orphans = set(orphan_ids)
        group = [p for p in pairs if in_scope(p.primary) or (trace.id, p.primary.id) in selected]
        members = {s.id for p in group for s in (p.primary, p.attempt, p.mirror) if s}
        for span in trace.observations:
            if span.name in (TURN_SPAN, TOOL_SPAN) and in_scope(span):
                host.append((trace.id, span))
            if span.id in orphans and (in_scope(span) or span.parent_id in members):
                unlinked.append({"trace_id": trace.id, "id": span.id})
        if group:
            groups.append((trace, group))
        for pair in group:
            attrs = pair.primary.attributes
            found.add((trace.id, pair.primary.id))
            if isinstance(attrs.get(SESSION_ID), str):
                known_sessions.add(attrs[SESSION_ID])
            if isinstance(attrs.get(TURN_ID), str):
                known_turns.add(attrs[TURN_ID])
    if selected - found:
        raise TraceError("--timeline-span must identify an existing primary in its trace.")
    if len(known_sessions) > 1 or len(known_turns) > 1:
        raise TraceError("Selected primaries belong to different sessions or turns.")
    if not groups and not host and not unlinked:
        raise TraceError(
            "No observations for the selected turn. Use --timeline-span for untagged traces."
        )

    for trace, group in groups:
        load = partial(read_langfuse, trace.id, project) if project else None
        turns = review(trace, group, [], load=load, scan=scan, timeline=True)["turns"]
        steps.extend(_decisions(trace, group, turns))
    return assemble_timeline(steps, host, unlinked, session=session, turn_id=turn_id, scan=scan)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--langfuse", metavar="TRACE", help="Langfuse trace ID or URL")
    source.add_argument(
        "--latest",
        type=int,
        metavar="N",
        help="newest N completed Langfuse pairs by primary start time",
    )
    parser.add_argument(
        "--as-of", metavar="TIMESTAMP", help="latest selection cutoff with timezone (default: now)"
    )
    parser.add_argument("--primary-model", help="exact primary model ID for --latest")
    parser.add_argument("--mirror-model", help="exact mirror model ID for --latest")
    source.add_argument(
        "--json-file", type=Path, metavar="PATH", help="normalized local trace JSON"
    )
    timeline = parser.add_mutually_exclusive_group()
    timeline.add_argument(
        "--timeline",
        metavar="TRACE:PRIMARY",
        help="proxy-observed timeline anchored at a primary span",
    )
    parser.add_argument(
        "--window-minutes",
        type=int,
        metavar="N",
        help="Langfuse timeline scan radius (default: 15 minutes)",
    )
    timeline.add_argument(
        "--whole-turn",
        nargs=2,
        metavar=("SESSION_ID", "TURN_ID"),
        help="timeline across traces with matching session and host turn IDs",
    )
    timeline.add_argument(
        "--timeline-span",
        action="append",
        metavar="TRACE:PRIMARY",
        help="explicitly select primary spans for a partial timeline (repeatable)",
    )
    source.add_argument(
        "--summarize-ledger",
        type=Path,
        metavar="PATH",
        help="summarize trends from a local JSONL verdict ledger",
    )
    parser.add_argument(
        "--project", metavar="ID", help="Langfuse project ID (required with --langfuse or --latest)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--scan", action="store_true", help="shortlist disagreements without printing content"
    )
    mode.add_argument(
        "--content-turn",
        metavar="PRIMARY_SPAN_ID",
        help="preview differences for one selected turn",
    )
    parser.add_argument(
        "--mirror-attempt", metavar="SPAN_ID", help="select an alternative for --content-turn"
    )
    detail = parser.add_mutually_exclusive_group()
    detail.add_argument(
        "--context",
        choices=("instruction", "tool-result"),
        help="show one bounded shared-input excerpt for a selected turn",
    )
    detail.add_argument(
        "--include-input",
        action="store_true",
        help="also include the selected turn's matching input",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        metavar="PATH",
        help="opt-in local JSONL file for recording a structured verdict (requires --record-verdict)",
    )
    parser.add_argument(
        "--record-verdict",
        choices=VERDICTS,
        help="append a metadata-only verdict for --content-turn to --ledger",
    )
    parser.add_argument(
        "--reason-tag",
        metavar="TAG",
        help="optional short lowercase tag recorded with --record-verdict",
    )
    args = parser.parse_args()
    timeline_mode = any(v is not None for v in (args.timeline, args.whole_turn, args.timeline_span))
    if args.window_minutes is not None and (
        args.timeline is None
        or not args.scan
        or not args.project
        or not 1 <= args.window_minutes <= 120
    ):
        parser.error(
            "--window-minutes requires a Langfuse --timeline --scan and a value from 1 to 120"
        )
    if timeline_mode:
        if any(
            v is not None
            for v in (args.langfuse, args.latest, args.summarize_ledger, args.content_turn)
        ):
            parser.error(
                "timeline selection takes only --project or --json-file, with optional --scan"
            )
        if bool(args.project) == bool(args.json_file):
            parser.error("timeline selection requires exactly one of --project and --json-file")
        if args.whole_turn and not all(args.whole_turn):
            parser.error("--whole-turn requires nonempty session and turn IDs")
    elif all(
        v is None for v in (args.langfuse, args.latest, args.summarize_ledger, args.json_file)
    ):
        parser.error("a trace, timeline, or ledger source is required")
    if args.summarize_ledger is not None:
        if any(
            [
                args.project,
                args.scan,
                args.content_turn,
                args.include_input,
                args.context,
                args.ledger,
                args.record_verdict,
                args.reason_tag,
                args.as_of,
                args.primary_model,
                args.mirror_model,
            ]
        ):
            parser.error("--summarize-ledger cannot be combined with trace or verdict flags")
    if args.mirror_attempt and not args.content_turn:
        parser.error("--mirror-attempt requires --content-turn")
    if (args.include_input or args.context) and not args.content_turn:
        parser.error("--include-input and --context require --content-turn")
    if args.record_verdict and (not args.content_turn or not args.ledger):
        parser.error("--record-verdict requires --content-turn and --ledger")
    if (args.ledger or args.reason_tag) and not args.record_verdict:
        parser.error("--ledger and --reason-tag require --record-verdict")
    if not timeline_mode and bool(args.project) != (
        args.langfuse is not None or args.latest is not None
    ):
        parser.error("--project is required with Langfuse sources only")
    if args.latest is None and (args.as_of or args.primary_model or args.mirror_model):
        parser.error("--as-of and model filters require --latest")
    if args.latest is not None and (args.latest < 1 or args.content_turn):
        parser.error(
            "--latest requires a positive count; use --langfuse TRACE to inspect a selected turn"
        )
    try:
        if (
            args.ledger
            and args.json_file
            and args.ledger.exists()
            and args.ledger.samefile(args.json_file)
        ):
            parser.error("--ledger and --json-file must refer to different files")
        if args.timeline is not None:
            print(
                json.dumps(
                    proxy_review(
                        identifier(args.project) if args.project else None,
                        args.json_file,
                        args.timeline,
                        scan=args.scan,
                        minutes=args.window_minutes or 15,
                    ),
                    indent=2,
                )
            )
            return 0
        if timeline_mode:
            print(
                json.dumps(
                    whole_turn_review(
                        args.project,
                        args.json_file,
                        args.whole_turn,
                        args.timeline_span or [],
                        scan=args.scan,
                    ),
                    indent=2,
                )
            )
            return 0
        if args.summarize_ledger is not None:
            print(json.dumps(summarize_ledger(args.summarize_ledger), indent=2))
            return 0
        load = None
        if args.latest is not None:
            cutoff = timestamp(args.as_of) if args.as_of else datetime.now(timezone.utc)
            result = latest_review(
                identifier(args.project),
                args.latest,
                cutoff,
                scan=args.scan,
                primary_model=args.primary_model,
                mirror_model=args.mirror_model,
            )
            print(json.dumps(result, indent=2))
            return 0
        if args.langfuse:
            project = identifier(args.project)
            load = partial(read_langfuse, args.langfuse, project)
            trace = load()
        else:
            trace = read_json_trace(args.json_file, content=bool(args.content_turn or args.scan))
        pairs, unlinked = pair_calls(trace)
        result = review(
            trace,
            pairs,
            unlinked,
            args.content_turn,
            args.include_input,
            scan=args.scan,
            load=load,
            context=args.context,
            mirror_attempt=args.mirror_attempt,
        )
        if args.record_verdict and args.ledger is not None:
            turn = next(
                turn for turn in result["turns"] if turn["primary"]["id"] == args.content_turn
            )
            alternative = next(alt for alt in alternatives(turn) if "content" in alt)
            entry = build_ledger_entry(
                trace.id,
                {**alternative, "primary": turn["primary"]},
                args.record_verdict,
                args.reason_tag,
            )
            append_ledger_entry(args.ledger, entry)
            result["ledger_recorded"] = {
                "path": str(args.ledger),
                "verdict": args.record_verdict,
            }
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(
            1,
            f"mirror-review: {exc if isinstance(exc, TraceError) else 'Could not read the trace.'}\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
