# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Order selected observations and link tool evidence only to the primary history."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from host_turn import CALL_ID, END_REASON, END_REASONS, TOOL_SPAN, TURN_SPAN
from trace_sources import SESSION_ID, TURN_ID, Observation, timestamp

Row = dict[str, Any]
SpanKey = tuple[str, str]
ToolKey = tuple[str, str]
PROPOSALS = ("function_call", "custom_tool_call")
RESULTS = tuple(f"{kind}_output" for kind in PROPOSALS)


def _tool_keys(items: object, types: tuple[str, ...]) -> list[ToolKey]:
    if not isinstance(items, list):
        return []
    return [
        (item["type"], item["call_id"])
        for item in items
        if isinstance(item, dict)
        and item.get("type") in types
        and isinstance(item.get("call_id"), str)
        and item["call_id"]
    ]


def _proxy_results(span: Observation) -> set[ToolKey]:
    if (
        span.attributes.get("switchyard.input.value.omitted") == "size_limit"
        or not isinstance(span.input, dict)
        or not isinstance(span.input.get("model"), str)
        or not isinstance(items := span.input.get("input"), list)
    ):
        return set()
    # Results carried before a newer user message are history, not a continuation.
    latest_user = max(
        (
            i
            for i, item in enumerate(items)
            if isinstance(item, dict) and item.get("role") == "user"
        ),
        default=-1,
    )
    suffix = [
        item for item in items[latest_user + 1 :] if isinstance(item, dict) and "output" in item
    ]
    return {(kind.removesuffix("_output"), cid) for kind, cid in _tool_keys(suffix, RESULTS)}


def proxy_links(
    candidates: dict[SpanKey, Observation],
    anchor: SpanKey,
) -> tuple[set[SpanKey], list[Row], list[str]]:
    """Follow the first captured result for each uniquely identified primary proposal."""
    proposals: dict[ToolKey, list[SpanKey]] = defaultdict(list)
    results: dict[ToolKey, list[SpanKey]] = defaultdict(list)
    starts = {
        key: timestamp(span.start_time) if span.start_time else None
        for key, span in candidates.items()
    }
    history = {key: _proxy_results(span) for key, span in candidates.items()}
    for key, span in candidates.items():
        if span.attributes.get("switchyard.output.value.omitted") != "size_limit":
            for tool in _tool_keys(span.output, PROPOSALS):
                proposals[tool].append(key)
        for tool in history[key]:
            results[tool].append(key)

    edges: list[tuple[SpanKey, SpanKey, ToolKey]] = []
    adjacent: dict[SpanKey, set[SpanKey]] = defaultdict(set)
    ambiguous: set[SpanKey] = set()
    unresolved: set[SpanKey] = set()
    for tool, owners in proposals.items():
        if len(owners) != 1:
            ambiguous.update(owners)
            ambiguous.update(results[tool])
            continue
        source = owners[0]
        lower = starts[source]
        possible = [
            k
            for k in results[tool]
            if k != source and _compatible(candidates[source], candidates[k])
        ]
        dated = [
            (at, key)
            for key in possible
            if (at := starts[key]) is not None and lower is not None and at > lower
        ]
        if any(starts[k] is None or starts[k] == lower for k in possible) or (
            possible and lower is None
        ):
            ambiguous.update([source, *possible])
            continue
        if not dated:
            unresolved.add(source)
            continue
        first = min(at for at, _ in dated)
        matches = [key for at, key in dated if at == first]
        if len(matches) != 1:
            ambiguous.update([source, *matches])
            continue
        target = matches[0]
        edges.append((source, target, tool))
        adjacent[source].add(target)
        adjacent[target].add(source)

    members = {anchor}
    pending = [anchor]
    while pending:
        for key in adjacent[pending.pop()] - members:
            members.add(key)
            pending.append(key)
    gaps = []
    if any(
        len(
            {
                v
                for key in members
                if isinstance(v := candidates[key].attributes.get(attr), str) and v
            }
        )
        > 1
        for attr in (SESSION_ID, TURN_ID)
    ):
        # Untagged spans must not bridge conflicting host identities.
        return {anchor}, [], ["conflicting_host_identity"]
    if ambiguous & members:
        gaps.append("ambiguous_tool_links")
    if unresolved & members or any(
        not any(owner in members for owner in proposals.get(tool, ()))
        for key in members
        for tool in history[key]
    ):
        gaps.append("unlinked_tool_evidence")
    links = [
        {
            "proposal": _key_ref(source),
            "result_seen_in": _key_ref(target),
            "call_id": cid,
            "tool_type": kind,
        }
        for source, target, (kind, cid) in sorted(edges)
        if source in members and target in members
    ]
    return members, links, gaps


def _compatible(first: Observation, second: Observation) -> bool:
    for attr in (SESSION_ID, TURN_ID):
        a, b = first.attributes.get(attr), second.attributes.get(attr)
        if isinstance(a, str) and isinstance(b, str) and a and b and a != b:
            return False
    return True


def _key_ref(key: SpanKey) -> Row:
    return {"trace_id": key[0], "id": key[1]}


def call_evidence(primary: Observation, mirror: Observation | None, content: Row) -> Row:
    evidence: Row = {}
    for role, span in (("primary", primary), ("mirror", mirror)):
        output = content.get(f"{role}_output", {})
        if not span or output.get("state") != "captured":
            continue
        calls = output["tool_calls"]
        evidence[f"{role}_proposal"] = {
            "tool_count": len(calls),
            "visible_text": bool(output["text"]),
        }
        if role == "primary":
            evidence["_primary_calls"] = _tool_keys(span.output, PROPOSALS)
    if (
        isinstance(primary.input, dict)
        and content.get("input_capture", {}).get("primary", {}).get("state") == "captured"
    ):
        evidence["_history_ids"] = {
            (kind.removesuffix("_output"), cid)
            for kind, cid in _tool_keys(primary.input.get("input"), RESULTS)
        }
    if content.get("input_parity") == "match_except_model" and "tool_proposals" in content:
        evidence["tool_proposals"] = content["tool_proposals"]
        evidence["visible_text"] = content["visible_text"]
        evidence["shared_history_has_tool_results"] = content["contains_tool_results"]
        for role, other in (("primary", "mirror"), ("mirror", "primary")):
            proposal = evidence[f"{role}_proposal"]
            if (
                proposal["visible_text"]
                and not proposal["tool_count"]
                and evidence[f"{other}_proposal"]["tool_count"]
            ):
                evidence["text_in_place_of_tools"] = role
    return evidence


def _instant(row: Row) -> datetime | None:
    return timestamp(row["start_time"]) if row["start_time"] else None


def _ref(row: Row) -> Row:
    return {"trace_id": row["trace_id"], "id": row["id"]}


def alternatives(row: Row) -> list[Row]:
    return row.get("mirror_alternatives", [row])


def assemble_timeline(
    steps: list[Row],
    host: list[tuple[str, Observation]],
    unlinked: list[Row],
    *,
    session: str | None,
    turn_id: str | None,
    scan: bool,
    proxy: bool = False,
) -> Row:
    boundaries = [(trace, s) for trace, s in host if s.name == TURN_SPAN]
    gaps = []
    boundary: Row = {}
    if turn_id is None and not proxy:
        gaps.append("explicit_selection")
    if len(boundaries) != 1:
        gaps.append("missing_turn_boundary" if not boundaries else "ambiguous_turn_boundary")
    else:
        trace, span = boundaries[0]
        reason = span.attributes.get(END_REASON)
        boundary = {
            "trace_id": trace,
            "id": span.id,
            "start_time": span.start_time,
            "end_time": span.end_time,
            "end_reason": reason if reason in END_REASONS else None,
        }
        if not (span.start_time and span.end_time and boundary["end_reason"]):
            gaps.append("incomplete_turn_boundary")
        count = span.attributes.get("switchyard.turn.request_count")
        request_ids = {
            row.get("request_id") for row in steps if isinstance(row.get("request_id"), str)
        }
        if (
            type(count) is not int
            or count < 0
            or any(
                not isinstance(row.get("request_id"), str) or not row["request_id"] for row in steps
            )
        ):
            gaps.append("request_coverage_unverified")
        elif count != len(request_ids):
            gaps.append("request_count_mismatch")
        tool_count = span.attributes.get("switchyard.turn.tool_count")
        if type(tool_count) is not int or tool_count < 0:
            gaps.append("tool_coverage_unverified")
        elif tool_count != sum(s.name == TOOL_SPAN for _, s in host):
            gaps.append("tool_count_mismatch")
    comparisons = [alternative for row in steps for alternative in alternatives(row)]
    if any(row["status"] != "paired" for row in comparisons) or unlinked:
        gaps.append("unpaired_observations")
    if scan and any(row.get("agreement", "unverified") == "unverified" for row in comparisons):
        gaps.append("incomplete_comparison_evidence")

    events = steps.copy()
    for trace, tool in host:
        if tool.name == TOOL_SPAN:
            call_id = tool.attributes.get(CALL_ID)
            events.append(
                {
                    "kind": "tool_execution",
                    "trace_id": trace,
                    "id": tool.id,
                    "start_time": tool.start_time,
                    "end_time": tool.end_time,
                    "call_id": call_id if isinstance(call_id, str) else None,
                    "parallel_batch": tool.attributes.get("switchyard.tool.parallel_batch"),
                }
            )
    if any(not row["start_time"] for row in events):
        gaps.append("unknown_event_order")
    last = datetime.max.replace(tzinfo=timezone.utc)
    events.sort(key=lambda row: (_instant(row) or last, row["trace_id"], row["id"]))
    if boundary.get("start_time") and boundary.get("end_time"):
        start, end = timestamp(boundary["start_time"]), timestamp(boundary["end_time"])
        invalid_tool_interval = any(
            not tool.start_time
            or not tool.end_time
            or not start <= timestamp(tool.start_time) <= timestamp(tool.end_time) <= end
            for _, tool in host
            if tool.name == TOOL_SPAN
        )
        if (
            start > end
            or invalid_tool_interval
            or any(not start <= t <= end for r in events if (t := _instant(r)))
        ):
            gaps.append("inconsistent_turn_boundary")

    proposals: dict[ToolKey, list[Row]] = defaultdict(list)
    by_call_id: dict[str, list[Row]] = defaultdict(list)
    for step in steps:
        calls = step.pop("_primary_calls", None)
        if calls is not None:
            step["primary_call_ids"] = [cid for _, cid in calls]
            for tool in calls:
                proposals[tool].append(step)
                by_call_id[tool[1]].append(step)
    for event in events:
        # A result in repeated conversation history is not another execution.
        history_ids = event.pop("_history_ids", ())
        for tool in sorted(history_ids if not proxy else ()):
            sources = proposals.get(tool, [])
            if len(sources) == 1:
                source = sources[0]
                call_id = tool[1]
                before, after = _instant(source), _instant(event)
                if (
                    before
                    and after
                    and before < after
                    and source["primary_call_ids"].count(call_id) == 1
                ):
                    source.setdefault("result_seen_in", {}).setdefault(call_id, _ref(event))
        if event["kind"] == "tool_execution":
            call_id = event["call_id"]
            sources = by_call_id.get(call_id, []) if isinstance(call_id, str) else []
            if len(sources) == 1:
                before, after = _instant(sources[0]), _instant(event)
                if before and after and before <= after:
                    event["primary_proposal"] = _ref(sources[0])

    # Parallel tools have no causal order within their host-designated batch.
    timeline: list[Row] = []
    batches: dict[str, Row] = {}
    for event in events:
        batch = event.pop("parallel_batch", None)
        if isinstance(batch, str) and batch:
            if batch not in batches:
                batches[batch] = {"kind": "parallel_tools", "batch_id": batch, "executions": []}
                timeline.append(batches[batch])
            batches[batch]["executions"].append(event)
        else:
            timeline.append(event)

    result: Row = {
        "mode": "alternatives_on_primary_history",
        "session_id": session,
        "turn_id": turn_id,
        "boundary": boundary,
        "coverage": "partial" if gaps else "complete",
        "gaps": gaps,
        "unlinked_mirror_observations": unlinked,
        "timeline": timeline,
    }
    if scan:
        differences = [
            r
            for r in events
            if any(
                alt.get("tool_proposals") == "different" or alt.get("visible_text") == "different"
                for alt in alternatives(r)
            )
        ]
        # Several observed differences may tie for first. Don't pick one by ID or
        # give an undated difference an invented place in the timeline.
        dated = [_instant(r) for r in differences]
        first = min((t for t in dated if t), default=None)
        result["first_observed_divergence"] = [
            _ref(r) for r, t in zip(differences, dated, strict=True) if t is None or t == first
        ]
    return result
