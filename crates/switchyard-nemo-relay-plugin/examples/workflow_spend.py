# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report Switchyard accounting for a workflow from a Relay ATOF JSONL export."""

import argparse
import json
from collections import defaultdict
from math import fsum
from pathlib import Path

ISSUED = "switchyard.accounting.issued"
SETTLED = "switchyard.accounting.settled"


def summarize(events, workflow_id):
    parents = {e["uuid"]: e.get("parent_uuid") for e in events if e.get("kind") == "scope"}
    roots = {e["uuid"]: e.get("propagation_root_uuid") for e in events if e.get("kind") == "scope"}
    closed = any(
        e.get("kind") == "scope" and e["uuid"] == workflow_id and e.get("scope_category") == "end"
        for e in events
    )

    def owner(event):
        scope = event.get("parent_uuid")
        seen = set()
        while scope and scope not in seen:
            if scope == workflow_id:
                return "here"
            seen.add(scope)
            if scope not in parents:
                break
            parent = parents[scope]
            if parent is None:
                return "other"
            scope = parent
        event_root = event.get("propagation_root_uuid")
        if event_root == workflow_id:
            return "here"
        if event_root in roots and roots.get(workflow_id) and event_root != roots[workflow_id]:
            return "other"
        return "unknown"

    # An issued mark can prove ownership even if the terminal mark lost its scope on drop.
    records = defaultdict(list)
    for event in events:
        if event.get("kind") == "mark" and event.get("name") in (ISSUED, SETTLED):
            data = event["data"]
            records[data["record"]["id"]].append((owner(event), event["name"], data))

    missing = []
    unissued = []
    conflicts = []
    unattributed = []
    totals = {"decision": [], "completion_attempt": []}
    partial = []
    unknown = []
    retries = 0
    units = 0
    for identity, observations in sorted(records.items()):
        owners = {entry[0] for entry in observations}
        if owners == {"unknown"}:
            unattributed.append(identity)
        if "here" not in owners:
            continue
        if "other" in owners:
            conflicts.append(identity)
            continue
        issued = [data for _, name, data in observations if name == ISSUED]
        settled = [data for _, name, data in observations if name == SETTLED]
        if not issued:
            unissued.append(identity)
        if not settled:
            missing.append(identity)
            continue
        data = settled[0]
        record = data["record"]
        keys = ("unit", "target", "provider_model", "logical_call_id", "attempt")
        if any(x != data for x in settled) or any(
            any(x["record"].get(k) != record.get(k) for k in keys) for x in issued
        ):
            conflicts.append(identity)
            continue
        units += 1
        retries += int((record.get("attempt") or 1) > 1)
        cost = data.get("cost")
        if cost is None:
            unknown.append(identity)
        elif (
            cost.get("source") == "estimated"
            and not record.get(
                "usage_final", record["unit"] == "decision" and record.get("outcome") == "success"
            )
            or data.get("cost_status") == "partial"
        ):
            partial.append(cost["usd"])
        else:
            totals[record["unit"]].append(cost["usd"])

    known = fsum(value for group in totals.values() for value in group)
    coverage = closed and units > 0 and not (missing or unissued or conflicts or unattributed)
    return {
        "workflow_id": workflow_id,
        "terminal_units": units,
        "retries": retries,
        "decision_usd": fsum(totals["decision"]),
        "completion_usd": fsum(totals["completion_attempt"]),
        "known_subtotal_usd": known,
        "partial_estimate_usd": fsum(partial),
        "coverage_complete": bool(coverage),
        "total_usd": known if coverage and not partial and not unknown else None,
        "missing_terminal_ids": missing,
        "missing_issued_ids": unissued,
        "conflicting_ids": conflicts,
        "unattributed_ids": unattributed,
        "unpriced_ids": unknown,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--workflow-id", required=True)
    args = parser.parse_args()
    with args.events.open() as source:
        print(
            json.dumps(
                summarize([json.loads(line) for line in source if line.strip()], args.workflow_id),
                indent=2,
            )
        )
