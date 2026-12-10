# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from workflow_spend import ISSUED, SETTLED, summarize


def scope(identity):
    return {"kind": "scope", "uuid": identity, "scope_category": "end"}


def marks(identity, unit, amount, attempt=None, parent="workflow", status="priced"):
    record = {"id": identity, "unit": unit, "attempt": attempt}
    common = {"kind": "mark", "parent_uuid": parent}
    return [
        dict(common, name=ISSUED, data={"record": record}),
        dict(
            common,
            name=SETTLED,
            data={"record": record, "cost": {"usd": amount}, "cost_status": status},
        ),
    ]


class WorkflowSpendTest(unittest.TestCase):
    def test_retry_replay_missing_record_and_concurrency(self):
        decision = marks("d", "decision", 0.01)
        first = marks("a", "completion_attempt", 0.02, 1)
        retry = marks("b", "completion_attempt", 0.04, 2)
        events = [
            scope("workflow"),
            scope("other"),
            *marks("x", "decision", 1, parent="other"),
            *decision,
            *retry,
        ]
        full = summarize(events + first + retry, "workflow")
        self.assertEqual((full["terminal_units"], full["retries"], full["total_usd"]), (3, 1, 0.07))
        gap = summarize(events + first[:1], "workflow")
        self.assertEqual(gap["missing_terminal_ids"], ["a"])
        self.assertEqual(gap["known_subtotal_usd"], 0.05)
        self.assertIsNone(gap["total_usd"])

    def test_partial_zero_and_unattributed(self):
        partial = marks("a", "completion_attempt", 0.0, 1, status="partial")
        events = [scope("workflow"), *marks("free", "decision", 0.0)]
        self.assertEqual(summarize(events, "workflow")["total_usd"], 0)
        self.assertIsNone(summarize(events + partial, "workflow")["total_usd"])
        orphan = marks("orphan", "decision", 1, parent=None)
        self.assertEqual(summarize(events + orphan, "workflow")["unattributed_ids"], ["orphan"])
