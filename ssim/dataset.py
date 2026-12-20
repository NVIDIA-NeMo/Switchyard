# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared baseline records and task pairing."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Record:
    task_id: str
    task_instruction: str
    observed_reward: float
    observed_cost: float

    def __post_init__(self) -> None:
        """Require task text, finite measurements and non-negative cost."""
        for name in ("task_id", "task_instruction"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("observed_reward", "observed_cost"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.observed_cost < 0:
            raise ValueError("observed_cost must be non-negative")


@dataclass(frozen=True)
class Task:
    task_id: str
    task_instruction: str
    outcomes: dict[str, Record]


def load_baseline(path: Path) -> list[Record]:
    """Load and validate a non-empty JSON list of baseline records."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty list of records")
    try:
        return [Record(**row) for row in data]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: invalid baseline record: {error}") from error


def pair_baselines(baselines: dict[str, list[Record]]) -> list[Task]:
    """Pair by identity, preserving the first baseline's task order."""
    if len(baselines) != 2 or any(not target.strip() for target in baselines):
        raise ValueError("provide two distinct, non-empty target names")
    indexed = {}
    for target, records in baselines.items():
        by_id = {record.task_id: record for record in records}
        if not records or len(by_id) != len(records):
            raise ValueError(f"{target}: baseline must contain unique, non-empty tasks")
        indexed[target] = by_id
    first, second = indexed.values()
    if first.keys() != second.keys():
        raise ValueError("baselines must contain the same task IDs")
    tasks = []
    for task_id, record in first.items():
        if record.task_instruction != second[task_id].task_instruction:
            raise ValueError(f"{task_id}: baseline instructions differ")
        tasks.append(
            Task(
                task_id,
                record.task_instruction,
                {target: records[task_id] for target, records in indexed.items()},
            )
        )
    return tasks
