# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Estimate cost by replaying recorded Stage calls at each cache-penalty limit."""

import json
import math
from pathlib import Path
from typing import Any

from .cache_replay import bill, measure, replay, usable


def _fields(value: Any, expected: set[str], name: str) -> None:
    if not isinstance(value, dict) or value.keys() != expected:
        raise ValueError(f"{name} must contain exactly: {', '.join(sorted(expected))}")


def _number(value: Any, name: str) -> float:
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    except OverflowError:
        pass  # The integer is too large for a float.
    raise ValueError(f"{name} must be a finite number")


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    keys = {"histories", "label_prefix", "models", "prices", "limits", "drop", "rescue"}
    _fields(config, keys, "config")
    config["histories"] = path.parent / _text(config["histories"], "histories")
    if not isinstance(config["label_prefix"], str):
        raise ValueError("label_prefix must be a string (use an empty string for all labels)")
    models = config["models"]
    _fields(models, {"capable", "efficient"}, "models")
    ids = {_text(model, role) for role, model in models.items()}
    if len(ids) != 2:
        raise ValueError("models.capable and models.efficient must be different model IDs")
    _fields(config["prices"], ids, "prices")
    for model, rates in config["prices"].items():
        _fields(rates, {"input", "output", "cache_read", "cache_write"}, f"prices[{model}]")
        for key, value in rates.items():
            if _number(value, key) < 0:
                raise ValueError(f"prices[{model}][{key}] must be non-negative")
    for key in ("drop", "rescue"):
        if not 0 <= _number(config[key], key) <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
    if config["drop"] + config["rescue"] > 1:
        raise ValueError("drop + rescue must not exceed 1")
    if not isinstance(config["limits"], list) or not config["limits"]:
        raise ValueError("limits must be a non-empty array of numbers")
    # The check-off arm comes first: the other arms start from its recorded cost.
    limits: dict[str, float | None] = {"off": None}
    for value in config["limits"]:
        limit = _number(value, "each value in limits")
        if limit < 1 or f"{limit:g}" in limits:
            raise ValueError(
                "each limit must be at least 1, and no two limits may print as the same number"
            )
        limits[f"{limit:g}"] = limit
    config["limits"] = limits
    return config


def _validate_calls(session: dict[str, Any], models: dict[str, str]) -> None:
    if not isinstance(session.get("calls"), list):
        raise ValueError("calls must be an array")
    for index, call in enumerate(session["calls"]):
        if not isinstance(call, dict) or "model" not in call:
            raise ValueError(f"calls[{index}] must contain a model field")
    previous = -math.inf
    for index, call in usable(session):
        usage = call["usage"]
        target = call.get("target")
        if call["model"] not in models.values() or target not in ("capable", "efficient"):
            raise ValueError(f"calls[{index}] has an unknown model or target")
        if not 0 <= _number(call.get("conf"), "conf") <= 1:
            raise ValueError(f"calls[{index}].conf must be between 0 and 1")
        t = _number(call.get("t"), "t")
        if t < previous:
            raise ValueError(f"calls[{index}] is out of time order")
        previous = t
        for key in ("input", "cached", "written", "output"):
            if not isinstance(usage, dict) or type(usage.get(key)) is not int or usage[key] < 0:
                raise ValueError(f"calls[{index}].usage.{key} must be a non-negative integer")
        if usage["cached"] + usage["written"] > usage["input"]:
            raise ValueError(f"calls[{index}] has more cached and written tokens than input tokens")
    if previous == -math.inf:
        raise ValueError("session has no call with a model and usage")


def _histories(path: Path, prefix: str, models: dict[str, str]) -> list[dict[str, Any]]:
    sessions = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("label"), str):
                    raise ValueError("each line must be a JSON object with a string label")
                if not row["label"].startswith(prefix):
                    continue
                if type(row.get("complete")) is not bool:
                    raise ValueError("complete must be true or false")
                if not row["complete"]:
                    continue
                session_id = _text(row.get("session"), "session")
                if session_id in seen:
                    raise ValueError(f"duplicate session ID: {session_id}")
                seen.add(session_id)
                _validate_calls(row, models)
                sessions.append(row)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not sessions:
        raise ValueError(f"{path}: no complete session has a label that starts with {prefix!r}")
    return sessions


def sweep_cache(path: Path) -> dict[str, Any]:
    """Replay every session at each limit and return the report.

    When a limit changes a session, both the recorded routing and the changed routing are
    billed with the same cache estimates. The arm's cost is the recorded cost minus the
    difference between those two bills.
    """
    config = _config(path)
    models, prices = config["models"], config["prices"]
    sessions = _histories(config["histories"], config["label_prefix"], models)
    measured = measure(sessions, models["capable"])
    counts = ("sessions_changed", "calls_changed", "blocked_to_capable", "blocked_to_efficient")
    arms = {
        name: {"cost_per_session": 0.0, **dict.fromkeys(counts, 0)} for name in config["limits"]
    }
    recorded_calls = 0
    for session in sessions:
        # A control is the recorded routing billed with estimated cache use from one call
        # index on. Limits whose first changed call has that index share the control.
        controls: dict[int, float] = {}
        recorded_cost = 0.0
        for name, limit in config["limits"].items():
            calls, quotes, changed_at = replay(
                session, prices, models, limit, measured, config["drop"], config["rescue"]
            )
            arm = arms[name]
            for quote in quotes:
                if quote["blocked"]:
                    to_capable = quote["direction"] == "escalation"
                    arm["blocked_to_capable" if to_capable else "blocked_to_efficient"] += 1
            if limit is None:
                recorded_cost = bill(prices, calls)
                recorded_calls += len(calls)
            cost = recorded_cost
            if changed_at is not None:
                if changed_at not in controls:
                    control, _, _ = replay(
                        session, prices, models, None, measured, rebill_from=changed_at
                    )
                    controls[changed_at] = bill(prices, control)
                cost -= controls[changed_at] - bill(prices, calls)
                arm["sessions_changed"] += 1
                arm["calls_changed"] += sum(
                    call["model"] != call["recorded_model"] for call in calls
                )
            arm["cost_per_session"] += cost
    for arm in arms.values():
        arm["cost_per_session"] /= len(sessions)
    return {
        "sessions": len(sessions),
        "calls": recorded_calls,
        "note": (
            "These are offline estimates from a replay of recorded calls. Costs are in USD, "
            "averaged over sessions. The replay produces no new model replies, so it does "
            "not estimate task success."
        ),
        "arms": arms,
    }
