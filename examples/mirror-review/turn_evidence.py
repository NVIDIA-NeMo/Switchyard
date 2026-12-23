# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describe recorded tool choices and extract explicitly requested turn context."""

from __future__ import annotations

import json
from typing import Any

CONTEXT_CHARS = 1024


def _string_field(args: dict[str, Any], *aliases: str) -> str | None:
    values = [args[key] for key in aliases if key in args]
    if len(values) == 1 and isinstance(values[0], str):
        return values[0]
    return None


def _argument_label(name: str, a: dict[str, Any], b: dict[str, Any]) -> str:
    if json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True):
        return "same_arguments"
    paths = [
        _string_field(args, "path", "filePath", "file_path", "filepath", "file") for args in (a, b)
    ]
    if not all(paths):
        return "different_arguments"
    if paths[0] != paths[1]:
        return "different_file"
    if name == "read":
        if any(a.get(key) != b.get(key) for key in ("offset", "limit", "start_line", "end_line")):
            return "same_file_different_range"
    else:
        for aliases, label in [
            (("oldString", "old_string"), "same_file_different_matched_text"),
            (("newString", "new_string"), "same_match_different_replacement"),
        ]:
            x, y = (_string_field(args, *aliases) for args in (a, b))
            if x is None or y is None:
                break
            if x != y:
                return label
    return "same_file_other_arguments"


def argument_comparisons(primary: list[dict[str, Any]], mirror: list[dict[str, Any]]) -> list[str]:
    """Only compare corresponding proposals when the entire call sequence aligns."""
    if [(c["type"], c["name"]) for c in primary] != [(c["type"], c["name"]) for c in mirror]:
        return []
    labels = []
    for a, b in zip(primary, mirror, strict=True):
        name = a["name"]
        if (
            name in ("read", "edit")
            and isinstance(a.get("arguments"), dict)
            and isinstance(b.get("arguments"), dict)
        ):
            labels.append(f"{name}:{_argument_label(name, a['arguments'], b['arguments'])}")
        elif a.get("arguments_unavailable") or b.get("arguments_unavailable") or not name:
            labels.append("unverified")
        elif json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
            labels.append("different_arguments")
        else:
            labels.append("same_arguments")
    return labels


def review_question(content: dict[str, Any]) -> str:
    if content["comparison_status"] != "completed":
        return "Need explicit generation completion on both sides before judging this turn."
    if content.get("input_parity") != "match_except_model":
        return "Need matching captured requests before judging this turn."
    if "tool_proposals" not in content:
        return "Need both captured outputs for a completed pair."
    if any(label.endswith(":different_file") for label in content["argument_comparisons"]):
        return "Which target did the task or preceding tool result identify?"
    if any(
        label.startswith("edit:") and not label.endswith(":same_arguments")
        for label in content["argument_comparisons"]
    ):
        return "Which change matches the observed file contents and the requested behavior?"
    if "read:same_file_different_range" in content["argument_comparisons"]:
        return "Which range contains the evidence needed for the task?"
    if bool(content["primary_output"]["tool_calls"]) != bool(
        content["mirror_output"]["tool_calls"]
    ):
        return "Was a task requirement or acceptance check still outstanding?"
    if not content["primary_output"]["tool_calls"] and not content["mirror_output"]["tool_calls"]:
        return "Did each reply answer the user accurately and completely?"
    return "What in the task or preceding result supports each proposed next action?"


def context_excerpt(body: dict[str, Any], source: str) -> dict[str, Any]:
    """Return at most one excerpt, never the full request or unrelated messages."""
    history = body.get("input")
    value: object = history if source == "instruction" and isinstance(history, str) else None
    if isinstance(history, list):
        for item in reversed(history):
            if not isinstance(item, dict):
                continue
            if item.get("role") == "user":
                if source == "instruction":
                    value = item.get("content")
                break
            if source == "tool-result" and item.get("type") in (
                "function_call_output",
                "custom_tool_call_output",
            ):
                value = item.get("output")
                break
    if isinstance(value, list):
        value = "\n".join(
            part["text"]
            for part in value
            if isinstance(part, dict)
            and part.get("type") in ("input_text", "text")
            and isinstance(part.get("text"), str)
        )
    if not isinstance(value, str) or not value:
        return {"source": source, "state": "unavailable"}
    return {
        "source": source,
        "excerpt": value[:CONTEXT_CHARS],
        "truncated": len(value) > CONTEXT_CHARS,
    }
