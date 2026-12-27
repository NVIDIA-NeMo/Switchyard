# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build specialist requests and validate specialist handbacks."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any

HANDBACK = "switchyard_handback"
_STATUSES = ("completed", "blocked", "needs_review")
_REASONING_TYPES = {"reasoning", "thinking", "redacted_thinking", "reasoning_text"}
_REASONING_KEYS = ("reasoning", "reasoning_content", "reasoning_details", "encrypted_content")
_VISIBLE_KEYS = ("content", "tool_calls", "function_call", "refusal", "audio")
_HANDOFF = "You are the specialist. Use the shared history and tools to finish the assignment. Call switchyard_handback alone when done, blocked, or ready for review. Plain text does not return control."


def validate_handback(args: Any) -> None:
    """Reject handbacks with missing keys, invalid status, or blank summary."""
    if not (isinstance(args, dict) and args.keys() == {"status", "summary"} and args["status"] in _STATUSES and isinstance(args["summary"], str) and args["summary"].strip()):
        raise ValueError("Invalid handback status or summary")


def visible_history(history: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Copy turns and strip private reasoning before crossing a model boundary."""
    messages = []
    for item in history:
        if item.get("type") in _REASONING_TYPES or item.get("type") == "additional_tools":
            continue
        msg = deepcopy(dict(item))
        if msg.get("role") == "assistant":
            for key in _REASONING_KEYS:
                msg.pop(key, None)
            if isinstance(msg.get("content"), list):
                msg["content"] = [p for p in msg["content"] if p.get("type") not in _REASONING_TYPES]
            if not any(msg.get(k) for k in _VISIBLE_KEYS):
                continue
        messages.append(msg)
    return messages


def specialist_messages(history: Iterable[Mapping[str, Any]], assignment: str, inherit_trajectory: bool = True) -> list[dict[str, Any]]:
    """Append the assignment to a cleaned copy of the shared history."""
    if not isinstance(assignment, str) or not assignment.strip():
        raise ValueError("Expected a nonempty assignment")
    if not isinstance(inherit_trajectory, bool):
        raise ValueError("Expected a boolean inherit_trajectory")
    guidance = "Put work in your messages or tool calls. Summarize the outcome and any issues." if inherit_trajectory else "The lead receives only your handback. Put the complete result or blocker in summary."
    return [*visible_history(history), {"role": "user", "content": f"{_HANDOFF} {guidance}\nAssignment: {assignment}"}]


def specialist_request(request: Mapping[str, Any], assignment: str, inherit_trajectory: bool = True, tools: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Fork a Chat or Responses request for a specialist with allowed tools and handback."""
    chat = "messages" in request
    key = "messages" if chat else "input"
    raw = request[key]
    history = [{"role": "user", "content": raw}] if isinstance(raw, str) else raw
    definitions = []
    for tool in tools:
        defn = tool.get("function") if chat else tool
        if tool.get("type") != "function" or not defn or not defn.get("name"):
            raise ValueError("Expected a function tool in the request format")
        # Strip switchyard_delegate to prevent nested delegation and replace any existing handback schema.
        if defn["name"] not in {"switchyard_delegate", HANDBACK}:
            definitions.append(deepcopy(dict(tool)))
    desc = "Return control to the lead with a short outcome or blocker." if inherit_trajectory else "Return the complete result or blocker to the lead in summary."
    handback = {"name": HANDBACK, "description": desc, "parameters": {"type": "object", "properties": {"status": {"type": "string", "enum": list(_STATUSES)}, "summary": {"type": "string", "minLength": 1}}, "required": ["status", "summary"], "additionalProperties": False}}
    definitions.append({"type": "function", "function": handback} if chat else {"type": "function", **handback})
    body: dict[str, Any] = {key: specialist_messages(history, assignment, inherit_trajectory), "tools": definitions}
    if not chat and "instructions" in request:
        body["instructions"] = request["instructions"]
    return body
