# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build specialist requests and validate specialist handbacks."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any

HANDBACK = "switchyard_handback"
_STATUSES = ("completed", "blocked", "needs_review")
_REASONING_TYPES = {"reasoning", "thinking", "redacted_thinking", "reasoning_text"}
_REASONING_FIELDS = _REASONING_TYPES | {
    "reasoning_content",
    "reasoning_details",
    "encrypted_content",
}
_VISIBLE_ASSISTANT_FIELDS = ("content", "tool_calls", "function_call", "refusal", "audio")


def validate_handback(args: object) -> None:
    """Check the arguments the specialist passed to switchyard_handback."""
    if not isinstance(args, dict) or args.keys() != {"status", "summary"}:
        raise ValueError("Handback requires exactly status and summary")
    if args["status"] not in _STATUSES:
        raise ValueError(f"Handback status must be one of {', '.join(_STATUSES)}")
    summary = args["summary"]
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Handback summary must be a nonempty string")


def visible_history(history: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Copy turns and strip private reasoning before crossing a model boundary."""
    messages = []
    for item in history:
        # Responses can include the lead's tools as a separate developer item.
        kind = item.get("type")
        if kind == "additional_tools" or kind in _REASONING_TYPES:
            continue

        message: dict[str, Any] = {}
        for key, value in item.items():
            if key in _REASONING_FIELDS:
                continue
            if key == "content" and isinstance(value, list):
                message[key] = [
                    deepcopy(part) for part in value if part.get("type") not in _REASONING_TYPES
                ]
            else:
                message[key] = deepcopy(value)

        if message.get("role") == "assistant":
            if not any(message.get(field) for field in _VISIBLE_ASSISTANT_FIELDS):
                continue
        messages.append(message)
    return messages


def specialist_messages(
    history: Iterable[Mapping[str, Any]], assignment: str, inherit_trajectory: bool = True
) -> list[dict[str, Any]]:
    """Append the assignment to a cleaned copy of the shared history."""
    if not isinstance(assignment, str) or not assignment.strip():
        raise ValueError("Expected a nonempty assignment")
    if not isinstance(inherit_trajectory, bool):
        raise ValueError("Expected a boolean inherit_trajectory")

    if inherit_trajectory:
        guidance = (
            "The lead sees your messages and tool calls. Summarize the outcome and any issues."
        )
    else:
        guidance = (
            "The lead sees only your handback. Put the complete result or blocker in summary."
        )
    prompt = (
        "You are the specialist. Use the shared history and tools to finish the assignment. "
        f"Call {HANDBACK} alone when done, blocked, or ready for review. "
        f"Plain text does not return control. {guidance}\nAssignment: {assignment}"
    )
    messages = visible_history(history)
    messages.append({"role": "user", "content": prompt})
    return messages


def specialist_request(
    request: Mapping[str, Any],
    assignment: str,
    inherit_trajectory: bool = True,
    tools: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build a Chat or Responses request with only the approved tools and handback."""
    chat = "messages" in request
    key = "messages" if chat else "input"
    history = request[key]
    if isinstance(history, str):
        history = [{"role": "user", "content": history}]
    messages = specialist_messages(history, assignment, inherit_trajectory)

    definitions = []
    for tool in tools:
        definition = tool.get("function") if chat else tool
        if tool.get("type") != "function" or not isinstance(definition, Mapping):
            raise ValueError("Expected a function tool in the request format")
        name = definition.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected a nonempty function name")
        # A specialist cannot delegate again or replace the handback schema.
        if name not in {"switchyard_delegate", HANDBACK}:
            definitions.append(deepcopy(dict(tool)))

    handback = {
        "name": HANDBACK,
        "description": "Return control to the lead with your status and summary.",
        "parameters": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": list(_STATUSES)},
                "summary": {"type": "string", "minLength": 1},
            },
            "required": ["status", "summary"],
            "additionalProperties": False,
        },
    }
    if chat:
        definitions.append({"type": "function", "function": handback})
    else:
        definitions.append({"type": "function", **handback})

    body: dict[str, Any] = {key: messages, "tools": definitions}
    if not chat and "instructions" in request:
        body["instructions"] = request["instructions"]
    return body
