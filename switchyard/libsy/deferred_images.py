# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep user images outside shared Chat or Responses history until requested."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any


class DeferredImages:
    """Mask a history once. Append subsequent turns to the masked history."""

    def __init__(self, history: Iterable[Mapping[str, Any]]) -> None:
        self.history = [deepcopy(dict(message)) for message in history]
        self._images: dict[str, tuple[int, int, dict[str, Any]]] = {}
        self._current: list[str] = []
        self._attached: set[str] = set()
        for i, message in enumerate(self.history):
            if message.get("role") != "user":
                continue
            self._current = []
            parts = message.get("content")
            if not isinstance(parts, list):
                continue
            for j, part in enumerate(parts):
                kind = part.get("type")
                if kind not in ("image_url", "input_image"):
                    continue
                image_id = f"img_{len(self._images) + 1}"
                self._current.append(image_id)
                self._images[image_id] = (i, j, part)
                parts[j] = {
                    "type": "text" if kind == "image_url" else "input_text",
                    "text": f"[Image {image_id} withheld]",
                }

    def _select(self, args: dict[str, Any]) -> list[str]:
        """Omitted IDs select the latest user message. Older images require explicit IDs."""
        if not isinstance(args, dict):
            raise ValueError("Expected image tool arguments")
        ids = args.get("image_ids", self._current)
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(key, str) or key not in self._images for key in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Expected distinct, known image IDs")
        return list(ids)

    def _view(self, history: list[dict[str, Any]], ids: Iterable[str]) -> list[dict[str, Any]]:
        """Restore selected parts in a copy of the original, append-only history."""
        result = deepcopy(history)
        # Work backwards so labels stay next to their images without shifting later slots.
        selected = set(ids)
        for key, (i, j, image) in reversed(self._images.items()):
            if key in selected:
                parts = result[i]["content"]
                parts[j]["text"] = f"[Image {key}]"
                parts.insert(j + 1, deepcopy(image))
        return result

    def attach(self, args: dict[str, Any]) -> list[str]:
        """Record the lead's selection. Return IDs for the tool receipt."""
        ids = self._select(args)
        if args.keys() - {"image_ids"}:
            raise ValueError("Invalid attachment arguments")
        self._attached.update(ids)
        return ids

    def lead_view(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Include earlier attach_image selections only on requests to the lead."""
        return self._view(history, self._attached) if self._attached else history

    def forward(
        self, history: list[dict[str, Any]], args: dict[str, Any], image_target: str
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Translate forward_image into a private history and switchyard_delegate arguments."""
        ids = self._select(args)
        if args.keys() - {"image_ids", "assignment"}:
            raise ValueError("Invalid image forwarding arguments")
        return self._view(history, ids), {
            "target": image_target,
            "assignment": args.get(
                "assignment", "Fulfill the user's request for the attached images."
            ),
            "inherit_trajectory": False,
        }

    def tools(self, chat: bool = True) -> list[dict[str, Any]]:
        """Offer the lead image actions without exposing a model choice."""
        if not self._images:
            return []
        ids = {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "uniqueItems": True,
            "description": "Omit to select all images in the last user message.",
        }
        tools = [
            {
                "name": "attach_image",
                "description": (
                    "Inspect selected user images yourself on your next turn "
                    "when direct visual review is needed."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"image_ids": ids},
                    "additionalProperties": False,
                },
                "strict": False,
            },
            {
                "name": "forward_image",
                "description": (
                    "Use the configured vision specialist for simple image work such as "
                    "transcription, description or extraction. You receive only its result. "
                    "Ordinary delegation omits images."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_ids": ids,
                        "assignment": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Optional objective. Defaults to the user's request.",
                        },
                    },
                    "additionalProperties": False,
                },
                "strict": False,
            },
        ]
        if chat:
            return [{"type": "function", "function": tool} for tool in tools]
        return [{"type": "function", **tool} for tool in tools]
