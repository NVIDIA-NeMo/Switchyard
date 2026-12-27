# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hide user images from shared history until the lead attaches or forwards them."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any


class DeferredImages:
    """Replace user images with placeholders and restore selected images on demand."""

    def __init__(self, history: Iterable[Mapping[str, Any]]) -> None:
        self.history = [deepcopy(dict(m)) for m in history]
        self._images: dict[str, tuple[int, int, dict[str, Any]]] = {}
        self._current: list[str] = []
        self._attached: set[str] = set()
        for i, msg in enumerate(self.history):
            if msg.get("role") != "user":
                continue
            # Reset `_current` on every user turn so omitting `image_ids` never reuses images
            # from an earlier message.
            self._current = []
            parts = msg.get("content")
            if not isinstance(parts, list):
                continue
            for j, part in enumerate(parts):
                if (kind := part.get("type")) in ("image_url", "input_image"):
                    image_id = f"img_{len(self._images) + 1}"
                    self._current.append(image_id)
                    self._images[image_id] = (i, j, part)
                    parts[j] = {"type": "text" if kind == "image_url" else "input_text", "text": f"[Image {image_id} withheld]"}

    def _select(self, args: dict[str, Any], allowed: set[str]) -> list[str]:
        if not isinstance(args, dict) or args.keys() - allowed:
            raise ValueError("Invalid image tool arguments")
        ids = args.get("image_ids", self._current)
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or any(not isinstance(k, str) or k not in self._images for k in ids):
            raise ValueError("Expected distinct, known image IDs")
        return list(ids)

    def _view(self, history: list[dict[str, Any]], ids: Iterable[str]) -> list[dict[str, Any]]:
        result, selected = deepcopy(history), set(ids)
        # Insert in reverse order so earlier indices stay valid.
        for key, (i, j, image) in reversed(self._images.items()):
            if key in selected:
                parts = result[i]["content"]
                parts[j]["text"] = f"[Image {key}]"
                parts.insert(j + 1, deepcopy(image))
        return result

    def attach(self, args: dict[str, Any]) -> list[str]:
        """Mark selected images for future lead requests and return their IDs."""
        ids = self._select(args, {"image_ids"})
        self._attached.update(ids)
        return ids

    def lead_view(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return history with attached images restored for the lead."""
        return self._view(history, self._attached)

    def forward(self, history: list[dict[str, Any]], args: dict[str, Any], image_target: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Build a specialist history with selected images and delegation arguments."""
        ids = self._select(args, {"image_ids", "assignment"})
        assignment = args.get("assignment", "Fulfill the user's request for the attached images.")
        if not isinstance(assignment, str) or not assignment.strip():
            raise ValueError("Expected a nonempty assignment")
        return self._view(history, ids), {"target": image_target, "assignment": assignment, "inherit_trajectory": False}

    def tools(self, chat: bool = True) -> list[dict[str, Any]]:
        """Return attach_image and forward_image schemas when images exist."""
        if not self._images:
            return []
        ids = {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True, "description": "Omit to select all images in the last user message."}
        schemas = [
            {"name": "attach_image", "description": "Inspect selected user images yourself on the next turn.", "parameters": {"type": "object", "properties": {"image_ids": ids}, "additionalProperties": False}, "strict": False},
            {"name": "forward_image", "description": "Send selected images to the vision specialist and get only its result.", "parameters": {"type": "object", "properties": {"image_ids": ids, "assignment": {"type": "string", "minLength": 1, "description": "Optional objective."}}, "additionalProperties": False}, "strict": False},
        ]
        return [{"type": "function", "function": t} if chat else {"type": "function", **t} for t in schemas]
