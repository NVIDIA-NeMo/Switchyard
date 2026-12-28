# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hide user images from shared history until the lead attaches or forwards them."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any


class DeferredImages:
    """Replace user images with placeholders and restore selected images on demand."""

    def __init__(self, history: Iterable[Mapping[str, Any]]) -> None:
        self.history = [deepcopy(dict(message)) for message in history]
        self._images: dict[str, tuple[int, int, dict[str, Any]]] = {}
        self._last_user_ids: list[str] = []
        self._attached: set[str] = set()

        for message_index, message in enumerate(self.history):
            if message.get("role") != "user":
                continue
            # A text-only user message also clears the default selection.
            self._last_user_ids.clear()
            parts = message.get("content")
            if not isinstance(parts, list):
                continue
            for part_index, part in enumerate(parts):
                kind = part.get("type")
                if kind not in ("image_url", "input_image"):
                    continue
                image_id = f"img_{len(self._images) + 1}"
                self._last_user_ids.append(image_id)
                self._images[image_id] = (message_index, part_index, part)
                parts[part_index] = {
                    "type": "text" if kind == "image_url" else "input_text",
                    "text": f"[Image {image_id} withheld]",
                }

    def _select(self, args: dict[str, Any], allowed: set[str]) -> list[str]:
        if not isinstance(args, dict) or not args.keys() <= allowed:
            raise ValueError("Invalid image tool arguments")
        ids = args.get("image_ids", self._last_user_ids)
        if not isinstance(ids, list) or not ids:
            raise ValueError("Expected a nonempty list of image IDs")
        for image_id in ids:
            if not isinstance(image_id, str) or image_id not in self._images:
                raise ValueError("Expected a known image ID")
        if len(set(ids)) != len(ids):
            raise ValueError("Expected distinct image IDs")
        return ids

    def _view(self, history: list[dict[str, Any]], selected: set[str]) -> list[dict[str, Any]]:
        result = deepcopy(history)
        # Restore by position so user text that matches a placeholder stays intact.
        # Inserting from the end keeps earlier positions valid.
        for image_id, (message_index, part_index, image) in reversed(self._images.items()):
            if image_id not in selected:
                continue
            parts = result[message_index]["content"]
            parts[part_index]["text"] = f"[Image {image_id}]"
            parts.insert(part_index + 1, deepcopy(image))
        return result

    def attach(self, args: dict[str, Any]) -> list[str]:
        """Mark selected images for future lead requests and return their IDs."""
        ids = self._select(args, {"image_ids"})
        self._attached.update(ids)
        return ids.copy()

    def lead_view(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return history with attached images restored for the lead."""
        return self._view(history, self._attached)

    def forward(
        self, history: list[dict[str, Any]], args: dict[str, Any], image_target: str
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Build a specialist history with selected images and delegation arguments."""
        ids = self._select(args, {"image_ids", "assignment"})
        assignment = args.get("assignment", "Fulfill the user's request for the attached images.")
        if not isinstance(assignment, str) or not assignment.strip():
            raise ValueError("Expected a nonempty assignment")
        return self._view(history, set(ids)), {
            "target": image_target,
            "assignment": assignment,
            "inherit_trajectory": False,
        }

    def tools(self, chat: bool = True) -> list[dict[str, Any]]:
        """Return attach_image and forward_image schemas when images exist."""
        if not self._images:
            return []

        def tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
            function = {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "additionalProperties": False,
                },
                "strict": False,
            }
            if chat:
                return {"type": "function", "function": function}
            return {"type": "function", **function}

        image_ids = {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "uniqueItems": True,
            "description": "Omit to select all images in the last user message.",
        }
        assignment = {"type": "string", "minLength": 1, "description": "Optional objective."}
        return [
            tool(
                "attach_image",
                "Inspect selected user images yourself on the next turn.",
                {"image_ids": image_ids},
            ),
            tool(
                "forward_image",
                "Send selected images to the vision specialist and get only its result.",
                {"image_ids": image_ids, "assignment": assignment},
            ),
        ]
