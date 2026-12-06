# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reuse exact document bodies already visible to a model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from switchyard_rust._native import load_native


@dataclass(frozen=True)
class DocumentSpan:
    """Mark a reusable body with Python character offsets for text[start:end]."""

    source_id: str
    start: int
    end: int
    title: str = ""


@dataclass(frozen=True)
class SourceReference:
    """One-based result and document positions in the selected tool's history."""

    source_id: str
    sha256: str
    result: int
    rank: int


def _reference(source: SourceReference) -> str:
    return f"[See result {source.result}, document {source.rank}, ID {source.source_id}, SHA-256 {source.sha256}.]"


@dataclass(frozen=True)
class ContextReuse:
    """Replace repeated spans returned by the tool-specific parser.

    The parser returns non-overlapping spans in text order. The optional
    formatter receives the first matching source still visible in the request.
    """

    tool: str
    find_reusable_context: Callable[[str], Sequence[DocumentSpan]]
    format_reference: Callable[[SourceReference], str] = _reference

    def prepare_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the outbound Chat Completions request with exact repeats replaced."""
        messages = _project(request["messages"], self.tool, self.find_reusable_context, self.format_reference)
        return {**request, "messages": messages}


@dataclass(frozen=True)
class EvidenceReuse:
    """Project native Chat Completions history immediately before model dispatch."""

    tool: str
    documents: Callable[[str], Sequence[DocumentSpan]]
    reference: Callable[[SourceReference], str] = _reference

    def prepare_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Prepare a selected Chat Completions request from its full visible history."""
        return {**request, "messages": self.project(request["messages"])}

    def project(self, messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Read original, visible messages. Leave the application's records intact."""
        return _project(messages, self.tool, self.documents, self.reference)


def _project(
    messages: Sequence[dict[str, Any]],
    tool: str,
    find_reusable_context: Callable[[str], Sequence[DocumentSpan]],
    format_reference: Callable[[SourceReference], str],
) -> list[dict[str, Any]]:
    visible = list(messages)
    selected: set[str] = set()
    sources = load_native().libsy._DocumentIndex()
    result = 0
    for index, message in enumerate(messages):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or ():
                identifier = call.get("id")
                if isinstance(identifier, str):
                    if call.get("function", {}).get("name") == tool:
                        selected.add(identifier)
                    else:
                        selected.discard(identifier)
        if message.get("role") != "tool" or message.get("tool_call_id") not in selected:
            continue
        result += 1
        content = message.get("content")
        if not isinstance(content, str):
            continue
        spans = find_reusable_context(content)
        fields = [(span.source_id, span.title, span.start, span.end) for span in spans]
        chunks: list[str] = []
        cursor = 0
        for pos, key, digest, first_result, first_rank in sources.matches(content, result, fields):
            span = spans[pos]
            source = SourceReference(key, digest, first_result, first_rank)
            chunks.extend((content[cursor : span.start], format_reference(source)))
            cursor = span.end
        if chunks:
            chunks.append(content[cursor:])
            visible[index] = {**message, "content": "".join(chunks)}
    return visible
