# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side turn instrumentation. Supply the host's existing OpenTelemetry tracer."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Any
from uuid import uuid4

from trace_sources import SESSION_ID, TURN_ID

TURN_SPAN = "switchyard.user_turn"
TOOL_SPAN = "switchyard.tool_execution"
CALL_ID = "gen_ai.tool.call.id"
END_REASON = "switchyard.turn.end_reason"
END_REASONS = ("answer", "clarification", "limit", "error", "cancelled")


class HostTurn:
    """Create once per delivered user message. Keep the instance on that turn."""

    def __init__(self, tracer: Any, session_id: str, turn_id: str | None = None) -> None:
        self.session_id = session_id
        self.turn_id = uuid4().hex if turn_id is None else turn_id.strip()
        if not self.turn_id:
            raise ValueError("Turn ID must not be blank.")
        self._tracer = tracer
        self._attributes = {SESSION_ID: session_id, TURN_ID: self.turn_id}
        self._span = tracer.start_span(TURN_SPAN, attributes=self._attributes)
        self._lock = Lock()
        self._requests = 0
        self._tools = 0

    def request_headers(self) -> dict[str, str]:
        """Call once per logical model request; reuse these headers for transport retries."""
        with self._lock:
            self._requests += 1
        return {
            "x-switchyard-session-id": self.session_id,
            "x-switchyard-turn-id": self.turn_id,
            "x-switchyard-request-id": uuid4().hex,
        }

    @contextmanager
    def tool_span(self, call_id: str, *, parallel_batch: str | None = None) -> Iterator[Any]:
        """Wrap the host's actual dispatch, including failed executions."""
        attributes = {**self._attributes, CALL_ID: call_id}
        if parallel_batch is not None:
            attributes["switchyard.tool.parallel_batch"] = parallel_batch
        with self._lock:
            self._tools += 1
        with self._tracer.start_as_current_span(
            TOOL_SPAN,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            yield span

    def end(self, reason: str) -> None:
        if reason not in END_REASONS:
            raise ValueError("Unknown turn end reason.")
        self._span.set_attribute(END_REASON, reason)
        self._span.set_attribute("switchyard.turn.request_count", self._requests)
        self._span.set_attribute("switchyard.turn.tool_count", self._tools)
        self._span.end()
