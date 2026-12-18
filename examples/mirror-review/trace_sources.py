# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read trace sources into the observation format consumed by mirror_review."""

from __future__ import annotations

import base64
import json
import math
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import Message
from pathlib import Path
from typing import IO, Any
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

MAX_PAGE_BYTES = 16 * 1024 * 1024
MAX_PAGES = 50
TURN_ID = "switchyard.turn.id"
SESSION_ID = "gen_ai.conversation.id"
SCOPE_METADATA = f"attributes.{SESSION_ID},attributes.{TURN_ID}"


class TraceError(ValueError):
    """A trace could not be loaded safely or completely."""


@dataclass
class Observation:
    id: str
    name: str
    parent_id: str | None
    start_time: str
    attributes: dict[str, Any]
    input: object = None
    output: object = None
    end_time: str | None = None
    cost: dict[str, float] | None = None


@dataclass
class Trace:
    id: str
    observations: list[Observation]


def identifier(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        raise TraceError("Invalid trace or observation ID.")
    return value


def trace_reference(reference: str, project: str) -> str:
    if "://" not in reference:
        return identifier(reference)
    url = urlsplit(reference)
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None:
        raise TraceError("Expected a Langfuse trace URL or a trace ID.")
    match = re.search(r"/project/([^/]+)/traces/([^/]+)/?$", url.path)
    if not match or match[1] != project:
        raise TraceError("Trace URL does not identify a trace in the configured project.")
    return identifier(match[2])


def _cost(raw: object, mapping: tuple[tuple[str, str], ...]) -> dict[str, float] | None:
    if not isinstance(raw, dict):
        return None
    result: dict[str, float] = {}
    for source_key, dest_key in mapping:
        value = raw.get(source_key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        try:
            cost = float(value)
        except OverflowError:
            continue
        if math.isfinite(cost) and cost >= 0:
            result[dest_key] = cost
    return result or None


def _observation(
    span_id: object,
    name: object,
    parent: object,
    start: object,
    attrs: object,
    input_value: object,
    output_value: object,
    *,
    end: object = None,
    cost: dict[str, float] | None = None,
) -> Observation:
    if not isinstance(name, str) or not isinstance(start, str) or not isinstance(attrs, dict):
        raise TraceError("Malformed observation metadata.")
    if end is not None and not isinstance(end, str):
        raise TraceError("Malformed observation metadata.")
    return Observation(
        identifier(span_id),
        name,
        identifier(parent) if parent else None,
        start,
        attrs,
        input_value,
        output_value,
        end_time=end or None,
        cost=cost,
    )


def read_json_trace(path: Path, content: bool) -> Trace:
    with path.open("rb") as stream:
        return _json_trace(_read_json(stream), content)


def read_json_traces(path: Path, content: bool) -> list[Trace]:
    with path.open("rb") as stream:
        data = _read_json(stream)
    if "traces" not in data:
        return [_json_trace(data, content)]
    rows = data["traces"]
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise TraceError("Expected a bundle with a traces array.")
    return [_json_trace(row, content) for row in rows]


def _json_trace(data: dict[str, Any], content: bool) -> Trace:
    observations = data.get("observations")
    if not isinstance(observations, list) or not all(isinstance(row, dict) for row in observations):
        raise TraceError("Expected a normalized trace with an observations array.")
    return Trace(
        identifier(data.get("trace_id")),
        [
            _observation(
                row.get("id"),
                row.get("name"),
                row.get("parent_id"),
                row.get("start_time", ""),
                row.get("attributes", {}),
                row.get("input") if content else None,
                row.get("output") if content else None,
                end=row.get("end_time"),
                cost=_cost(
                    row.get("cost"),
                    (("input", "input"), ("output", "output"), ("total", "total")),
                ),
            )
            for row in observations
        ],
    )


def _read_json(stream: IO[bytes]) -> dict[str, Any]:
    raw = stream.read(MAX_PAGE_BYTES + 1)
    if len(raw) > MAX_PAGE_BYTES:
        raise TraceError("Trace response exceeds the size limit.")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        raise TraceError("Invalid trace JSON.") from None
    if not isinstance(data, dict):
        raise TraceError("Expected a trace JSON object.")
    return data


def _decode(value: object) -> object:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            pass
    return value


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: Message, newurl: str
    ) -> None:
        return None


def _langfuse_rows(
    query: dict[str, str],
    project: str,
) -> Iterator[dict[str, Any]]:
    base_url = os.environ.get("LANGFUSE_BASE_URL", "").rstrip("/")
    public = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret = os.environ.get("LANGFUSE_SECRET_KEY")
    url = urlsplit(base_url)
    if (
        not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or not (
            url.scheme == "https"
            or (url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"})
        )
    ):
        raise TraceError("Set LANGFUSE_BASE_URL to an HTTPS endpoint or a loopback HTTP endpoint.")
    if not public or not secret:
        raise TraceError(
            "Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY for the configured project."
        )
    token = base64.b64encode(f"{public}:{secret}".encode()).decode("ascii")
    if url.scheme == "http":
        # Keep loopback HTTP credentials off ambient proxies.
        opener = build_opener(_NoRedirect(), ProxyHandler({}))
    else:
        opener = build_opener(_NoRedirect())
    cursor: str | None = None
    seen_cursors: set[str] = set()
    for _ in range(MAX_PAGES):
        if cursor:
            query["cursor"] = cursor
        request = Request(
            f"{base_url}/api/public/v2/observations?{urlencode(query)}",
            headers={"Authorization": f"Basic {token}", "Accept": "application/json"},
        )
        try:
            with opener.open(request, timeout=15) as response:
                page = _read_json(response)
        except (OSError, URLError) as exc:
            code = getattr(exc, "code", None)
            raise TraceError(
                f"Langfuse request failed{f' (HTTP {code})' if code else ''}."
            ) from None
        rows, meta = page.get("data"), page.get("meta")
        if not isinstance(rows, list) or not isinstance(meta, dict):
            raise TraceError("Unexpected Langfuse observations response.")
        for row in rows:
            if (
                not isinstance(row, dict)
                or ("traceId" in query and row.get("traceId") != query["traceId"])
                or row.get("projectId") != project
            ):
                raise TraceError(
                    "Langfuse returned an observation outside the requested trace or project."
                )
            yield row
        cursor = meta.get("cursor")
        if cursor is None:
            return
        if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
            raise TraceError("Invalid Langfuse pagination cursor.")
        seen_cursors.add(cursor)
    raise TraceError("Trace exceeds the Langfuse page limit; no partial review was produced.")


def _attrs(row: dict[str, Any]) -> dict[str, Any]:
    metadata = _decode(row.get("metadata"))
    if metadata is not None and not isinstance(metadata, dict):
        raise TraceError("Malformed Langfuse observation metadata.")
    return {
        key.removeprefix("attributes."): value
        for key, value in (metadata or {}).items()
        if key.startswith("attributes.")
    }


def read_langfuse(reference: str, project: str, content_ids: set[str] | None = None) -> Trace:
    trace_id = trace_reference(reference, project)
    observations = []
    query = {"traceId": trace_id, "fields": "core,basic,metadata,usage", "limit": "25"}
    if content_ids is not None:
        if not content_ids:
            return Trace(trace_id, [])
        query.update(
            fields="core,basic,io",
            filter=json.dumps(
                [
                    {
                        "type": "stringOptions",
                        "column": "id",
                        "operator": "any of",
                        "value": sorted(content_ids),
                    }
                ]
            ),
        )
    else:
        query["expandMetadata"] = SCOPE_METADATA
    for row in _langfuse_rows(query, project):
        if content_ids is not None and row.get("id") not in content_ids:
            raise TraceError("Langfuse did not honor the content selection.")
        span = _observation(
            row.get("id"),
            row.get("name"),
            row.get("parentObservationId"),
            row.get("startTime", ""),
            _attrs(row),
            _decode(row.get("input")) if content_ids else None,
            _decode(row.get("output")) if content_ids else None,
            end=row.get("endTime"),
            cost=_cost(
                row,
                (("inputCost", "input"), ("outputCost", "output"), ("totalCost", "total")),
            )
            if content_ids is None
            else None,
        )
        observations.append(span)
    if not observations and content_ids is None:
        raise TraceError("No observations found in the configured project.")
    return Trace(trace_id, observations)


def turn_trace_ids(project: str, session: str, turn_id: str) -> list[str]:
    fields = {SESSION_ID: session, TURN_ID: turn_id}
    filters = [
        {
            "type": "stringObject",
            "column": "metadata",
            "key": f"attributes.{key}",
            "operator": "=",
            "value": value,
        }
        for key, value in fields.items()
    ]
    query = {
        "fields": "core,basic,metadata",
        "expandMetadata": SCOPE_METADATA,
        "limit": "100",
        "filter": json.dumps(filters),
    }
    ids = set()
    for row in _langfuse_rows(query, project):
        attrs = _attrs(row)
        if any(attrs.get(key) != value for key, value in fields.items()):
            raise TraceError("Langfuse did not honor the whole-turn metadata filter.")
        ids.add(identifier(row.get("traceId")))
    return sorted(ids)


def timestamp(value: str) -> datetime:
    try:
        normalized = value.removesuffix("Z") + ("+00:00" if value.endswith("Z") else "")
        # Python 3.10 requires three or six digits for fractional seconds.
        normalized = re.sub(
            r"(?<=:\d\d)[.,](\d+)", lambda m: "." + m[1][:6].ljust(6, "0"), normalized
        )
        parsed = datetime.fromisoformat(normalized)
    except (ValueError, AttributeError):
        raise TraceError("Expected an ISO 8601 timestamp with a timezone.") from None
    if parsed.tzinfo is None:
        raise TraceError("Expected an ISO 8601 timestamp with a timezone.")
    return parsed.astimezone(timezone.utc)


def recent_observations(
    project: str, as_of: datetime, *, since: datetime | None = None
) -> Iterator[tuple[datetime, str, str | None]]:
    # Yield the time of every row, including non-primaries, so callers know when
    # they have passed the entire boundary timestamp across cursor pages.
    query = {"toStartTime": as_of.isoformat(), "fields": "core,basic,metadata", "limit": "100"}
    if since is not None:
        query["fromStartTime"] = since.isoformat()
    previous = as_of
    for row in _langfuse_rows(query, project):
        start = timestamp(row.get("startTime", ""))
        if start >= as_of or start > previous or (since is not None and start < since):
            raise TraceError(
                "Cannot verify recency: Langfuse rows are outside the cutoff or out of order."
            )
        previous = start
        primary = _attrs(row).get("switchyard.call_role") == "primary"
        yield start, identifier(row.get("traceId")), identifier(row.get("id")) if primary else None
