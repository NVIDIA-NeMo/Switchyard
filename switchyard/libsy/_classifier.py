# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify text with a host scorer through the native decision stream."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import SupportsFloat, SupportsIndex

from switchyard_rust.libsy import OutcomeMetadata, Step, _DecisionPolicy

_MODELS = {
    "judge": ["host"],
    "capable": ["match"],
    "efficient": ["no_match"],
    "any": ["match", "no_match"],
}


@dataclass(frozen=True, slots=True)
class DecisionResult:
    """The final choice and its routing evidence. Fallback has no score."""

    score: float | None
    cutoff: float
    matched: bool
    metadata: OutcomeMetadata


class DecisionClassifier:
    """Apply a cutoff to a host score or a group of choice probabilities.

    With ``choices``, the callback must supply a probability for every named
    choice. Without it, the callback returns a finite score in cutoff units.
    On failure, ``matched`` takes the configured fallback value.
    """

    def __init__(
        self,
        *,
        decide: Callable[[str], Awaitable[float | Mapping[str, float]]],
        cutoff: float,
        choices: Sequence[str] | None = None,
        fallback: bool = True,
    ) -> None:
        if not callable(decide):
            raise TypeError("decide must be callable")
        if isinstance(cutoff, bool) or not isinstance(cutoff, (SupportsFloat, SupportsIndex)):
            raise TypeError("cutoff must be a number")
        if isinstance(choices, str):
            raise TypeError("choices must be a sequence of choice IDs, not a string")
        self._cutoff = float(cutoff)
        self._policy = _DecisionPolicy(self._cutoff, choices, fallback)
        self._decide = decide

    async def classify(self, text: str) -> DecisionResult:
        """Run one decision and return its native outcome metadata."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text.strip():
            raise ValueError("text must contain non-whitespace characters")
        score: float | None = None

        async def answer() -> dict[str, object]:
            nonlocal score
            raw = await self._decide(text)
            value = dict(raw) if isinstance(raw, Mapping) else raw
            if isinstance(value, bool) or (
                isinstance(value, dict) and any(isinstance(p, bool) for p in value.values())
            ):
                raise ValueError("expected a numeric score or probabilities")
            score, matched = self._policy.evaluate(value)
            choice = {"selected": "capable" if matched else "efficient"}
            return {"answers": {"route": {"value": {"type": "choice", "data": choice}}}}

        message = {"role": "user", "content": [{"type": "text", "text": text}]}
        async for step in self._policy.router.run_stream({"messages": [message]}, _MODELS):
            if isinstance(step, Step.CallDecision):
                work = asyncio.create_task(answer())
                await step.call.respond(work)
                if work.cancelled():
                    raise asyncio.CancelledError
            elif isinstance(step, Step.Done):
                outcome = step.outcome
                if outcome.metadata is None:
                    raise RuntimeError("missing decision metadata")
                matched = outcome.selected_model_ids[0] == "match"
                return DecisionResult(score, self._cutoff, matched, outcome.metadata)
        raise RuntimeError("decision stream ended without an outcome")
