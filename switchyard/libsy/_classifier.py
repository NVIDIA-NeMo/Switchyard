# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Classify text with a host callback and the native decision threshold."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import SupportsFloat, SupportsIndex

from switchyard_rust.libsy import _DecisionThreshold


@dataclass(frozen=True, slots=True)
class DecisionResult:
    """A match means the score strictly exceeded the cutoff."""

    score: float
    cutoff: float
    matched: bool


class DecisionClassifier:
    """Apply a cutoff to a host score or a group of choice probabilities.

    With ``choices``, the callback must supply a probability for every named
    choice. Without it, the callback returns a finite score in cutoff units.
    """

    def __init__(
        self,
        *,
        decide: Callable[[str], Awaitable[float | Mapping[str, float]]],
        cutoff: float,
        choices: Sequence[str] | None = None,
    ) -> None:
        if not callable(decide):
            raise TypeError("decide must be callable")
        if isinstance(cutoff, bool) or not isinstance(cutoff, (SupportsFloat, SupportsIndex)):
            raise TypeError("cutoff must be a number")
        if isinstance(choices, str):
            raise TypeError("choices must be a sequence of choice IDs, not a string")
        self._cutoff = float(cutoff)
        self._threshold = _DecisionThreshold(self._cutoff, choices)
        self._decide = decide

    async def classify(self, text: str) -> DecisionResult:
        """Pass the original text to the callback. Errors and cancellation propagate."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text.strip():
            raise ValueError("text must contain non-whitespace characters")
        answer = await self._decide(text)
        value = dict(answer) if isinstance(answer, Mapping) else answer
        if isinstance(value, bool) or (
            isinstance(value, dict) and any(isinstance(p, bool) for p in value.values())
        ):
            raise ValueError("expected a numeric score or probabilities")
        score, matched = self._threshold.evaluate(value)
        return DecisionResult(score=score, cutoff=self._cutoff, matched=matched)
