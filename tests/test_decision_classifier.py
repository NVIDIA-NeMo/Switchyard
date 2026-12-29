# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from unittest.mock import AsyncMock

import pytest

from switchyard.libsy import DecisionClassifier


async def test_raw_score_and_strict_cutoff() -> None:
    decide = AsyncMock(side_effect=[2.5, 2.75])
    classifier = DecisionClassifier(decide=decide, cutoff=2.5)
    text = "  résumé\n東京  "
    first = await classifier.classify(text)
    decide.assert_awaited_once_with(text)
    assert (first.score, first.cutoff, first.matched) == (2.5, 2.5, False)
    assert first.metadata.algorithm == "llm_task_classifier"
    assert first.metadata.evidence["selected"] == "efficient"
    second = await classifier.classify("another task")
    assert second.matched and second.metadata.evidence["selected"] == "capable"
    assert second.metadata.outcome_id != first.metadata.outcome_id


async def test_result_reports_the_cutoff_used_for_comparison() -> None:
    cutoff = 2**53 + 3
    classifier = DecisionClassifier(decide=AsyncMock(return_value=float(cutoff)), cutoff=cutoff)
    result = await classifier.classify("a task")
    assert result.score == result.cutoff == float(cutoff) and not result.matched


async def test_sum_selected_choices_and_fall_back_on_missing_probability() -> None:
    decide = AsyncMock(side_effect=[{"a": 0.25, "b": 0.375, "c": 0.375}, {"a": 0.25}])
    classifier = DecisionClassifier(decide=decide, cutoff=0.5, choices=["a", "b"], fallback=False)
    result = await classifier.classify("a task")
    assert result.score == 0.625 and result.matched
    failed = await classifier.classify("another task")
    assert failed.score is None and not failed.matched
    assert failed.metadata.evidence["source"] == "fail_open"


async def test_timeout_uses_native_fallback_and_cancellation_propagates() -> None:
    decide = AsyncMock(side_effect=[TimeoutError, asyncio.CancelledError])
    classifier = DecisionClassifier(decide=decide, cutoff=0.5)
    with pytest.raises(ValueError, match="text"):
        await classifier.classify(" \t")
    decide.assert_not_awaited()
    result = await classifier.classify("a task")
    assert result.score is None and result.matched
    assert result.metadata.evidence == {"source": "fail_open", "reason_code": "client_error"}
    with pytest.raises(asyncio.CancelledError):
        await classifier.classify("another task")
