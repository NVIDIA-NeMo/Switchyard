# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock

import pytest

from switchyard.libsy import DecisionClassifier, DecisionResult


async def test_raw_score_and_strict_cutoff() -> None:
    decide = AsyncMock(side_effect=[2.5, 2.75])
    classifier = DecisionClassifier(decide=decide, cutoff=2.5)
    text = "  résumé\n東京  "
    assert await classifier.classify(text) == DecisionResult(2.5, 2.5, False)
    decide.assert_awaited_once_with(text)
    assert await classifier.classify("another task") == DecisionResult(2.75, 2.5, True)


async def test_result_reports_the_cutoff_used_for_comparison() -> None:
    cutoff = 2**53 + 3
    classifier = DecisionClassifier(decide=AsyncMock(return_value=float(cutoff)), cutoff=cutoff)
    result = await classifier.classify("a task")
    assert result == DecisionResult(float(cutoff), float(cutoff), False)


async def test_sum_selected_choices_and_require_all_of_them() -> None:
    decide = AsyncMock(side_effect=[{"a": 0.25, "b": 0.375, "c": 0.375}, {"a": 0.25}])
    classifier = DecisionClassifier(decide=decide, cutoff=0.5, choices=["a", "b"])
    assert await classifier.classify("a task") == DecisionResult(0.625, 0.5, True)
    with pytest.raises(ValueError, match="missing probability for b"):
        await classifier.classify("another task")


async def test_validate_before_calling_and_propagate_host_errors() -> None:
    decide = AsyncMock(side_effect=TimeoutError)
    classifier = DecisionClassifier(decide=decide, cutoff=0.5)
    with pytest.raises(ValueError, match="text"):
        await classifier.classify(" \t")
    decide.assert_not_awaited()
    with pytest.raises(TimeoutError):
        await classifier.classify("a task")
