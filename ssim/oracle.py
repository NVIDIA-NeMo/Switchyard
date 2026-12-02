# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-task oracles preserve every equally good target."""

from collections.abc import Callable, Mapping

from .dataset import Record

Oracle = Callable[[Mapping[str, Record]], frozenset[str]]


def maximum_reward(outcomes: Mapping[str, Record]) -> frozenset[str]:
    """Return all targets tied for the highest observed reward."""
    best = max(record.observed_reward for record in outcomes.values())
    return frozenset(
        target for target, record in outcomes.items() if record.observed_reward == best
    )


def minimum_cost(outcomes: Mapping[str, Record]) -> frozenset[str]:
    """Return all targets tied for the lowest observed cost."""
    best = min(record.observed_cost for record in outcomes.values())
    return frozenset(target for target, record in outcomes.items() if record.observed_cost == best)


def reward_then_cost(outcomes: Mapping[str, Record]) -> frozenset[str]:
    """Maximize reward, then minimize cost, preserving remaining ties."""
    return minimum_cost({target: outcomes[target] for target in maximum_reward(outcomes)})


ORACLES: dict[str, Oracle] = {
    "maximum_reward": maximum_reward,
    "minimum_cost": minimum_cost,
    "reward_then_cost": reward_then_cost,
}
