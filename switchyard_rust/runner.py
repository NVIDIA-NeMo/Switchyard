# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native TOML-configured routing decisions."""

from collections.abc import Mapping
from os import PathLike
from typing import TYPE_CHECKING

from switchyard_rust._native import load_native

if TYPE_CHECKING:
    from switchyard_rust.libsy import RoutingOutcome

    class Runner:
        @staticmethod
        def load(path: str | PathLike[str], *, model: str | None = None) -> "Runner":
            """Load a route from TOML; model selects its public ID."""
            ...

        @property
        def model(self) -> str:
            """Return the loaded route's public ID."""
            ...

        @property
        def targets(self) -> list[str]:
            """Return the route's completion target keys."""
            ...

        @property
        def classifier_mode(self) -> str | None:
            """Return the resolved classifier mode, or None for other algorithms."""
            ...

        def usage_stats(self) -> dict[str, object] | None:
            """Return local provider totals, or None if local accounting is off."""
            ...

        def decide(
            self,
            request: Mapping[str, object],
            *,
            headers: Mapping[str, str] | None = None,
            timeout: float = 60.0,
        ) -> RoutingOutcome:
            """Run routing-time calls within timeout seconds and return the outcome."""
            ...


def __getattr__(name: str) -> object:
    """Load the native Runner class on first access."""
    if name == "Runner":
        return load_native().runner.Runner
    raise AttributeError(name)


__all__ = ["Runner"]
