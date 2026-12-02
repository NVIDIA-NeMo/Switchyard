# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native TOML-configured task-classifier execution."""

from collections.abc import Mapping
from os import PathLike
from typing import TYPE_CHECKING

from switchyard_rust._native import load_native

if TYPE_CHECKING:
    from switchyard_rust.libsy import RoutingOutcome

    class Runner:
        @staticmethod
        def load(path: str | PathLike[str], *, model: str | None = None) -> "Runner": ...

        @property
        def model(self) -> str: ...

        @property
        def targets(self) -> list[str]: ...

        def decide(
            self,
            request: Mapping[str, object],
            *,
            headers: Mapping[str, str] | None = None,
            timeout: float = 60.0,
        ) -> RoutingOutcome: ...


def __getattr__(name: str) -> object:
    if name == "Runner":
        return load_native().runner.Runner
    raise AttributeError(name)


__all__ = ["Runner"]
