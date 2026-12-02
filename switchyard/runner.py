# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blocking native classifier decisions, without serving a completion."""

from switchyard_rust.runner import Runner

__all__ = ["Runner"]
