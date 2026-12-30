# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run Rust-owned libsy algorithms with Python-hosted model clients."""

from switchyard_rust.libsy import (
    Algorithm,
    AlgorithmFactory,
    ConfiguredAlgorithm,
    ContextWindowExceededError,
    CustomClassifierConfig,
    DecisionCall,
    DeescalationConfig,
    EscalationClassifierConfig,
    LibsyError,
    LlmClassifierConfig,
    LlmFallback,
    LlmResponse,
    ModelCall,
    OutcomeMetadata,
    RoutingOutcome,
    SessionKey,
    Step,
    TaskClassifierConfig,
    session_close_id,
    session_key,
)

from . import algorithms as algorithms
from ._classifier import DecisionClassifier, DecisionResult

__all__ = [
    "Algorithm",
    "AlgorithmFactory",
    "ConfiguredAlgorithm",
    "ContextWindowExceededError",
    "CustomClassifierConfig",
    "DecisionCall",
    "DecisionClassifier",
    "DecisionResult",
    "DeescalationConfig",
    "EscalationClassifierConfig",
    "LibsyError",
    "LlmClassifierConfig",
    "LlmFallback",
    "LlmResponse",
    "ModelCall",
    "OutcomeMetadata",
    "RoutingOutcome",
    "SessionKey",
    "Step",
    "TaskClassifierConfig",
    "algorithms",
    "session_close_id",
    "session_key",
]
