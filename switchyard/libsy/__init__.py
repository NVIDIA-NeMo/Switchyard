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
    Step,
    TaskClassifierConfig,
)

from . import algorithms as algorithms
from .evidence import ContextReuse, DocumentSpan, EvidenceReuse, SourceReference

__all__ = [
    "Algorithm",
    "AlgorithmFactory",
    "ConfiguredAlgorithm",
    "ContextReuse",
    "ContextWindowExceededError",
    "CustomClassifierConfig",
    "DecisionCall",
    "DeescalationConfig",
    "DocumentSpan",
    "EscalationClassifierConfig",
    "EvidenceReuse",
    "LibsyError",
    "LlmClassifierConfig",
    "LlmFallback",
    "LlmResponse",
    "ModelCall",
    "OutcomeMetadata",
    "RoutingOutcome",
    "SourceReference",
    "Step",
    "TaskClassifierConfig",
    "algorithms",
]
