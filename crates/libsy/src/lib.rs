// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![warn(missing_docs)]
#![doc = include_str!("../README.md")]

mod core;
pub use core::algorithm::{
    Algorithm, AnswerSummary, Call, CallDecision, CallModel, Driver, RoutingOutcome, RuntimeModels,
    SessionGuard, Step, StepStream, drive,
};
pub use core::classifier::{Classification, Classifier, Score};
pub use core::processor::{Event, Processor};
pub use core::state::{State, StateValue};
pub use switchyard_observability::{JudgeDecision, OutcomeMetadata};

mod error;
pub use error::{DriverError, LibsyError, Result};

mod algorithms;
pub use algorithms::advisor_gate::{AdvisorGate, AdvisorGateConfig, GateTrigger};
pub use algorithms::composite::{CompositeJudgeConfig, CompositeRouter};
pub use algorithms::delegation::{Delegate, Delegation, Review};
pub use algorithms::infra::InfraPolicy;
pub use algorithms::llm_class::{
    CapabilityJudgeConfig, CustomClassifierConfig, CustomClassifierPolicy, DEFAULT_UNMATCHED_STEPS,
    DecisionChoice, DecisionJudgeConfig, DirectClassifierConfig, LlmCapabilityConfig,
    LlmClassifierConfig, LlmTaskClassifier, TaskClassifierConfig,
};
pub use algorithms::noop::Noop;
pub use algorithms::passthrough::Passthrough;
pub use algorithms::rand::{Random, RandomClassifier};
pub use algorithms::stage::{CategoricalFallback, LlmFallback, StageRouter, StageRouterConfig};
pub use algorithms::subagent::{SubagentRouter, SubagentRouterConfig};
pub use algorithms::util::affinity::{AffinityRouter, ClassifyTrigger};
pub use algorithms::util::classifier_contract::{
    ClassifierContractConfig, ClassifierResponseFormat,
};
pub use algorithms::util::escalation::{DeescalationConfig, EscalationJudgeConfig};
pub use algorithms::util::prompts::prepend_system_prompt;
pub use algorithms::util::subagent::{SubagentGate, SubagentOverride};
pub use algorithms::util::target_pool::TargetPool;
pub use algorithms::util::tool_signals::{DEFAULT_RECENT_WINDOW, ToolSemantics, ToolSignals};
pub use algorithms::vgr::{
    ACTIVE_APPROVAL, BreakerConfig, KillSwitch, ServingMode, Targets as VgrTargets, Vgr, VgrConfig,
};

// Stage-router scoring and tier selection — the shared signal-driven routing
// core (scorer, picker, and the `StageClassifier`).
pub use algorithms::util::stage::{
    CodingAgentDimensions, DecisionSource, HandoffCondition, HandoffNoteConfig, PickOutcome,
    PickerMode, RejectedOutput, ScoreResult, StageClassifier, Tier, clear_fall_open,
    dimensions_from_signal, pick_tier, retry_tier, score_signal, set_fall_open,
};

mod observability;
