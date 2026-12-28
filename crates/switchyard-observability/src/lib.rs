// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared observations from routing and model calls.

#![warn(missing_docs)]

mod observation;
mod outcome_metadata;

pub use observation::{
    ModelCallObservation, ObservedCall, RequestAccounting, RunObservation, RunObserver,
};
pub use outcome_metadata::{JudgeDecision, OutcomeMetadata};
