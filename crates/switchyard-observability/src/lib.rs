// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared observations from routing and model calls.

#![warn(missing_docs)]

mod observation;
mod outcome_metadata;
mod usage_stats;

pub use observation::{RequestAccounting, RunObservation, RunObserver};
pub use outcome_metadata::{JudgeDecision, OutcomeMetadata};
pub use switchyard_protocol::{ModelCallObservation, ObservedCall};
pub use usage_stats::{AttemptTotals, Counter, UsageSnapshot, UsageStats};
