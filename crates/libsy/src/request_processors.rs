// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prepare a selected model's outbound request before dispatch.

mod tool_output_pruning;
pub use tool_output_pruning::ToolOutputPruner;

use async_trait::async_trait;
use switchyard_observability::RunObserver;
use switchyard_protocol::{LlmRequest, ModelId};

/// A request transformation applied in registration order to each completion candidate.
#[async_trait]
pub trait RequestProcessor: Send + Sync {
    /// Update the candidate's copy, keeping any preserved wire body consistent.
    async fn prepare(
        &self,
        target: &ModelId,
        request: &mut LlmRequest,
        observer: Option<&RunObserver>,
    );
}
