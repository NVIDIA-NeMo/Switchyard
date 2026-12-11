// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-scoped observations of terminal completion attempts.

use std::{future::Future, sync::Arc};

use serde::Serialize;
use switchyard_protocol::{ModelId, Usage};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    CompletionAttempt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Success,
    Error,
    Cancelled,
}

/// Usage and outcome for one physical completion attempt.
#[derive(Clone, Debug, Serialize)]
pub struct Record {
    pub id: String,
    pub unit: Unit,
    pub logical_call_id: String,
    pub attempt: u64,
    pub usage_final: bool,
    pub target: ModelId,
    pub provider_model: ModelId,
    pub outcome: Outcome,
    pub usage: Option<Usage>,
}

pub type Observer = Arc<dyn Fn(&Record) + Send + Sync>;

tokio::task_local! { static OBSERVER: Observer; }

/// Observe terminal completion attempts made by this future.
/// In-flight attempts retain the observer across cancellation.
pub async fn observe<T>(observer: Observer, future: impl Future<Output = T>) -> T {
    OBSERVER.scope(observer, future).await
}

pub(crate) struct Guard {
    observer: Observer,
    pub(crate) record: Record,
}

impl Guard {
    pub(crate) fn logical_call_id() -> Option<String> {
        OBSERVER.try_with(|_| uuid::Uuid::now_v7().to_string()).ok()
    }

    pub(crate) fn new(
        target: &ModelId,
        provider_model: &ModelId,
        logical_call_id: &str,
        attempt: u64,
    ) -> Option<Self> {
        OBSERVER
            .try_with(|observer| {
                let record = Record {
                    id: uuid::Uuid::now_v7().to_string(),
                    unit: Unit::CompletionAttempt,
                    logical_call_id: logical_call_id.to_owned(),
                    attempt,
                    usage_final: false,
                    target: target.clone(),
                    provider_model: provider_model.clone(),
                    outcome: Outcome::Cancelled,
                    usage: None,
                };
                Self {
                    observer: observer.clone(),
                    record,
                }
            })
            .ok()
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        (self.observer)(&self.record);
    }
}
