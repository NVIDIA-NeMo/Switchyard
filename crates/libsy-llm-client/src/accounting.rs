// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-scoped observations of issued and settled provider work.

use std::{future::Future, sync::Arc};

use serde::Serialize;
use switchyard_protocol::{ModelId, Usage};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    Decision,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Success,
    Error,
    Cancelled,
}

/// An issued record and its terminal record share an ID. Issued records have no outcome.
#[derive(Clone, Debug, Serialize)]
pub struct Record {
    pub id: String,
    pub unit: Unit,
    pub target: ModelId,
    pub provider_model: ModelId,
    pub outcome: Option<Outcome>,
    pub usage: Option<Usage>,
}

pub type Observer = Arc<dyn Fn(&Record) + Send + Sync>;

tokio::task_local! { static OBSERVER: Observer; }

/// Observe provider work issued by this future. Guards retain the observer across cancellation.
pub async fn observe<T>(observer: Observer, future: impl Future<Output = T>) -> T {
    OBSERVER.scope(observer, future).await
}

pub(crate) struct Guard {
    observer: Observer,
    pub(crate) record: Record,
}

impl Guard {
    pub(crate) fn start(unit: Unit, target: &ModelId, provider_model: &ModelId) -> Option<Self> {
        OBSERVER
            .try_with(|observer| {
                let record = Record {
                    id: uuid::Uuid::now_v7().to_string(),
                    unit,
                    target: target.clone(),
                    provider_model: provider_model.clone(),
                    outcome: None,
                    usage: None,
                };
                observer(&record);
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
        self.record.outcome.get_or_insert(Outcome::Cancelled);
        (self.observer)(&self.record);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;

    #[tokio::test]
    async fn dropping_an_issued_decision_emits_one_terminal_record() {
        let records = Arc::new(Mutex::new(Vec::new()));
        let captured = records.clone();
        let future = observe(
            Arc::new(move |record| captured.lock().push(record.clone())),
            async {
                let _guard =
                    Guard::start(Unit::Decision, &"judge".into(), &"provider/model".into());
                std::future::pending::<()>().await;
            },
        );
        let mut future = Box::pin(future);
        assert!(futures::poll!(&mut future).is_pending());
        drop(future);
        let records = records.lock();
        assert_eq!(records.len(), 2);
        assert!(records[0].outcome.is_none());
        assert_eq!(records[0].id, records[1].id);
        assert_eq!(records[1].outcome, Some(Outcome::Cancelled));
        assert!(records[1].usage.is_none());
    }
}
