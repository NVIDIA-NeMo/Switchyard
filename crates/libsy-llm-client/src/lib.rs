// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP LLM client that speaks Switchyard's neutral IR directly.
//!
//! [`TranslatingLlmClient`] maps a model name (and the wire format resolved from
//! the request) to a [`Backend`],
//! encodes a [`switchyard_protocol::Request`] to that backend's wire format via
//! `switchyard-translation`, applies auth and forwards caller headers, makes the
//! HTTP call with a shared [`reqwest::Client`], and decodes the wire response
//! back to a [`switchyard_protocol::Response`] — supporting both buffered and
//! streamed responses.
//!
//! [`SystemOneClient`] serves typed decision requests. Register decision targets
//! with [`ClientRouter::new_with_decision_clients`] or
//! [`ClientRouter::single_with_decision_clients`] to serve them alongside LLM calls.
//!
//! [`run()`] pairs the client with a libsy algorithm: it drives
//! [`switchyard_libsy::Algorithm::run_stream`], serves routing-time calls, and makes the terminal
//! answer call from the routing outcome when needed. A host that just wants the answer does not
//! have to drive the step stream itself.

mod attempt_usage;
pub mod backend;
pub mod client;
mod decision_endpoint;
pub mod error;
#[cfg(feature = "media")]
mod media;
pub mod metrics;
mod observability;
pub mod observed_translation;
mod openai_decisions;
mod payload_capture;
mod responses_reasoning;
pub mod run;
mod system_one;
mod usage_stats;

pub use backend::{Backend, DEFAULT_MAX_RETRIES, HttpBackendConfig};
pub use client::{AuxiliaryOperation, ModelConfig, TranslatingLlmClient};
pub use error::{LlmClientError, Result};
pub use openai_decisions::OpenAiDecisionClient;
pub use payload_capture::with_payload_capture;
pub use run::{
    ClientRouter, DecisionBinding, SessionCallObserver, decide, decide_with_accounting,
    decide_with_observer, run, run_with_accounting, run_with_session_observer,
};
pub use switchyard_observability::{
    ModelCallObservation, RequestAccounting, RunObservation, RunObserver,
};
pub use switchyard_protocol::{MediaConfig, ResponsesReasoningPolicy, VideoMode};
pub use switchyard_translation::RawEventStream;
pub use system_one::SystemOneClient;
pub use usage_stats::{AttemptTotals, Counter, UsageSnapshot, UsageStats};

/// Registers process-wide compatibility gauges with the global meter provider.
pub fn initialize_metrics() {
    metrics::initialize();
}
