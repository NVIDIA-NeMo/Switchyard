// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prompt measurements and normalized usage for completed calls.

use std::io;

use switchyard_protocol::LlmRequest;

use super::{ModelId, SessionCall, SessionState};

/// Metadata key for the normalized prompt measurement taken at dispatch.
const PROMPT_BYTES: &str = "kv_prompt_bytes";
/// Metadata key for the reasoning effort applied to the dispatched request.
const REASONING_EFFORT: &str = "kv_reasoning_effort";

/// Returns the size in bytes of a request's prompt: its instructions, messages and
/// tool definitions as JSON. The host records this size for the request that it
/// sends, and a router passes it for the request that it routes, so that both
/// sides measure a prompt in the same way. A prompt that does not serialize has a size
/// of zero, which is not a sample.
pub fn prompt_bytes(request: &LlmRequest) -> u64 {
    // Count serialized bytes without allocating a second copy of the prompt.
    struct Count(u64);
    impl io::Write for Count {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 += bytes.len() as u64;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    let prompt = (&request.instructions, &request.messages, &request.tools);
    serde_json::to_writer(&mut count, &prompt).map_or(0, |()| count.0)
}

impl SessionCall {
    /// Records the prepared prompt size and effective reasoning effort.
    pub fn record_sent_request(&mut self, prompt_bytes: u64, effort: Option<&str>) {
        let metadata = self.request_metadata.get_or_insert_default();
        let extra = metadata.extra_metadata.get_or_insert_default();
        extra.insert(PROMPT_BYTES.to_owned(), prompt_bytes.to_string());
        if let Some(effort) = effort {
            extra.insert(REASONING_EFFORT.to_owned(), effort.to_owned());
        }
    }

    fn recorded(&self, key: &str) -> Option<&str> {
        self.request_metadata
            .as_ref()?
            .extra_metadata
            .as_ref()?
            .get(key)
            .map(String::as_str)
    }

    /// The size of the prepared prompt, when the host recorded a valid measurement.
    pub fn sent_prompt_bytes(&self) -> Option<u64> {
        self.recorded(PROMPT_BYTES)?
            .parse::<u64>()
            .ok()
            .filter(|bytes| *bytes > 0)
    }

    /// The effective reasoning effort recorded by the host.
    pub fn sent_reasoning_effort(&self) -> Option<&str> {
        self.recorded(REASONING_EFFORT)
    }

    /// Total input tokens for a successful call, including cache reads and writes.
    /// An absent cache-read field contributes zero here. Consumers that estimate
    /// reuse can check the original optional field to distinguish unknown from zero.
    pub fn prompt_tokens(&self) -> Option<u64> {
        let usage = self
            .outcome
            .usage
            .as_ref()
            .filter(|_| self.outcome.is_success)?;
        usage
            .input_tokens?
            .checked_add(usage.cached_input_tokens().unwrap_or(0))?
            .checked_add(usage.cache_creation_input_tokens().unwrap_or(0))
    }
}

impl SessionState {
    /// Returns this agent's successful calls, oldest first. `None` identifies the
    /// root agent.
    pub fn agent_calls<'a, 'b>(
        &'a self,
        agent: Option<&'b str>,
    ) -> impl DoubleEndedIterator<Item = &'a SessionCall> + use<'a, 'b> {
        self.calls().iter().filter(move |call| {
            let metadata = call.request_metadata.as_ref();
            call.outcome.is_success && metadata.is_some_and(|m| m.agent_id.as_deref() == agent)
        })
    }

    /// The target that served this agent's latest successful call.
    pub fn last_model(&self, agent: Option<&str>) -> Option<&ModelId> {
        self.agent_calls(agent)
            .next_back()
            .map(SessionCall::served_model)
    }
}
