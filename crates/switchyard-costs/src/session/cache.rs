// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! This file predicts the prefill of an agent's next call on a model, for
//! cache-aware routing.
//!
//! [`SessionState::predict_prefill`] says how many prompt tokens the call has and
//! how many of them the model cannot reuse. A router calls it for the model that
//! serves an agent and for another one, and compares the two answers before it
//! moves the agent. This file reads token counts from the session's completed
//! calls. It reads no prices.
//!
//! # What a model reuses
//!
//! A model computes internal state for every token of a prompt. That state is
//! the model's key-value (KV) cache. A model server can keep the state for the
//! start of a prompt and reuse it when a later request starts with the same
//! tokens. The usage of an answer reports the reused tokens as cache reads. The
//! tokens that the model does not reuse are the ones it has to process again,
//! which is the work that this file counts.
//!
//! A request reuses kept state only when the same model computed it, the request
//! starts with the same tokens, the server still keeps the state, and the request
//! reaches a machine that holds it. This file does not check those conditions
//! one by one. It measures the share of the prompt that the model reused on the
//! agent's earlier calls of the same kind, and it assumes that the next call
//! reuses the same share.
//!
//! # What this file models
//!
//! - **Prompt size.** Each model counts tokens in its own way. For every
//!   completed call, the host records the size in bytes of the prompt that it
//!   sent (`kv_prompt_bytes`). `predict_peak` divides each call's prompt tokens
//!   by those bytes, takes the median for the model, and multiplies it by the
//!   size of the next prompt. The prompt tokens of a call are its input tokens
//!   plus its cache reads plus its cache writes, because `Usage` counts the
//!   three apart.
//! - **Reply size.** `predict_peak` takes the median output of the model's
//!   calls. When at least `MIN_SAMPLES` of them ran with the reasoning effort of
//!   the next call (`kv_reasoning_effort`), it uses only those.
//! - **Peak KV tokens.** The model holds state for the prompt and for the reply
//!   that it writes, so the peak is the predicted prompt plus the predicted reply.
//! - **Reuse on a stay.** When the model served the agent's latest call,
//!   `predict_reuse` reads the agent's earlier calls that stayed on the model:
//!   the model also served the call before.
//! - **Reuse on a return.** When another model served the agent's latest call,
//!   `predict_reuse` reads the agent's earlier calls that returned to the model:
//!   the model had served the agent before, and another model served the call
//!   before. A model reuses less on a return, because the conversation grew
//!   while the other model served it and the kept state can be gone.
//! - **Recent reuse.** `predict_reuse` reads the `REUSE_WINDOW` most recent of
//!   those calls. It divides their cache reads by their prompt tokens and applies
//!   that share to the predicted prompt.
//! - **Unknowns.** `predict_prefill` returns `None` when the model has fewer than
//!   `MIN_SAMPLES` calls with a recorded prompt size or with an output count, or
//!   fewer than `MIN_REUSE_SAMPLES` calls of the kind it needs. Stage then
//!   follows its own decision.
//!
//! # What this file does not model
//!
//! Each item names the assumption that this file makes instead.
//!
//! - **Other sessions.** Every sample comes from this session, so each session
//!   starts with none. Token counts per byte from other sessions would be usable,
//!   and this file does not read them.
//! - **A first switch.** Reuse on a return needs `MIN_REUSE_SAMPLES` earlier
//!   returns to the model by this agent. Before that, and for a model that has
//!   not served the agent, the reuse is unknown and Stage follows its own
//!   decision.
//! - **Time.** This file has no clock. A server drops kept state after a time
//!   without use, and a long pause before the next call can lose it. This file
//!   assumes the share that the earlier calls of the same kind measured.
//! - **A long stay.** While one model keeps the agent, the conversation grows
//!   and the other model has cached none of the growth. This file applies the
//!   share that earlier returns measured, whatever the length of the stay, so
//!   after a long stay it can predict more reuse on a return than the model has.
//! - **Prompt content.** The size of a prompt is the size of its instructions,
//!   messages and tool definitions as JSON. An image or another encoded
//!   attachment adds many bytes for few tokens. The median limits the effect of
//!   such a call on the token count per byte.
//! - **A rewritten conversation.** After a caller compacts or truncates the
//!   history, the next call reads less. This file learns that only from the
//!   lower read count of that call.
//! - **Side requests.** This file assumes that one pair of session ID and agent
//!   ID identifies one growing conversation. A title or summary request under
//!   the same IDs counts as a call of that conversation.
//! - **Overlapping calls.** This file reads the calls in the order in which they
//!   completed and assumes that one agent's calls do not overlap.
//! - **Failed calls.** A failed call is not a sample, and it does not count as the
//!   agent's latest call. A call that reported no usage or no input count is not
//!   a sample.
//! - **Unreported reads.** Usage without a read count still gives a prompt size,
//!   with the reads counted as zero. It is not a reuse sample, because the
//!   provider has not said whether it reused anything. A reported zero is a
//!   sample: the model reused nothing.

use std::io;

use serde::Serialize;
use switchyard_protocol::LlmRequest;

use super::{ModelId, SessionCall, SessionState};

/// The request metadata key for the size in bytes of the prompt that the host sent.
const PROMPT_BYTES: &str = "kv_prompt_bytes";
/// The request metadata key for the reasoning effort that the host sent.
const REASONING_EFFORT: &str = "kv_reasoning_effort";
/// A model needs this many calls with a recorded prompt size, and this many with
/// an output count, before this file predicts the size of its next call.
const MIN_SAMPLES: usize = 3;
/// A model needs this many of the agent's stays, or returns, before this file
/// predicts how much of the next prompt it reuses.
const MIN_REUSE_SAMPLES: usize = 2;
/// The reuse share comes from this many of the most recent stays, or returns.
const REUSE_WINDOW: usize = 8;

/// Returns the size in bytes of a request's prompt: its instructions, messages and
/// tool definitions as JSON. The host records this size for the request that it
/// sends, and a router passes it for the request that it routes, so that both
/// sides measure a prompt in the same way. A prompt that does not serialize has a size
/// of zero, which is not a sample.
pub fn prompt_bytes(request: &LlmRequest) -> u64 {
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

/// The route target that answered. A call whose response does not name it falls
/// back to the provider model ID, which matches no target of a route.
fn served_model(call: &SessionCall) -> &ModelId {
    let served = call.response_metadata.as_ref();
    served
        .and_then(|metadata| metadata.served_model.as_ref())
        .unwrap_or(&call.outcome.selected_model)
}

/// These are one answer's token counts.
struct Tokens {
    /// The prompt: input tokens plus cache reads plus cache writes.
    input: u64,
    /// The cache reads. `None` means that the provider did not report them, which
    /// differs from a reported zero.
    cached: Option<u64>,
    /// The reply, with its reasoning when the provider counts it.
    output: Option<u64>,
}

impl Tokens {
    fn of(call: &SessionCall) -> Option<Self> {
        let usage = call.outcome.usage.as_ref();
        let usage = usage.filter(|_| call.outcome.is_success)?;
        let cached = usage.cached_input_tokens();
        let written = usage.cache_creation_input_tokens().unwrap_or(0);
        let input = usage.input_tokens?;
        Some(Self {
            input: input
                .checked_add(cached.unwrap_or(0))?
                .checked_add(written)?,
            cached,
            output: usage.output_tokens,
        })
    }
}

/// Returns what the host recorded under `key` for the request of this call.
fn recorded<'a>(call: &'a SessionCall, key: &str) -> Option<&'a str> {
    let extra = call.request_metadata.as_ref()?.extra_metadata.as_ref()?;
    extra.get(key).map(String::as_str)
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

/// This is the prediction for an agent's next call on one model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct PrefillPrediction {
    /// The prompt in the model's own token count.
    pub input: u64,
    /// The prompt tokens that the model has to process because it cannot read them
    /// from its cache. Never more than `input`.
    pub uncached: u64,
    /// The reply in the model's own token count. The prompt plus the reply is the
    /// most tokens that the model holds state for during the call.
    pub output: u64,
}

impl SessionCall {
    /// Records the request of this call as the host sent it, after the host's own
    /// changes to the request for the model: the size of its prompt from
    /// [`prompt_bytes`], and its reasoning effort when it has one.
    pub fn record_sent_request(&mut self, prompt_bytes: u64, effort: Option<&str>) {
        let metadata = self.request_metadata.get_or_insert_default();
        let extra = metadata.extra_metadata.get_or_insert_default();
        extra.insert(PROMPT_BYTES.to_owned(), prompt_bytes.to_string());
        if let Some(effort) = effort {
            extra.insert(REASONING_EFFORT.to_owned(), effort.to_owned());
        }
    }
}

impl SessionState {
    /// Returns this agent's successful calls, oldest first. `None` identifies the
    /// root agent.
    fn agent_calls<'a, 'b>(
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
        self.agent_calls(agent).next_back().map(served_model)
    }

    /// Predicts this agent's next call on `model`, for a prompt of `prompt_bytes`
    /// bytes sent with the reasoning effort `effort`. Returns `None` when the
    /// session has too few completed calls to predict the size of the call or the
    /// share of its prompt that the model reuses.
    pub fn predict_prefill(
        &self,
        agent: Option<&str>,
        model: &ModelId,
        prompt_bytes: u64,
        effort: Option<&str>,
    ) -> Option<PrefillPrediction> {
        let (input, output) = self.predict_peak(model, prompt_bytes, effort)?;
        let uncached = input - self.predict_reuse(agent, model, input)?;
        Some(PrefillPrediction {
            input,
            uncached,
            output,
        })
    }

    /// Predicts the prompt and the reply of a call on `model`, in tokens, from
    /// every call of the session that the model served.
    fn predict_peak(
        &self,
        model: &ModelId,
        prompt_bytes: u64,
        effort: Option<&str>,
    ) -> Option<(u64, u64)> {
        let (mut ratios, mut outputs, mut same_effort) = (Vec::new(), Vec::new(), Vec::new());
        for call in self
            .calls()
            .iter()
            .filter(|call| served_model(call) == model)
        {
            let Some(tokens) = Tokens::of(call) else {
                continue;
            };
            let bytes = recorded(call, PROMPT_BYTES).and_then(|bytes| bytes.parse::<u64>().ok());
            if let Some(bytes) = bytes.filter(|bytes| *bytes > 0) {
                ratios.push(tokens.input as f64 / bytes as f64);
            }
            if let Some(output) = tokens.output {
                outputs.push(output as f64);
                if effort.is_some() && recorded(call, REASONING_EFFORT) == effort {
                    same_effort.push(output as f64);
                }
            }
        }
        if same_effort.len() >= MIN_SAMPLES {
            outputs = same_effort;
        }
        if ratios.len().min(outputs.len()) < MIN_SAMPLES {
            return None;
        }
        let input = (prompt_bytes as f64 * median(&mut ratios)).round() as u64;
        Some((input, median(&mut outputs).round() as u64))
    }

    /// Predicts how many of the `input` prompt tokens `model` reads from its cache
    /// on this agent's next call.
    fn predict_reuse(&self, agent: Option<&str>, model: &ModelId, input: u64) -> Option<u64> {
        // The next call is a stay when the model served the latest call, and a
        // return otherwise.
        let stay = self.last_model(agent)? == model;
        // The cache reads and prompt tokens of the most recent calls of that kind.
        let mut samples = [(0, 0); REUSE_WINDOW];
        let mut count = 0;
        let mut served_before = false;
        let mut previous = None;
        for call in self.agent_calls(agent) {
            let served = served_model(call);
            if served == model {
                // A first use is neither a stay nor a return.
                let stayed = previous == Some(model);
                if served_before
                    && stayed == stay
                    && let Some(tokens) = Tokens::of(call).filter(|tokens| tokens.input > 0)
                    && let Some(cached) = tokens.cached
                {
                    samples[count % REUSE_WINDOW] = (cached, tokens.input);
                    count += 1;
                }
                served_before = true;
            }
            previous = Some(served);
        }
        if count < MIN_REUSE_SAMPLES {
            return None;
        }
        // An unused slot adds nothing to either sum.
        let (cached, total) = samples.iter().fold((0.0, 0.0), |(cached, total), sample| {
            (cached + sample.0 as f64, total + sample.1 as f64)
        });
        Some(((input as f64 * cached / total).round() as u64).min(input))
    }
}
