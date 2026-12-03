// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Estimates call usage from completed Switchyard cost API records. Prompt size
//! calibration uses the target's calls in this session. Cache reuse is specific
//! to the agent and to whether it stays on a target or returns to it.

use std::collections::VecDeque;

use serde::Serialize;
use switchyard_costs::session::{ModelId, SessionState, Usage};

/// Evidence requirements for one part of the estimator.
#[derive(Clone, Copy)]
pub(super) struct SampleWindow {
    /// Minimum number of usable observations needed to make a prediction.
    minimum: usize,
    /// Maximum number of the most recent usable observations to consider.
    recent: usize,
}

/// Separate windows let a target learn prompt size before it has enough returns
/// to estimate reuse.
pub(super) struct Calibration {
    /// Target-level sizing samples from the session.
    pub(super) size: SampleWindow,
    /// Agent-level cache-read samples for the same transition type.
    pub(super) reuse: SampleWindow,
}

impl Default for Calibration {
    fn default() -> Self {
        Self {
            size: SampleWindow {
                minimum: 3,
                recent: 32,
            },
            reuse: SampleWindow {
                minimum: 2,
                recent: 8,
            },
        }
    }
}

/// Estimated token counts for one candidate. Included in the cache decision log.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub(super) struct UsagePrediction {
    /// Total prompt tokens, including predicted cache reads.
    pub(super) input: u64,
    /// Prompt tokens the target would need to process again.
    pub(super) uncached: u64,
    /// Estimated generated tokens, when the target has enough reported output.
    pub(super) output: Option<u64>,
    /// Estimated cache writes, included in uncached input.
    cache_write: u64,
    /// Estimated cache writes billed at the one-hour rate.
    cache_write_1h: u64,
    /// Number of measured prompts used for the input estimate.
    size_samples: usize,
    /// Number of matching stays or returns used for the cache estimate.
    reuse_samples: usize,
}

impl UsagePrediction {
    /// Builds the normalized usage accepted by the cost API.
    pub(super) fn usage(&self, include_output: bool) -> Usage {
        let mut cache =
            Usage::cache_details(Some(self.input - self.uncached), Some(self.cache_write));
        if let Some(cache) = &mut cache {
            cache.cache_creation_1h_input_tokens = Some(self.cache_write_1h);
        }
        Usage {
            input_tokens: Some(self.uncached - self.cache_write),
            output_tokens: if include_output { self.output } else { Some(0) },
            cache,
            ..Usage::default()
        }
    }
}

/// Estimates input, cache reads and writes, and output from cost API call records.
pub(super) fn predict(
    session: &SessionState,
    agent: Option<&str>,
    target: &ModelId,
    prompt_bytes: u64,
    calibration: &Calibration,
) -> Option<UsagePrediction> {
    if prompt_bytes == 0 {
        return None;
    }

    // The cost API supplies successful calls' inclusive prompt-token counts and
    // the byte measurements recorded at dispatch. Cache writes count as input.
    let calls = session
        .calls()
        .iter()
        .rev()
        .filter(|call| call.served_model() == target);
    // Native Responses continuations can report input tokens for provider-held
    // history. Dispatch only measures the prompt it sends, so these calls can
    // inflate the tokens-per-byte estimate.
    let mut ratios: Vec<_> = calls
        .clone()
        .filter_map(|call| Some(call.prompt_tokens()? as f64 / call.sent_prompt_bytes()? as f64))
        .take(calibration.size.recent)
        .collect();
    let size_samples = ratios.len();
    let input =
        (prompt_bytes as f64 * median(&mut ratios, calibration.size.minimum)?).round() as u64;
    let (cache, reuse_samples) = predict_cache(session, agent, target, input, calibration.reuse)?;
    let mut outputs: Vec<_> = calls
        .filter_map(|call| {
            let usage = call
                .outcome
                .usage
                .as_ref()
                .filter(|_| call.outcome.is_success)?;
            Some(usage.output_tokens? as f64)
        })
        .take(calibration.size.recent)
        .collect();
    let output = median(&mut outputs, calibration.size.minimum).map(|value| value.round() as u64);
    Some(UsagePrediction {
        input,
        uncached: input - cache.read,
        output,
        cache_write: cache.write,
        cache_write_1h: cache.write_1h,
        size_samples,
        reuse_samples,
    })
}

struct CacheTokens {
    read: u64,
    write: u64,
    write_1h: u64,
}

/// Projects the token-weighted cache shares of prior stays or returns.
fn predict_cache(
    session: &SessionState,
    agent: Option<&str>,
    target: &ModelId,
    input: u64,
    window: SampleWindow,
) -> Option<(CacheTokens, usize)> {
    let stays = session.last_model(agent)? == target;
    let mut previous = None;
    let mut seen = false;
    let mut recent = VecDeque::new();
    for call in session.agent_calls(agent) {
        let served = call.served_model();
        if served == target {
            // First visits have no earlier cache history. Match stays with stays
            // and returns with returns, and count an explicit zero as evidence.
            if seen
                && (previous == Some(target)) == stays
                && let Some(total) = call.prompt_tokens().filter(|total| *total > 0)
                && let Some(usage) = call.outcome.usage.as_ref()
                && let Some(read) = usage.cached_input_tokens()
            {
                if recent.len() == window.recent {
                    recent.pop_front();
                }
                recent.push_back((
                    total,
                    CacheTokens {
                        read,
                        write: usage.cache_creation_input_tokens().unwrap_or(0),
                        write_1h: usage
                            .cache
                            .as_ref()
                            .and_then(|cache| cache.cache_creation_1h_input_tokens)
                            .unwrap_or(0),
                    },
                ));
            }
            seen = true;
        }
        previous = Some(served);
    }
    if recent.is_empty() || recent.len() < window.minimum {
        return None;
    }
    let total = recent.iter().map(|(tokens, _)| *tokens as f64).sum::<f64>();
    let project = |count: fn(&CacheTokens) -> u64| {
        let observed = recent
            .iter()
            .map(|(_, cache)| count(cache) as f64)
            .sum::<f64>();
        (input as f64 * observed / total).round() as u64
    };
    // Keep the rounded buckets disjoint and bound the one-hour subset.
    let read = project(|cache| cache.read).min(input);
    let write = project(|cache| cache.write).min(input - read);
    let write_1h = project(|cache| cache.write_1h).min(write);
    Some((
        CacheTokens {
            read,
            write,
            write_1h,
        },
        recent.len(),
    ))
}

/// Returns a median only when the sample set supports an estimate.
fn median(values: &mut [f64], minimum: usize) -> Option<f64> {
    if values.is_empty() || values.len() < minimum {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    Some((values[middle] + values[(values.len() - 1) / 2]) / 2.0)
}

#[cfg(test)]
mod tests;
