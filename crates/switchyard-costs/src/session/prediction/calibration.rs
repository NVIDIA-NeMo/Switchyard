// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Predicts next-call token usage from samples in the current session.

use std::collections::VecDeque;

use super::{ModelId, SessionState, UsagePrediction};

/// Evidence requirements for one part of the estimator.
struct SampleWindow {
    /// Minimum number of usable observations needed to make a prediction.
    minimum: usize,
    /// Maximum number of the most recent usable observations to consider.
    recent: usize,
}

const SIZE_WINDOW: SampleWindow = SampleWindow {
    minimum: 3,
    recent: 32,
};
const REUSE_WINDOW: SampleWindow = SampleWindow {
    minimum: 2,
    recent: 8,
};

impl SessionState {
    /// Estimates next-call token usage from this session's calibration samples.
    /// Prompt and reply sizes use this model's history across agents. Cache reuse
    /// uses this agent's previous stays on or returns to the target. `None` as
    /// the agent identifies the root agent.
    ///
    /// Returns `None` without enough prompt size or cache evidence. Missing reply
    /// sizes leave only the output estimate unknown.
    pub fn predict_usage(
        &self,
        agent: Option<&str>,
        target: &ModelId,
        prompt_bytes: u64,
    ) -> Option<UsagePrediction> {
        if prompt_bytes == 0 {
            return None;
        }

        let calls = self
            .calls()
            .iter()
            .rev()
            .filter(|call| call.served_model() == target);
        // Require a recorded prompt size. Some Responses continuations use provider-held
        // history and have no comparable byte count for the reported tokens.
        let mut ratios: Vec<_> = calls
            .clone()
            .filter_map(|call| {
                Some(call.prompt_tokens()? as f64 / call.sent_prompt_bytes()? as f64)
            })
            .take(SIZE_WINDOW.recent)
            .collect();
        let size_samples = ratios.len();
        let input =
            (prompt_bytes as f64 * median(&mut ratios, SIZE_WINDOW.minimum)?).round() as u64;
        let (cache, reuse_samples) = predict_cache(self, agent, target, input)?;
        let mut outputs: Vec<_> = calls
            .filter_map(|call| {
                let usage = call
                    .observed
                    .outcome
                    .usage
                    .as_ref()
                    .filter(|_| call.observed.outcome.is_success)?;
                Some(usage.output_tokens? as f64)
            })
            .take(SIZE_WINDOW.recent)
            .collect();
        let output = median(&mut outputs, SIZE_WINDOW.minimum).map(|value| value.round() as u64);
        Some(UsagePrediction {
            input,
            uncached: input - cache.read,
            output,
            cache_write: cache.write,
            cache_write_1h: cache.write_1h,
            size_samples: Some(size_samples),
            reuse_samples: Some(reuse_samples),
        })
    }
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
                && let Some(usage) = call.observed.outcome.usage.as_ref()
                && let Some(read) = usage.cached_input_tokens()
            {
                if recent.len() == REUSE_WINDOW.recent {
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
    if recent.len() < REUSE_WINDOW.minimum {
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
