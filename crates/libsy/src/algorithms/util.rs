// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub mod affinity;
pub(crate) mod buffered_response;
pub(crate) mod cache_aware;
pub(crate) mod classifier_contract;
pub mod escalation;
pub(crate) mod llm_judge;
pub(crate) mod prompts;
pub(crate) mod robustness;
pub(crate) mod stage;
pub mod subagent;
pub(crate) mod target_pool;
pub(crate) mod target_selector;
#[cfg(test)]
pub(crate) mod tier_fixtures;
pub(crate) mod tool_signals;
pub(crate) mod transcript;

use switchyard_protocol::ModelId;

use crate::core::classifier::{Classification, Score};

/// A single full-confidence recommendation.
pub(crate) fn decisive(target: &ModelId) -> Classification {
    Classification::Scores(vec![Score {
        target: target.clone(),
        confidence: 1.0,
        category: None,
        target_locked: false,
    }])
}

/// Default completion budget for internal classifier and escalation judge calls.
pub(crate) const DEFAULT_JUDGE_MAX_OUTPUT_TOKENS: u64 = 4_096;

/// Default character budget for messages sent to a classifier or escalation judge.
pub const DEFAULT_JUDGE_CHAR_BUDGET: usize = 18_000;

/// Smallest accepted `judge_char_budget`, leaving room for framing such as the
/// trailing routing instruction or escalation coverage header.
pub(crate) const MIN_JUDGE_CHAR_BUDGET: usize = 256;

/// Separator marking where [`truncate_middle`] dropped a message's interior.
pub(crate) const TRIM_MARKER: &str = " ...[trimmed] ";

/// Rejects judge character budgets too small to hold required judge framing.
pub(crate) fn validate_judge_char_budget(budget: usize) -> crate::Result<()> {
    if budget < MIN_JUDGE_CHAR_BUDGET {
        return Err(crate::LibsyError::AlgorithmError {
            message: format!(
                "judge_char_budget must be at least {MIN_JUDGE_CHAR_BUDGET}, got {budget}"
            ),
        });
    }
    Ok(())
}

/// Keeps the head and tail of `text` within `limit` characters.
///
/// The head gets two thirds of the surviving budget: the opening command, task,
/// or error signature carries more signal than trailing output.
pub(crate) fn truncate_middle(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_string();
    }
    let total = text.chars().count();
    if total <= limit {
        return text.to_string();
    }
    let marker_len = TRIM_MARKER.chars().count();
    if limit <= marker_len {
        return text.chars().take(limit).collect();
    }
    let keep = limit - marker_len;
    let head = keep * 2 / 3;
    let tail = keep - head;
    let head_end = text
        .char_indices()
        .nth(head)
        .map_or(text.len(), |(idx, _)| idx);
    let tail_start = text
        .char_indices()
        .nth(total - tail)
        .map_or(text.len(), |(idx, _)| idx);
    let mut out = String::with_capacity(head_end + TRIM_MARKER.len() + (text.len() - tail_start));
    out.push_str(&text[..head_end]);
    out.push_str(TRIM_MARKER);
    out.push_str(&text[tail_start..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_middle_never_exceeds_limit() {
        let text = "a".repeat(40) + &"z".repeat(40);
        let trimmed = truncate_middle(&text, 50);
        assert_eq!(trimmed.chars().count(), 50);
        assert!(trimmed.starts_with('a'));
        assert!(trimmed.ends_with('z'));
        assert!(trimmed.contains(TRIM_MARKER));

        assert_eq!(truncate_middle("short", 50), "short");
        for limit in [
            0,
            1,
            TRIM_MARKER.chars().count(),
            TRIM_MARKER.chars().count() + 1,
            20,
        ] {
            let clipped = truncate_middle(&text, limit);
            assert!(
                clipped.chars().count() <= limit,
                "limit {limit}: got {} chars ({clipped:?})",
                clipped.chars().count()
            );
        }

        let multibyte = "α".repeat(30) + &"ω".repeat(30);
        let clipped = truncate_middle(&multibyte, 25);
        assert_eq!(clipped.chars().count(), 25);
        assert!(clipped.starts_with('α'));
        assert!(clipped.ends_with('ω'));
    }

    #[test]
    fn validate_judge_char_budget_enforces_minimum() {
        assert!(validate_judge_char_budget(MIN_JUDGE_CHAR_BUDGET).is_ok());
        assert!(validate_judge_char_budget(DEFAULT_JUDGE_CHAR_BUDGET).is_ok());
        for bad in [0, 1, MIN_JUDGE_CHAR_BUDGET - 1] {
            let error = validate_judge_char_budget(bad).expect_err("small budget must fail");
            assert!(
                error
                    .to_string()
                    .contains("judge_char_budget must be at least 256"),
                "{error}"
            );
        }
    }
}
