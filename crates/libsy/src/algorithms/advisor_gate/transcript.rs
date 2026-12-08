// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::turn::visible_text;
use switchyard_protocol::{AggLlmResponse, Message};

pub(super) const NO_TEXT_PLACEHOLDER: &str = "(no text)";
pub(super) const TRUNCATION_MARKER: &str = "\n...<middle of the conversation truncated>...\n";
pub(super) const VERDICT_PATTERN: &str =
    r#"(?i)^[\s*_#>"'(\[`]*(?:(?:final\s+)?verdict\s*:\s*[\s*_#>"'(\[`]*)?(APPROVE|REDO)\b"#;

pub(super) enum Verdict {
    Approve,
    Redo { plan: String },
}

pub(super) fn middle_drop(mut text: String, cap: usize) -> String {
    if text.len() <= cap || text.chars().count() <= cap {
        return text;
    }
    if cap == 0 {
        text.insert_str(0, TRUNCATION_MARKER);
    } else {
        let left = cap / 4;
        let start = text.char_indices().nth(left).unwrap().0;
        let end = text.char_indices().rev().nth(cap - left - 1).unwrap().0;
        text.replace_range(start..end, TRUNCATION_MARKER);
    }
    text
}

pub(super) fn review_transcript(
    messages: &[Message],
    review_tail: Option<&str>,
    cap: usize,
) -> String {
    let history = middle_drop(serde_json::to_string(messages).unwrap_or_default(), cap);
    let turn = review_tail.unwrap_or(NO_TEXT_PLACEHOLDER);
    format!(
        "Conversation so far (JSON):\n\n{history}\n\nThe executor's latest turn (a plan, or its claim the task is done):\n{turn}"
    )
}

pub(super) fn parse_verdict(verdict_re: &regex::Regex, reply: &str) -> Option<Verdict> {
    let line = reply.trim();
    let word = verdict_re.captures(line)?.get(1)?;
    Some(if word.as_str().eq_ignore_ascii_case("approve") {
        Verdict::Approve
    } else {
        let remainder = line[word.end()..]
            .trim_start_matches(&[':', '-', '\n', ' ', '_', '*'][..])
            .trim();
        Verdict::Redo {
            plan: (if remainder.is_empty() {
                line
            } else {
                remainder
            })
            .into(),
        }
    })
}

pub(super) fn advisor_reply_text(agg: &AggLlmResponse) -> String {
    visible_text(agg).as_deref().unwrap_or("").trim().into()
}
