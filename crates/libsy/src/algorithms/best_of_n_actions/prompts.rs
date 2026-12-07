// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Verifier prompt text for comparing two candidate actions.
//!
//! The text is copied from the Mid-Harness reference prompts. Verifiers trained on
//! those prompts expect the same bytes, so edit the files only to follow the reference.

use serde_json::Value;

/// Scored comparison for up to four candidates. Asks for 45 to 160 words of reasoning.
pub(super) const SCORE_SYSTEM: &str =
    include_str!("../../prompts/best-of-n-actions/pairwise-score-system.md");
/// Scored comparison used with ring and pivot stages. Allows up to 2048 words of reasoning.
pub(super) const SCORE_SYSTEM_2048: &str =
    include_str!("../../prompts/best-of-n-actions/pairwise-score-system-2048.md");
const SCORE_USER: &str = include_str!("../../prompts/best-of-n-actions/pairwise-score-user.md");
const SCORE_SCHEMA: &str =
    include_str!("../../prompts/best-of-n-actions/pairwise-score-schema.json");
const DECISION_SYSTEM: &str =
    include_str!("../../prompts/best-of-n-actions/pairwise-decision-system.md");
const DECISION_USER: &str =
    include_str!("../../prompts/best-of-n-actions/pairwise-decision-user.md");

/// The files end with a newline that is not part of the reference text.
fn without_final_newline(text: &'static str) -> &'static str {
    text.strip_suffix('\n').unwrap_or(text)
}

pub(super) fn score_user() -> &'static str {
    without_final_newline(SCORE_USER)
}

pub(super) fn decision_system() -> &'static str {
    without_final_newline(DECISION_SYSTEM)
}

pub(super) fn decision_user() -> &'static str {
    without_final_newline(DECISION_USER)
}

/// Structured-output request for a scored comparison.
pub(super) fn score_response_format() -> Value {
    serde_json::from_str(SCORE_SCHEMA).expect("packaged verifier schema is valid JSON")
}

/// Replaces each `{name}` placeholder once. Inserted text is not scanned again, so a
/// task or tool output that contains `{state}` stays as written.
pub(super) fn fill(template: &str, values: &[(&str, &str)]) -> String {
    let mut filled = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        filled.push_str(&rest[..start]);
        rest = &rest[start..];
        let replacement = rest.find('}').and_then(|end| {
            let name = &rest[1..end];
            values
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (end, *value))
        });
        match replacement {
            Some((end, value)) => {
                filled.push_str(value);
                rest = &rest[end + 1..];
            }
            None => {
                filled.push('{');
                rest = &rest[1..];
            }
        }
    }
    filled.push_str(rest);
    filled
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_text_matches_the_reference_lengths() {
        // Character counts of the reference strings. A changed count means the text drifted.
        assert_eq!(SCORE_SYSTEM.chars().count(), 3518);
        assert_eq!(SCORE_SYSTEM_2048.chars().count(), 3508);
        assert_eq!(score_user().chars().count(), 224);
        assert_eq!(decision_system().chars().count(), 617);
        assert_eq!(decision_user().chars().count(), 185);
        assert!(SCORE_SYSTEM.ends_with("they are the specific blocker.\n"));
        assert!(SCORE_SYSTEM.contains("45-160 lexical tokens"));
        assert!(SCORE_SYSTEM_2048.contains("45-2048 lexical tokens"));
        assert!(score_user().ends_with("the required JSON object."));
        assert_eq!(
            score_response_format()["json_schema"]["name"],
            "verifier_judgment"
        );
    }

    #[test]
    fn fill_replaces_known_placeholders_without_rescanning() {
        let filled = fill(
            "{goal}|{state}|{unknown}|{",
            &[("goal", "use {state}"), ("state", "ready")],
        );
        assert_eq!(filled, "use {state}|ready|{unknown}|{");
    }
}
