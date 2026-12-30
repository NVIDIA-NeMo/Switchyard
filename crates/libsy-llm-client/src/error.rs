// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical client error re-export and shared context-window-overflow detection.
//!
//! The client owns overflow detection so callers receive one stable error
//! classification across providers.

use serde_json::Value;

pub use switchyard_protocol::LlmClientError;

/// Result alias for LLM client operations.
pub type Result<T> = std::result::Result<T, LlmClientError>;

/// Detects a context-overflow body using a provider-supplied structured check
/// and a substring phrase list.
///
/// Parses the body once, runs the structured check (e.g. against `error.code`),
/// then falls back to matching phrases against `error.message` (or `message`
/// for a top-level `object: "error"`) or, when the body is not JSON, the raw body.
/// Other JSON fields do not contribute to overflow detection.
pub(crate) fn is_overflow_body<F>(body: &str, structured_check: F, phrases: &[&str]) -> bool
where
    F: Fn(&Value) -> bool,
{
    if let Ok(value) = serde_json::from_str::<Value>(body) {
        let error = value.get("error").or_else(|| {
            (value.get("object").and_then(Value::as_str) == Some("error")).then_some(&value)
        });
        if value
            .get("error")
            .filter(|err| err.is_object())
            .unwrap_or(&value)
            .get("code")
            .and_then(Value::as_str)
            == Some("content_policy_violation")
        {
            return false;
        }
        if structured_check(&value) {
            return true;
        }
        return error
            .and_then(|err| err.get("message"))
            .and_then(Value::as_str)
            .is_some_and(|message| contains_any(message, phrases));
    }
    // Some upstream proxies return plain-text bodies; fall through to a string
    // match on the raw body.
    contains_any(body, phrases)
}

// Case-insensitive substring match of any phrase against the message.
pub(crate) fn contains_any(message: &str, phrases: &[&str]) -> bool {
    let lower = message.to_ascii_lowercase();
    phrases.iter().any(|phrase| lower.contains(phrase))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHRASES: &[&str] = &["context window", "too long"];

    fn never(_value: &Value) -> bool {
        false
    }

    #[test]
    fn structured_check_short_circuits() {
        let body = r#"{"error":{"code":"context_length_exceeded","message":"unrelated"}}"#;
        let matched = is_overflow_body(
            body,
            |value| {
                value
                    .get("error")
                    .and_then(|err| err.get("code"))
                    .and_then(Value::as_str)
                    == Some("context_length_exceeded")
            },
            &[],
        );
        assert!(matched);
    }

    #[test]
    fn falls_back_to_message_phrase_match() {
        let body = r#"{"error":{"message":"prompt too long"}}"#;
        assert!(is_overflow_body(body, never, PHRASES));
    }

    #[test]
    fn matches_plain_text_body() {
        assert!(is_overflow_body(
            "plain text mentioning context window",
            never,
            PHRASES
        ));
    }

    #[test]
    fn non_match_returns_false() {
        let body = r#"{"error":{"message":"rate limit exceeded"}}"#;
        assert!(!is_overflow_body(body, never, PHRASES));
    }

    #[test]
    fn flat_converse_policy_denial_is_not_context_overflow() {
        let body = r#"{"code":"content_policy_violation","message":"Input is too long for requested model."}"#;
        assert!(!is_overflow_body(body, |_| false, &["input is too long"]));
    }

    #[test]
    fn policy_denial_is_not_context_overflow() {
        let body = r#"{"error":{"code":"content_policy_violation","message":"blocked for context window"}}"#;
        assert!(!is_overflow_body(body, never, PHRASES));
    }
}
