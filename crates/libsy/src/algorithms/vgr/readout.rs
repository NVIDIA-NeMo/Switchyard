// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The cheap readout: the probability a verifier put on "yes" at its first token.
//!
//! Normalized responses carry no logprobs, so this reads the preserved Chat
//! body. Anything that cannot be scored is `None`, which never commits.
//! The readout supports OpenAI Chat-compatible verifiers only.

use serde_json::{Value, json};
use switchyard_protocol::{AggLlmResponse, FormatId, Request, StopReason, WireFormat};

pub(super) const MAX_OUTPUT_TOKENS: u64 = 4;

/// Minimum combined yes/no probability for the first token to count as a verdict.
const MIN_VERDICT_MASS: f64 = 0.5;

/// Disables reasoning for one verifier call, including llama.cpp thinking templates.
pub(super) fn disable_thinking(request: &mut Request) {
    request.llm_request.reasoning.effort = Some("none".to_string());
    request.llm_request.extensions.fields.insert(
        "chat_template_kwargs".to_string(),
        json!({"enable_thinking": false}),
    );
}

/// Asks for a direct verdict with its alternatives; reasoning stays request-local.
pub(super) fn request_logprobs(request: &mut Request) {
    disable_thinking(request);
    let extensions = &mut request.llm_request.extensions.fields;
    extensions.insert("logprobs".to_string(), json!(true));
    extensions.insert("top_logprobs".to_string(), json!(8));
}

/// Scores the first token, or with `after_reasoning` the last verdict token of a
/// finished reply. Servers list reasoning tokens first, so the last one is the answer.
pub(super) fn p_yes(response: &AggLlmResponse, after_reasoning: bool) -> Option<f64> {
    let tokens = response
        .preservation
        .responses
        .get(&FormatId::from(WireFormat::OpenAiChat))?
        .pointer("/choices/0/logprobs/content")?
        .as_array()?;
    let position = if after_reasoning {
        let finished = response
            .first_output()?
            .stop_reason
            .is_none_or(|reason| reason == StopReason::EndTurn);
        if !finished {
            return None;
        }
        tokens.iter().rposition(|entry| {
            entry
                .get("token")
                .and_then(Value::as_str)
                .is_some_and(|token| verdict_word(token).is_some())
        })?
    } else {
        0
    };
    let alternatives = tokens.get(position)?.get("top_logprobs")?.as_array()?;
    let (mut yes, mut no) = (None, None);
    for entry in alternatives {
        let Some(probability) = entry.get("logprob").and_then(Value::as_f64) else {
            continue;
        };
        let token = entry.get("token")?.as_str()?;
        let slot = match verdict_word(token) {
            Some(true) => &mut yes,
            Some(false) => &mut no,
            None => continue,
        };
        *slot.get_or_insert(0.0) += probability.exp();
    }
    match (yes, no) {
        (Some(yes), Some(no)) if yes + no >= MIN_VERDICT_MASS => Some(yes / (yes + no)),
        _ => None,
    }
}

fn verdict_word(token: &str) -> Option<bool> {
    match token
        .trim()
        .trim_matches(['"', '\'', '.', ','])
        .to_lowercase()
        .as_str()
    {
        "yes" | "y" | "true" => Some(true),
        "no" | "n" | "false" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scored(alternatives: Value) -> Option<f64> {
        let mut response = AggLlmResponse::default();
        response.preservation.responses.insert(
            FormatId::from(WireFormat::OpenAiChat),
            json!({"choices": [{"logprobs": {"content": [{"top_logprobs": alternatives}]}}]}),
        );
        p_yes(&response, false)
    }

    #[test]
    fn verdict_mass_is_scored_against_the_pair() {
        let half = 0.5_f64.ln();
        let score = scored(json!([
            {"token": " Yes", "logprob": half},
            {"token": "no", "logprob": half},
            {"token": ".", "logprob": -9.0}
        ]));
        assert!(score.is_some_and(|score| (score - 0.5).abs() < 1e-9));
        assert_eq!(scored(json!([{"token": "yes", "logprob": -3.0}])), None);
        assert_eq!(scored(json!([{"token": "no", "logprob": -3.0}])), None);
        assert_eq!(scored(json!([{"token": "maybe", "logprob": 0.0}])), None);
        assert_eq!(p_yes(&AggLlmResponse::default(), false), None);
    }

    #[test]
    fn a_first_token_spent_elsewhere_is_no_verdict() {
        let stray = scored(json!([
            {"token": "Okay", "logprob": -0.05},
            {"token": "yes", "logprob": 0.05_f64.ln()},
            {"token": "no", "logprob": 0.001_f64.ln()}
        ]));
        assert_eq!(stray, None);
    }

    #[test]
    fn unavailable_chat_logprobs_produce_no_score() {
        let mut response = AggLlmResponse::default();
        for format in [WireFormat::OpenAiResponses, WireFormat::AnthropicMessages] {
            response.preservation.responses.insert(
                FormatId::from(format),
                json!({"choices": [{"logprobs": {"content": [{"top_logprobs": [
                    {"token": "yes", "logprob": 0.0}
                ]}]}}]}),
            );
            assert_eq!(p_yes(&response, false), None);
        }
        for body in [
            json!({"choices": []}),
            json!({"choices": [{"logprobs": null}]}),
            json!({"choices": [{"logprobs": {"content": []}}]}),
        ] {
            response
                .preservation
                .responses
                .insert(FormatId::from(WireFormat::OpenAiChat), body);
            assert_eq!(p_yes(&response, false), None);
        }
    }

    #[test]
    fn after_reasoning_scores_the_answer_of_a_finished_reply() {
        use switchyard_protocol::{ResponseOutput, Role};
        let entry = |token: &str, alternatives: Value| json!({"token": token, "top_logprobs": alternatives});
        let mut response = AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content: Vec::new(),
                url_citations: Vec::new(),
                stop_reason: Some(StopReason::EndTurn),
            }],
            ..Default::default()
        };
        // Reasoning that mentions "no", then the answer "yes".
        response.preservation.responses.insert(
            FormatId::from(WireFormat::OpenAiChat),
            json!({"choices": [{"logprobs": {"content": [
                entry("<|message_model|>", json!([{"token": "", "logprob": 0.0}])),
                entry("no", json!([{"token": "no", "logprob": 0.0}])),
                entry(" doubt", json!([{"token": " doubt", "logprob": 0.0}])),
                entry("yes", json!([
                    {"token": "yes", "logprob": 0.8_f64.ln()},
                    {"token": "no", "logprob": 0.2_f64.ln()}
                ])),
                entry("", json!([{"token": "", "logprob": 0.0}]))
            ]}}]}),
        );
        let score = p_yes(&response, true);
        assert!(score.is_some_and(|score| (score - 0.8).abs() < 1e-9));
        assert_eq!(p_yes(&response, false), None);
        response.outputs[0].stop_reason = Some(StopReason::MaxTokens);
        assert_eq!(p_yes(&response, true), None);
    }
}
