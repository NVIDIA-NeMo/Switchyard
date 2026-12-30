// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The cheap readout: the probability a verifier put on "yes" at its first token,
//! or, for a verifier allowed to reason first, at the token of its visible answer.
//!
//! Normalized responses carry no logprobs, so this reads the preserved Chat
//! body. Anything that cannot be scored is `None`, which never commits.
//! The readout supports OpenAI Chat-compatible verifiers only.

use serde_json::{Value, json};
use switchyard_protocol::{
    AggLlmResponse, ContentBlock, FormatId, Request, StopReason, WireFormat,
};

pub(super) const MAX_OUTPUT_TOKENS: u64 = 4;

/// Minimum combined yes/no probability for the scored token to count as a verdict.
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

/// Scores the first token, or with `after_reasoning` the token of the visible answer.
///
/// A verifier that reasons first is scored only when its reply stopped by itself, its
/// visible text is a bare `yes` or `no`, and the last generated token that is not blank
/// or a control token is that same word. A verdict word inside the reasoning is never
/// scored.
pub(super) fn p_yes(response: &AggLlmResponse, after_reasoning: bool) -> Option<f64> {
    let raw = response
        .preservation
        .responses
        .get(&FormatId::from(WireFormat::OpenAiChat))?;
    let alternatives = if after_reasoning {
        if raw.pointer("/choices/0/finish_reason")?.as_str()? != "stop" {
            return None;
        }
        let tokens = raw.pointer("/choices/0/logprobs/content")?.as_array()?;
        let position = answer_position(response, tokens)?;
        tokens.get(position)?.get("top_logprobs")?
    } else {
        raw.pointer("/choices/0/logprobs/content/0/top_logprobs")?
    }
    .as_array()?;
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

/// Where the visible verdict was generated, if the reply is one.
fn answer_position(response: &AggLlmResponse, tokens: &[Value]) -> Option<usize> {
    let output = response.first_output()?;
    if !matches!(
        output.stop_reason,
        Some(StopReason::EndTurn | StopReason::StopSequence)
    ) {
        return None;
    }
    let mut answer = None;
    for block in &output.content {
        match block {
            ContentBlock::Reasoning { .. } => {}
            ContentBlock::Text { text } if text.trim().is_empty() => {}
            ContentBlock::Text { text } if answer.is_none() => answer = Some(bare_verdict(text)?),
            _ => return None,
        }
    }
    let answer = answer?;
    let position = tokens
        .iter()
        .rposition(|entry| sampled_token(entry).is_none_or(|token| !is_framing(token)))?;
    (bare_verdict(sampled_token(&tokens[position])?)? == answer).then_some(position)
}

fn sampled_token(entry: &Value) -> Option<&str> {
    entry.get("token")?.as_str()
}

/// Blank tokens and control tokens such as `<|end_message|>` carry no answer text.
fn is_framing(token: &str) -> bool {
    let token = token.trim();
    token.is_empty() || (token.len() > 2 && token.starts_with('<') && token.ends_with('>'))
}

fn bare_verdict(text: &str) -> Option<bool> {
    let word = text.trim();
    if word.eq_ignore_ascii_case("yes") {
        Some(true)
    } else if word.eq_ignore_ascii_case("no") {
        Some(false)
    } else {
        None
    }
}

fn verdict_word(token: &str) -> Option<bool> {
    let word = token.trim().trim_matches(['"', '\'', '.', ',']);
    let is = |s: &str| word.eq_ignore_ascii_case(s);
    if is("yes") || is("y") || is("true") {
        Some(true)
    } else if is("no") || is("n") || is("false") {
        Some(false)
    } else {
        None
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

    fn entry(token: &str, alternatives: Value) -> Value {
        json!({"token": token, "top_logprobs": alternatives})
    }

    fn plain(token: &str) -> Value {
        entry(token, json!([{"token": token, "logprob": 0.0}]))
    }

    fn verdict(token: &str, yes: f64) -> Value {
        entry(
            token,
            json!([
                {"token": "yes", "logprob": yes.ln()},
                {"token": "no", "logprob": (1.0 - yes).ln()}
            ]),
        )
    }

    /// A finished reply with reasoning, visible `text`, and the given generated tokens.
    fn reasoned(text: &str, tokens: Vec<Value>) -> AggLlmResponse {
        use switchyard_protocol::{ResponseOutput, Role};
        let mut response = AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content: vec![
                    ContentBlock::Reasoning {
                        text: "no doubt".into(),
                        signature: None,
                        details: Vec::new(),
                    },
                    ContentBlock::Text { text: text.into() },
                ],
                url_citations: Vec::new(),
                stop_reason: Some(StopReason::EndTurn),
            }],
            ..Default::default()
        };
        response.preservation.responses.insert(
            FormatId::from(WireFormat::OpenAiChat),
            json!({"choices": [{"finish_reason": "stop", "logprobs": {"content": tokens}}]}),
        );
        response
    }

    fn close(score: Option<f64>, expected: f64) -> bool {
        score.is_some_and(|score| (score - expected).abs() < 1e-9)
    }

    #[test]
    fn after_reasoning_scores_the_visible_answer() {
        // Reasoning that mentions "no", then the answer "yes" inside control tokens.
        let mut response = reasoned(
            "yes",
            vec![
                plain("<|message_model|>"),
                plain("<|content_thinking|>"),
                verdict("no", 0.1),
                plain(" doubt"),
                plain("<|end_message|>"),
                plain("<|content_text|>"),
                verdict("yes", 0.8),
                plain("<|end_message|>"),
                plain(""),
            ],
        );
        assert!(close(p_yes(&response, true), 0.8));
        assert_eq!(p_yes(&response, false), None);
        response.outputs[0].stop_reason = Some(StopReason::MaxTokens);
        assert_eq!(p_yes(&response, true), None);
        response.outputs[0].stop_reason = Some(StopReason::StopSequence);
        assert!(close(p_yes(&response, true), 0.8));
        response.outputs[0].stop_reason = Some(StopReason::EndTurn);
        assert!(close(p_yes(&response, true), 0.8));
        let format = FormatId::from(WireFormat::OpenAiChat);
        if let Some(body) = response.preservation.responses.get_mut(&format) {
            body["choices"][0]["finish_reason"] = json!("length");
        }
        assert_eq!(p_yes(&response, true), None);

        // A direct answer without reasoning scores the same either way.
        let direct = reasoned("No", vec![verdict("No", 0.3), plain("")]);
        assert!(close(p_yes(&direct, true), 0.3));
        assert!(close(p_yes(&direct, false), 0.3));
    }

    #[test]
    fn after_reasoning_never_scores_a_verdict_word_in_the_reasoning() {
        let thinking = || vec![plain("<think>"), verdict("yes", 0.9), plain(" maybe")];
        // No visible answer at all.
        let mut tokens = thinking();
        tokens.push(plain("</think>"));
        assert_eq!(p_yes(&reasoned("", tokens), true), None);
        // A visible answer that is not a bare verdict.
        let mut tokens = thinking();
        tokens.extend([plain("</think>"), plain("It"), plain(" depends")]);
        assert_eq!(p_yes(&reasoned("It depends", tokens), true), None);
        // The transcript continued instead of answered, with a verdict word in it.
        let tokens = vec![
            plain("["),
            plain("assistant"),
            plain("]"),
            verdict("no", 0.2),
        ];
        assert_eq!(p_yes(&reasoned("[assistant] no", tokens), true), None);
        // The visible answer and the last generated word disagree.
        let mut tokens = thinking();
        tokens.extend([plain("</think>"), verdict("yes", 0.9)]);
        assert_eq!(p_yes(&reasoned("no", tokens), true), None);
        // More text follows the verdict word.
        let mut tokens = thinking();
        tokens.extend([plain("</think>"), verdict("yes", 0.9), plain(" but")]);
        assert_eq!(p_yes(&reasoned("yes", tokens), true), None);
        // A token without its text ends the search.
        let mut tokens = thinking();
        tokens.extend([
            plain("</think>"),
            verdict("yes", 0.9),
            json!({"top_logprobs": []}),
        ]);
        assert_eq!(p_yes(&reasoned("yes", tokens), true), None);
        // The answer's token carries no usable pair.
        let mut tokens = thinking();
        tokens.extend([plain("</think>"), plain("yes")]);
        assert_eq!(p_yes(&reasoned("yes", tokens), true), None);
    }

    /// A control token as llama.cpp reports it: its alternatives carry no text.
    fn control(token: &str) -> Value {
        entry(token, json!([{"token": "", "logprob": 0.0}]))
    }

    /// A reply captured from a llama.cpp server for a model that reasons before every
    /// answer, decoded the way a live reply is. The reasoning is shortened; the
    /// control tokens and the answer keep their captured text and logprobs.
    fn captured_reasoned_reply() -> AggLlmResponse {
        let body = json!({
            "choices": [{
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "no",
                    "reasoning_content": "Reasonable first step. No escalation."
                },
                "logprobs": {"content": [
                    control("<|message_model|>"),
                    control("<|content_thinking|>"),
                    plain("Reasonable"),
                    plain(" first"),
                    plain(" step"),
                    plain("."),
                    plain(" No"),
                    plain(" escal"),
                    plain("ation"),
                    plain("."),
                    control("<|end_message|>"),
                    control("<|message_model|>"),
                    control("<|content_text|>"),
                    entry("no", json!([
                        {"token": "no", "logprob": 0.0},
                        {"token": " no", "logprob": -22.6718},
                        {"token": "yes", "logprob": -23.2522},
                        {"token": "No", "logprob": -23.8699},
                        {"token": "n", "logprob": -24.9157},
                        {"token": "non", "logprob": -25.4847},
                        {"token": "none", "logprob": -25.6962},
                        {"token": "", "logprob": -26.0449}
                    ])),
                    control("<|end_message|>"),
                    control("")
                ]}
            }]
        });
        switchyard_translation::decode_aggregated_response(&body, WireFormat::OpenAiChat)
            .expect("the reply decodes")
    }

    #[test]
    fn a_captured_reasoned_reply_is_scored_once_decoded() {
        let response = captured_reasoned_reply();
        // The answer is `no`, with "yes" far behind it.
        let score = p_yes(&response, true);
        assert!(score.is_some_and(|score| score < 1e-9));
        // The first token is a control token, so the default readout finds no verdict.
        assert_eq!(p_yes(&response, false), None);
    }
}
