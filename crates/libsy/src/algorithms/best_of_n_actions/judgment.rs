// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Turns one verifier reply into a preference between candidates A and B.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;
use switchyard_protocol::{DecisionResponse, DecisionValue};

/// Lowest weight of a scored comparison, used when both scores are equal.
const SCORE_WEIGHT_FLOOR: f64 = 0.1;
const REASONING_MAX_WORDS: usize = 2048;

/// Question ID used in decision requests.
pub(super) const DECISION_QUESTION: &str = "decision";

static WORD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\w+(?:[-./]\w+)*").expect("word pattern compiles"));

/// How strongly one comparison favors candidate A.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Preference {
    /// 1 when A wins, 0 when B wins, values between for a tie or a probability.
    pub(super) p_a: f64,
    /// How much this comparison counts in a candidate's win rate.
    pub(super) weight: f64,
    /// Scores for A and B when the verifier gave them.
    pub(super) scores: Option<(i64, i64)>,
}

/// Reads a scored comparison: reasoning, a 1 to 10 score for each candidate, and a winner.
///
/// Returns `None` when the reply breaks the contract. A winner that reverses unequal
/// scores is rejected. With equal scores, an A or B winner is kept at the lowest weight.
pub(super) fn score_preference(reply: &str) -> Option<Preference> {
    // The verifier may wrap the object in other text.
    let json = reply.get(reply.find('{')?..=reply.rfind('}')?)?;
    let parsed: Value = serde_json::from_str(json).ok()?;
    let words = WORD.find_iter(parsed.get("reasoning")?.as_str()?).count();
    if !(1..=REASONING_MAX_WORDS).contains(&words) {
        return None;
    }
    let score = |label| {
        parsed
            .get("scores")?
            .get(label)?
            .as_i64()
            .filter(|score| (1..=10).contains(score))
    };
    let (score_a, score_b) = (score("A")?, score("B")?);
    let winner = parsed.get("winner")?.as_str()?.trim().to_uppercase();
    let p_a = match winner.as_str() {
        "A" if score_a >= score_b => 1.0,
        "B" if score_b >= score_a => 0.0,
        "TIE" if score_a == score_b => 0.5,
        _ => return None,
    };
    Some(Preference {
        p_a,
        weight: ((score_a - score_b).abs() as f64 / 9.0).max(SCORE_WEIGHT_FLOOR),
        scores: Some((score_a, score_b)),
    })
}

/// Reads an A or B choice from a decision model. Uses the option probabilities when the
/// provider sends them, and the selected option otherwise.
pub(super) fn decision_preference(response: &DecisionResponse) -> Option<Preference> {
    let DecisionValue::Choice {
        selected,
        probabilities,
    } = &response.answers.get(DECISION_QUESTION)?.value
    else {
        return None;
    };
    let probability = |label| {
        probabilities
            .as_ref()?
            .get(label)
            .map(|probability| probability.0)
            .filter(|probability| (0.0..=1.0).contains(probability))
    };
    let p_a = match (probability("A"), probability("B")) {
        (Some(a), Some(b)) if a + b > 0.0 => a / (a + b),
        _ => match selected.as_str() {
            "A" => 1.0,
            "B" => 0.0,
            _ => return None,
        },
    };
    Some(Preference {
        p_a,
        weight: 1.0,
        scores: None,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use switchyard_protocol::{DecisionAnswer, Probability};

    use super::*;

    fn reply(score_a: i64, score_b: i64, winner: &str) -> String {
        format!(
            r#"Here it is: {{"reasoning":"A fixes the import. B repeats a failed test run.","scores":{{"A":{score_a},"B":{score_b}}},"winner":"{winner}"}}"#
        )
    }

    #[test]
    fn scored_replies_give_a_winner_and_a_margin_weight() {
        let preference = score_preference(&reply(10, 1, "A")).unwrap();
        assert_eq!((preference.p_a, preference.weight), (1.0, 1.0));
        assert_eq!(preference.scores, Some((10, 1)));
        let preference = score_preference(&reply(4, 7, " b ")).unwrap();
        assert_eq!(preference.p_a, 0.0);
        assert!((preference.weight - 3.0 / 9.0).abs() < 1e-12);
        // Equal scores keep a stated preference at the lowest weight.
        assert_eq!(score_preference(&reply(5, 5, "TIE")).unwrap().p_a, 0.5);
        let slight = score_preference(&reply(5, 5, "B")).unwrap();
        assert_eq!((slight.p_a, slight.weight), (0.0, 0.1));
    }

    #[test]
    fn scored_replies_that_break_the_contract_are_rejected() {
        for invalid in [
            reply(7, 4, "B"),
            reply(4, 7, "A"),
            reply(7, 4, "TIE"),
            reply(0, 4, "B"),
            reply(11, 4, "A"),
            reply(7, 4, "C"),
            r#"{"reasoning":"","scores":{"A":7,"B":4},"winner":"A"}"#.to_string(),
            r#"{"reasoning":"ok","scores":{"A":7.5,"B":4},"winner":"A"}"#.to_string(),
            r#"{"reasoning":"ok","scores":{"A":true,"B":4},"winner":"A"}"#.to_string(),
            r#"{"reasoning":"ok","scores":{"A":7},"winner":"A"}"#.to_string(),
            r#"{"scores":{"A":7,"B":4},"winner":"A"}"#.to_string(),
            "A is better".to_string(),
            "} {".to_string(),
            String::new(),
        ] {
            assert_eq!(score_preference(&invalid), None, "{invalid}");
        }
        let long = format!(
            r#"{{"reasoning":"{}","scores":{{"A":7,"B":4}},"winner":"A"}}"#,
            "word ".repeat(2049)
        );
        assert_eq!(score_preference(&long), None);
    }

    fn decision(selected: &str, probabilities: Option<&[(&str, f64)]>) -> DecisionResponse {
        DecisionResponse {
            id: None,
            model: None,
            answers: BTreeMap::from([(
                DECISION_QUESTION.to_string(),
                DecisionAnswer {
                    value: DecisionValue::Choice {
                        selected: selected.into(),
                        probabilities: probabilities.map(|probabilities| {
                            probabilities
                                .iter()
                                .map(|(label, value)| (label.to_string(), Probability(*value)))
                                .collect()
                        }),
                    },
                    provider_confidence: None,
                },
            )]),
            usage: Default::default(),
        }
    }

    #[test]
    fn decisions_use_probabilities_and_fall_back_to_the_selected_option() {
        let with_probabilities = decision("A", Some(&[("A", 0.6), ("B", 0.2)]));
        let preference = decision_preference(&with_probabilities).unwrap();
        assert!((preference.p_a - 0.75).abs() < 1e-12);
        assert_eq!(preference.weight, 1.0);
        assert_eq!(decision_preference(&decision("B", None)).unwrap().p_a, 0.0);
        assert_eq!(
            decision_preference(&decision("A", Some(&[("A", 0.6)])))
                .unwrap()
                .p_a,
            1.0
        );
        assert_eq!(decision_preference(&decision("C", None)), None);
        let mut missing = decision("A", None);
        missing.answers.clear();
        assert_eq!(decision_preference(&missing), None);
    }
}
