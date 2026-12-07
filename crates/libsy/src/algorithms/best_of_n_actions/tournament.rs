// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Picks one candidate from pairwise comparisons.
//!
//! Candidates are numbered by position. The caller supplies the comparison, so this
//! module makes no model calls and needs no candidate text.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::future::Future;

use futures::future::join_all;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};

use super::judgment::Preference;

/// Candidates kept for the second stage of a ring and pivot tournament.
const PIVOTS: usize = 4;

/// Which comparisons a tournament runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Schedule {
    /// Every pair once. Used for small candidate sets.
    RoundRobin,
    /// Neighbors in a shuffled ring, then every candidate against the ring's leaders.
    /// Needs fewer comparisons than a round robin for larger sets.
    RingPivot,
}

impl Schedule {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::RoundRobin => "round_robin",
            Self::RingPivot => "ring_pivot",
        }
    }
}

/// Two candidate positions. `a` is shown to the verifier as candidate A.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Pair {
    pub(super) a: usize,
    pub(super) b: usize,
}

impl Pair {
    fn unordered(self) -> (usize, usize) {
        (self.a.min(self.b), self.a.max(self.b))
    }
}

/// One comparison and its result. `preference` is `None` when the verifier call failed
/// or its reply was invalid.
pub(super) struct Comparison {
    pub(super) stage: &'static str,
    pub(super) pair: Pair,
    pub(super) preference: Option<Preference>,
}

pub(super) struct Tournament {
    /// Position of the selected candidate. Position 0 when the tournament fell back.
    pub(super) winner: usize,
    /// Set when the comparisons could not rank every candidate.
    pub(super) fallback_reason: Option<&'static str>,
    pub(super) comparisons: Vec<Comparison>,
    /// Weighted win rate per candidate, or `None` without a valid comparison.
    pub(super) scores: Vec<Option<f64>>,
}

/// Weighted wins and total weight per candidate.
struct Standings {
    wins: Vec<f64>,
    weight: Vec<f64>,
}

impl Standings {
    fn new(candidates: usize) -> Self {
        Self {
            wins: vec![0.0; candidates],
            weight: vec![0.0; candidates],
        }
    }

    fn record(&mut self, comparisons: &[Comparison]) {
        for comparison in comparisons {
            let Some(preference) = comparison.preference else {
                continue;
            };
            let Pair { a, b } = comparison.pair;
            self.wins[a] += preference.weight * preference.p_a;
            self.wins[b] += preference.weight * (1.0 - preference.p_a);
            self.weight[a] += preference.weight;
            self.weight[b] += preference.weight;
        }
    }

    fn score(&self, candidate: usize) -> Option<f64> {
        (self.weight[candidate] > 0.0).then(|| self.wins[candidate] / self.weight[candidate])
    }

    fn scores(&self) -> Vec<Option<f64>> {
        (0..self.wins.len())
            .map(|candidate| self.score(candidate))
            .collect()
    }
}

/// Stable 64-bit FNV-1a hash, so a seed gives the same schedule on every platform.
fn seed_from(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn maybe_swapped(pair: Pair, rng: &mut StdRng) -> Pair {
    if rng.random::<f64>() < 0.5 {
        Pair {
            a: pair.b,
            b: pair.a,
        }
    } else {
        pair
    }
}

fn round_robin_pairs(candidates: usize, rng: &mut StdRng) -> Vec<Pair> {
    let mut pairs = Vec::new();
    for a in 0..candidates {
        for b in a + 1..candidates {
            pairs.push(maybe_swapped(Pair { a, b }, rng));
        }
    }
    pairs
}

/// Each candidate is shown once as A and once as B. Two candidates are compared in
/// both orders.
fn ring_pairs(candidates: usize, rng: &mut StdRng) -> Vec<Pair> {
    let mut order = (0..candidates).collect::<Vec<_>>();
    order.shuffle(rng);
    (0..candidates)
        .map(|position| Pair {
            a: order[position],
            b: order[(position + 1) % candidates],
        })
        .collect()
}

/// Every other candidate against each pivot, then the pivots against each other.
/// Pairs the ring already compared are skipped.
fn pivot_pairs(candidates: usize, pivots: &[usize], ring: &[Pair], rng: &mut StdRng) -> Vec<Pair> {
    let compared = ring
        .iter()
        .map(|pair| pair.unordered())
        .collect::<HashSet<_>>();
    let others = (0..candidates).filter(|candidate| !pivots.contains(candidate));
    let against_pivots = others.flat_map(|a| pivots.iter().map(move |&b| Pair { a, b }));
    let between_pivots = pivots
        .iter()
        .enumerate()
        .flat_map(|(position, &a)| pivots[position + 1..].iter().map(move |&b| Pair { a, b }));
    against_pivots
        .chain(between_pivots)
        .filter(|pair| !compared.contains(&pair.unordered()))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|pair| maybe_swapped(pair, rng))
        .collect()
}

fn by_keys<const N: usize>(left: &[f64; N], right: &[f64; N]) -> Ordering {
    left.iter()
        .zip(right)
        .map(|(left, right)| left.total_cmp(right))
        .find(|ordering| ordering.is_ne())
        .unwrap_or(Ordering::Equal)
}

/// Runs the comparisons for `candidates` positions and picks the highest weighted win
/// rate. `seed` fixes the pair order, the A and B sides, and the tie-break order.
///
/// Failed comparisons are skipped. When a candidate has no valid comparison in the
/// first stage, the result falls back to position 0.
pub(super) async fn run<F, Fut>(
    candidates: usize,
    schedule: Schedule,
    seed: &str,
    compare: F,
) -> Tournament
where
    F: Fn(Pair) -> Fut,
    Fut: Future<Output = Option<Preference>>,
{
    let mut rng = StdRng::seed_from_u64(seed_from(&format!("{seed}:pairs")));
    let mut tie_rng = StdRng::seed_from_u64(seed_from(&format!("{seed}:ties")));
    let priority = (0..candidates)
        .map(|_| tie_rng.random::<f64>())
        .collect::<Vec<_>>();
    let stage = |name: &'static str, pairs: Vec<Pair>| {
        let compare = &compare;
        async move {
            let preferences = join_all(pairs.iter().map(|pair| compare(*pair))).await;
            pairs
                .into_iter()
                .zip(preferences)
                .map(|(pair, preference)| Comparison {
                    stage: name,
                    pair,
                    preference,
                })
                .collect::<Vec<_>>()
        }
    };

    let mut standings = Standings::new(candidates);
    let (first_stage, fallback_reason) = match schedule {
        Schedule::RoundRobin => ("round_robin", "incomplete_round_robin"),
        Schedule::RingPivot => ("ring", "incomplete_ring"),
    };
    let first_pairs = match schedule {
        Schedule::RoundRobin => round_robin_pairs(candidates, &mut rng),
        Schedule::RingPivot => ring_pairs(candidates, &mut rng),
    };
    let mut comparisons = stage(first_stage, first_pairs.clone()).await;
    standings.record(&comparisons);
    let Some(first_scores) = standings.scores().into_iter().collect::<Option<Vec<_>>>() else {
        return Tournament {
            winner: 0,
            fallback_reason: Some(fallback_reason),
            comparisons,
            scores: standings.scores(),
        };
    };

    let mut ranked = (0..candidates).collect::<Vec<_>>();
    if schedule == Schedule::RingPivot {
        ranked.sort_by(|&left, &right| {
            by_keys(
                &[first_scores[right], priority[right]],
                &[first_scores[left], priority[left]],
            )
        });
        let pivots = &ranked[..PIVOTS.min(candidates)];
        let pairs = pivot_pairs(candidates, pivots, &first_pairs, &mut rng);
        let pivot_stage = stage("pivot", pairs).await;
        standings.record(&pivot_stage);
        comparisons.extend(pivot_stage);
    }
    // Every candidate has a first-stage comparison, so every final score exists.
    let key = |candidate: usize| {
        [
            standings.score(candidate).unwrap_or(0.0),
            first_scores[candidate],
            priority[candidate],
        ]
    };
    let winner = (0..candidates)
        .max_by(|&left, &right| by_keys(&key(left), &key(right)))
        .unwrap_or(0);
    Tournament {
        winner,
        fallback_reason: None,
        comparisons,
        scores: standings.scores(),
    }
}

#[cfg(test)]
mod tests {
    use parking_lot::Mutex;

    use super::*;

    fn prefers_lower(pair: Pair) -> Option<Preference> {
        Some(Preference {
            p_a: if pair.a < pair.b { 1.0 } else { 0.0 },
            weight: 1.0,
            scores: None,
        })
    }

    #[tokio::test]
    async fn round_robin_compares_every_pair_once_and_picks_the_most_preferred() {
        // Candidate 2 beats everyone; the others prefer the lower position.
        let tournament = run(4, Schedule::RoundRobin, "seed", |pair| async move {
            Some(Preference {
                p_a: match (pair.a, pair.b) {
                    (2, _) => 1.0,
                    (_, 2) => 0.0,
                    (a, b) if a < b => 1.0,
                    _ => 0.0,
                },
                weight: 1.0,
                scores: None,
            })
        })
        .await;
        assert_eq!(tournament.winner, 2);
        assert_eq!(tournament.fallback_reason, None);
        assert_eq!(tournament.scores[2], Some(1.0));
        let pairs = tournament
            .comparisons
            .iter()
            .map(|comparison| comparison.pair.unordered())
            .collect::<HashSet<_>>();
        assert_eq!((tournament.comparisons.len(), pairs.len()), (6, 6));
    }

    #[tokio::test]
    async fn larger_margins_count_more_than_narrow_wins() {
        // Candidate 1 loses narrowly to candidate 0 and beats candidate 2 clearly. The
        // narrow loss counts little, so its win rate is 1.0 / 1.1 and not 0.5.
        let tournament = run(3, Schedule::RoundRobin, "seed", |pair| async move {
            let (winner, weight) = match pair.unordered() {
                (0, 1) => (0, 0.1),
                (0, 2) => (0, 0.1),
                _ => (1, 1.0),
            };
            Some(Preference {
                p_a: if pair.a == winner { 1.0 } else { 0.0 },
                weight,
                scores: None,
            })
        })
        .await;
        assert_eq!(tournament.scores[0], Some(1.0));
        assert_eq!(tournament.winner, 0);
        let narrow_loser = tournament.scores[1].unwrap();
        assert!((narrow_loser - 1.0 / 1.1).abs() < 1e-12);
    }

    #[tokio::test]
    async fn ring_and_pivot_stages_never_repeat_a_pair() {
        for seed in ["a", "b", "c", "d", "e", "f"] {
            let tournament = run(8, Schedule::RingPivot, seed, |pair| async move {
                prefers_lower(pair)
            })
            .await;
            assert_eq!(tournament.winner, 0, "seed {seed}");
            let ring = tournament
                .comparisons
                .iter()
                .filter(|comparison| comparison.stage == "ring")
                .count();
            let pairs = tournament
                .comparisons
                .iter()
                .map(|comparison| comparison.pair.unordered())
                .collect::<HashSet<_>>();
            assert_eq!(ring, 8);
            assert_eq!(pairs.len(), tournament.comparisons.len());
            assert!((22..=25).contains(&pairs.len()), "{} pairs", pairs.len());
        }
    }

    #[tokio::test]
    async fn two_candidates_in_a_ring_are_compared_in_both_orders() {
        let seen = Mutex::new(Vec::new());
        let tournament = run(2, Schedule::RingPivot, "seed", |pair| {
            seen.lock().push((pair.a, pair.b));
            async move { prefers_lower(pair) }
        })
        .await;
        let mut seen = seen.into_inner();
        seen.sort();
        assert_eq!(seen, [(0, 1), (1, 0)]);
        assert_eq!(tournament.winner, 0);
    }

    #[tokio::test]
    async fn a_candidate_without_a_valid_first_stage_comparison_falls_back() {
        for (schedule, reason) in [
            (Schedule::RoundRobin, "incomplete_round_robin"),
            (Schedule::RingPivot, "incomplete_ring"),
        ] {
            let tournament = run(5, schedule, "seed", |pair| async move {
                (pair.a != 3 && pair.b != 3)
                    .then(|| prefers_lower(pair))
                    .flatten()
            })
            .await;
            assert_eq!(tournament.winner, 0);
            assert_eq!(tournament.fallback_reason, Some(reason));
            assert_eq!(tournament.scores[3], None);
        }
    }

    #[tokio::test]
    async fn some_failed_comparisons_still_produce_a_winner_and_the_seed_fixes_the_schedule() {
        let run_once = || {
            run(8, Schedule::RingPivot, "session:12", |pair| async move {
                // Each candidate has two ring comparisons, so one failed pair still
                // leaves every candidate ranked.
                (pair.unordered() != (1, 6))
                    .then(|| prefers_lower(pair))
                    .flatten()
            })
        };
        let (first, second) = (run_once().await, run_once().await);
        assert_eq!(first.winner, 0);
        assert_eq!(first.fallback_reason, None);
        let order = |tournament: &Tournament| {
            tournament
                .comparisons
                .iter()
                .map(|comparison| (comparison.pair.a, comparison.pair.b))
                .collect::<Vec<_>>()
        };
        assert_eq!(order(&first), order(&second));
    }
}
