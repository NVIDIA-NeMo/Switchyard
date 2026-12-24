// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ordered score pool mapping `[0.0, 1.0]` signals onto `N >= 2` targets.

use std::collections::HashSet;

use switchyard_protocol::{Category, ModelId};

use crate::{LibsyError, Result};

/// Ordered completion targets partitioning `[0.0, 1.0]`, from efficient (`0.0`)
/// to capable (`1.0`).
#[derive(Clone, Debug, PartialEq)]
pub struct TargetPool {
    targets: Vec<ModelId>,
    anchors: Vec<f64>,
    boundaries: Vec<f64>,
}

impl TargetPool {
    /// Creates a target pool ordered from efficient (`0.0`) to capable (`1.0`).
    ///
    /// Each target must appear once. Pass an empty `positions` vector to split
    /// `[0.0, 1.0]` into equal `1 / N` bands so every target has the same clear
    /// width at any threshold.
    pub fn new(targets: Vec<ModelId>, positions: Vec<f64>) -> Result<Self> {
        if targets.is_empty() {
            return Err(LibsyError::NoTargets);
        }
        if targets.len() < 2 {
            return Err(LibsyError::AlgorithmError {
                message: "pool needs at least two targets".to_string(),
            });
        }
        let mut seen = HashSet::with_capacity(targets.len());
        if let Some(duplicate) = targets.iter().find(|target| !seen.insert(*target)) {
            return Err(LibsyError::AlgorithmError {
                message: format!("duplicate pool target: {duplicate}"),
            });
        }
        let (anchors, boundaries) = if positions.is_empty() {
            let count = targets.len();
            let count_f = count as f64;
            let boundaries = (0..=count)
                .map(|i| if i == count { 1.0 } else { i as f64 / count_f })
                .collect();
            let anchors = (0..count)
                .map(|i| {
                    if i == 0 {
                        0.0
                    } else if i == count - 1 {
                        1.0
                    } else {
                        (i as f64 + 0.5) / count_f
                    }
                })
                .collect();
            (anchors, boundaries)
        } else {
            validate_positions(&positions, targets.len())?;
            let mut boundaries = Vec::with_capacity(positions.len() + 1);
            boundaries.push(0.0);
            for pair in positions.windows(2) {
                boundaries.push((pair[0] + pair[1]) / 2.0);
            }
            boundaries.push(1.0);
            (positions, boundaries)
        };
        Ok(Self {
            targets,
            anchors,
            boundaries,
        })
    }

    /// Returns the number of targets in the pool.
    pub fn target_count(&self) -> usize {
        self.targets.len()
    }

    /// Returns the ordered pool targets, from efficient to capable.
    pub fn targets(&self) -> &[ModelId] {
        &self.targets
    }

    /// Returns how far `value` sits from its nearest cell boundary toward its
    /// target anchor, normalized to `[0.0, 1.0]`.
    pub fn confidence(&self, value: f64) -> Result<f64> {
        validate_unit_value("score", value)?;
        let index = self.cell_index(value);
        let anchor = self.anchors[index];
        if value == anchor {
            return Ok(1.0);
        }
        let score = if value < anchor {
            let lo = self.boundaries[index];
            (value - lo) / (anchor - lo)
        } else {
            let hi = self.boundaries[index + 1];
            (hi - value) / (hi - anchor)
        };
        Ok(score.clamp(0.0, 1.0))
    }

    /// Returns `true` when `value` falls outside every boundary's ambiguity band
    /// for `threshold`.
    pub fn is_clear(&self, value: f64, threshold: f64) -> Result<bool> {
        validate_unit_value("score", value)?;
        validate_unit_value("threshold", threshold)?;
        if threshold == 1.0 {
            return Ok(false);
        }
        if self.anchors.contains(&value) {
            return Ok(true);
        }
        let ambiguous = (0..self.targets.len() - 1).any(|index| {
            let boundary = self.boundaries[index + 1];
            let left_half = threshold * (boundary - self.anchors[index]);
            let right_half = threshold * (self.anchors[index + 1] - boundary);
            value >= boundary - left_half && value <= boundary + right_half
        });
        Ok(!ambiguous)
    }

    /// Resolves `value` to the target whose cell contains it. Boundary ties go
    /// to the lower target.
    pub fn resolve(&self, value: f64) -> Result<&ModelId> {
        validate_unit_value("score", value)?;
        Ok(&self.targets[self.cell_index(value)])
    }

    /// Resolves an ambiguous `value` to an adjacent target in its anchor
    /// interval: the upper anchor when `round_up` is `true`, otherwise the
    /// lower anchor. Exact anchor matches return that anchor's target.
    pub fn resolve_ambiguous(&self, value: f64, round_up: bool) -> Result<&ModelId> {
        validate_unit_value("score", value)?;
        if let Some(index) = self.anchors.iter().position(|&anchor| anchor == value) {
            return Ok(&self.targets[index]);
        }
        let upper = self.anchors.partition_point(|&anchor| anchor < value);
        // Anchors run from 0.0 to 1.0.
        let index = if round_up { upper } else { upper - 1 };
        Ok(&self.targets[index])
    }

    fn cell_index(&self, value: f64) -> usize {
        self.boundaries[1..self.targets.len()]
            .iter()
            .take_while(|&&boundary| value > boundary)
            .count()
    }

    pub(crate) fn contains(&self, target: &ModelId) -> bool {
        self.targets.contains(target)
    }

    pub(crate) fn category_for(&self, target: &ModelId) -> Option<Category> {
        if self.targets.first() == Some(target) {
            Some(Category::Efficient)
        } else if self.targets.last() == Some(target) {
            Some(Category::Capable)
        } else {
            None
        }
    }

    pub(crate) fn validate_targets(&self, available: &[ModelId]) -> Result<()> {
        let available: HashSet<&ModelId> = available.iter().collect();
        for target in &self.targets {
            if !available.contains(target) {
                return Err(LibsyError::TargetNotFound {
                    target: target.clone(),
                });
            }
        }
        Ok(())
    }
}

fn validate_positions(positions: &[f64], expected_len: usize) -> Result<()> {
    let invalid = || LibsyError::AlgorithmError {
        message:
            "pool positions must match targets, increase with distinct midpoints, and span 0 to 1"
                .to_string(),
    };
    if positions.len() != expected_len {
        return Err(invalid());
    }
    if positions
        .iter()
        .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
    {
        return Err(invalid());
    }
    if positions[0] != 0.0 || positions[expected_len - 1] != 1.0 {
        return Err(invalid());
    }
    if !positions.windows(2).all(|pair| {
        let midpoint = (pair[0] + pair[1]) / 2.0;
        pair[0] < midpoint && midpoint < pair[1]
    }) {
        return Err(invalid());
    }
    Ok(())
}

fn validate_unit_value(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(LibsyError::AlgorithmError {
            message: format!("{name} must be finite and between 0 and 1, got {value}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(names: &[&str]) -> Vec<ModelId> {
        names.iter().map(|name| ModelId::from(*name)).collect()
    }

    #[test]
    fn resolves_three_target_anchors_and_confidence() {
        let pool = TargetPool::new(ids(&["small", "medium", "large"]), vec![0.0, 0.4, 1.0])
            .expect("valid pool");
        assert_eq!(pool.target_count(), 3);
        assert_eq!(
            pool.category_for(&ModelId::from("small")),
            Some(Category::Efficient)
        );
        assert_eq!(pool.category_for(&ModelId::from("medium")), None);
        assert_eq!(
            pool.category_for(&ModelId::from("large")),
            Some(Category::Capable)
        );

        let cases = [
            (0.0, "small", 1.0),
            (0.2, "small", 0.0),
            (0.4, "medium", 1.0),
            (0.7, "medium", 0.0),
            (1.0, "large", 1.0),
        ];
        for (value, expected_target, expected_conf) in cases {
            assert_eq!(
                pool.resolve(value).expect("valid score"),
                &ModelId::from(expected_target),
                "score={value}"
            );
            let conf = pool.confidence(value).expect("valid confidence");
            assert!(
                (conf - expected_conf).abs() < 1e-12,
                "score={value}: expected {expected_conf}, got {conf}"
            );
        }
        assert_eq!(
            pool.resolve(0.200_001).expect("just above midpoint"),
            &ModelId::from("medium")
        );
        assert_eq!(
            pool.resolve(0.700_001).expect("just above midpoint"),
            &ModelId::from("large")
        );
    }

    #[test]
    fn omits_positions_for_equal_bands() {
        let pool = TargetPool::new(ids(&["a", "b", "c", "d"]), vec![]).expect("even pool");
        // Boundaries at 0.25, 0.50, 0.75; ties resolve to the lower target.
        for (value, expected) in [
            (0.0, "a"),
            (0.25, "a"),
            (0.250_001, "b"),
            (0.375, "b"),
            (0.5, "b"),
            (0.500_001, "c"),
            (0.625, "c"),
            (0.75, "c"),
            (0.750_001, "d"),
            (1.0, "d"),
        ] {
            assert_eq!(
                pool.resolve(value).unwrap(),
                &ModelId::from(expected),
                "score={value}"
            );
        }

        // At threshold = 0.5, every target has clear width (1 - 0.5) / 4 = 0.125:
        // a: [0.0, 0.125), b: (0.3125, 0.4375), c: (0.5625, 0.6875), d: (0.875, 1.0].
        for (value, expected_clear) in [
            (0.0, true),
            (0.124, true),
            (0.125, false),
            (0.3125, false),
            (0.313, true),
            (0.375, true),
            (0.437, true),
            (0.4375, false),
            (0.5625, false),
            (0.563, true),
            (0.625, true),
            (0.687, true),
            (0.6875, false),
            (0.875, false),
            (0.876, true),
            (0.8808, true),
            (1.0, true),
        ] {
            assert_eq!(
                pool.is_clear(value, 0.5).unwrap(),
                expected_clear,
                "score={value}"
            );
        }

        // Confidence is 1.0 at anchors (0.0, 0.375, 0.625, 1.0) and 0.0 at boundaries.
        for (value, expected_conf) in [
            (0.0, 1.0),
            (0.125, 0.5),
            (0.25, 0.0),
            (0.3125, 0.5),
            (0.375, 1.0),
            (0.4375, 0.5),
            (0.5, 0.0),
            (0.625, 1.0),
            (0.75, 0.0),
            (0.875, 0.5),
            (1.0, 1.0),
        ] {
            let conf = pool.confidence(value).unwrap();
            assert!(
                (conf - expected_conf).abs() < 1e-12,
                "score={value}: expected {expected_conf}, got {conf}"
            );
        }
    }

    #[test]
    fn equal_clear_band_widths_for_default_pools() {
        for n in 2..=5 {
            let names: Vec<String> = (0..n).map(|i| format!("t{i}")).collect();
            let models: Vec<ModelId> = names.iter().map(|s| ModelId::from(s.as_str())).collect();
            let pool = TargetPool::new(models.clone(), vec![]).expect("valid default pool");
            let samples = 40_000usize;
            for threshold in [0.0, 0.2, 0.5, 0.8] {
                let mut counts = vec![0usize; n];
                for step in 0..samples {
                    // Sample bin centers across [0, 1] to measure each clear region's width.
                    let value = (step as f64 + 0.5) / samples as f64;
                    if pool.is_clear(value, threshold).unwrap() {
                        let target = pool.resolve(value).unwrap();
                        let idx = models.iter().position(|m| m == target).unwrap();
                        counts[idx] += 1;
                    }
                }
                let expected = (1.0 - threshold) / n as f64;
                for (idx, count) in counts.iter().enumerate() {
                    let measured = *count as f64 / samples as f64;
                    assert!(
                        (measured - expected).abs() < 1e-3,
                        "n={n}, threshold={threshold}, target={idx}: expected width {expected}, measured {measured}"
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(matches!(
            TargetPool::new(vec![], vec![]),
            Err(LibsyError::NoTargets)
        ));
        assert!(TargetPool::new(ids(&["only"]), vec![]).is_err());
        assert!(TargetPool::new(ids(&["a", "b"]), vec![0.0, 0.5, 1.0]).is_err());
        assert!(TargetPool::new(ids(&["a", "b"]), vec![0.1, 1.0]).is_err());
        assert!(TargetPool::new(ids(&["a", "b"]), vec![0.0, 0.9]).is_err());
        assert!(TargetPool::new(ids(&["a", "b", "c"]), vec![0.0, f64::NAN, 1.0]).is_err());
        assert!(TargetPool::new(ids(&["a", "b", "c"]), vec![0.0, 1.5, 1.0]).is_err());
        assert!(TargetPool::new(ids(&["a", "b", "c"]), vec![0.0, 0.5, 0.5]).is_err());
        assert!(TargetPool::new(ids(&["a", "b", "c"]), vec![0.0, 0.0, 1.0]).is_err());
        // Adjacent floats with no distinct midpoint between them.
        let tiny = 1.0_f64 - f64::EPSILON / 2.0;
        assert!(TargetPool::new(ids(&["a", "b", "c"]), vec![0.0, tiny, 1.0]).is_err());

        let pool = TargetPool::new(ids(&["small", "large"]), vec![]).unwrap();
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            assert!(pool.resolve(bad).is_err());
            assert!(pool.resolve_ambiguous(bad, false).is_err());
            assert!(pool.confidence(bad).is_err());
            assert!(pool.is_clear(bad, 0.5).is_err());
            assert!(pool.is_clear(0.5, bad).is_err());
        }
    }

    #[test]
    fn two_target_pool_matches_stage_ambiguity_band() {
        let pool = TargetPool::new(ids(&["small", "large"]), vec![]).expect("2-target pool");
        for threshold in [0.0, 0.2, 0.5, 1.0] {
            for step in 0..=1000 {
                let p = step as f64 / 1000.0;
                let expected = if threshold == 1.0 {
                    false
                } else {
                    p < 0.5 - threshold / 2.0 || p > 0.5 + threshold / 2.0
                };
                assert_eq!(
                    pool.is_clear(p, threshold).expect("valid"),
                    expected,
                    "p={p}, threshold={threshold}"
                );
            }
        }
        let three = TargetPool::new(ids(&["s", "m", "l"]), vec![0.0, 0.4, 1.0]).unwrap();
        for anchor in [0.0, 0.4, 1.0] {
            assert!(!three.is_clear(anchor, 1.0).unwrap());
        }
    }

    #[test]
    fn exact_anchors_stay_clear_below_threshold_one() {
        let pool = TargetPool::new(ids(&["s", "m", "l"]), vec![0.0, 0.5, 1.0]).unwrap();
        let almost_one = 0.9999999999999999_f64;
        assert!(almost_one < 1.0);
        assert!(pool.is_clear(0.5, almost_one).unwrap());
        assert!(!pool.is_clear(0.5, 1.0).unwrap());
    }

    #[test]
    fn resolve_ambiguous_picks_adjacent_targets_and_exact_anchors() {
        let four = TargetPool::new(
            ids(&["luna", "terra", "sol", "astra"]),
            vec![0.0, 0.333, 0.667, 1.0],
        )
        .unwrap();
        for (value, efficient, capable) in [
            (0.0, "luna", "luna"),
            (0.15, "luna", "terra"),
            (0.333, "terra", "terra"),
            (0.45, "terra", "sol"),
            (0.667, "sol", "sol"),
            (0.88, "sol", "astra"),
            (1.0, "astra", "astra"),
        ] {
            assert_eq!(
                four.resolve_ambiguous(value, false).unwrap(),
                &ModelId::from(efficient),
                "round_down score={value}"
            );
            assert_eq!(
                four.resolve_ambiguous(value, true).unwrap(),
                &ModelId::from(capable),
                "round_up score={value}"
            );
        }

        let two = TargetPool::new(ids(&["weak", "strong"]), vec![]).unwrap();
        assert_eq!(
            two.resolve_ambiguous(0.5, false).unwrap(),
            &ModelId::from("weak")
        );
        assert_eq!(
            two.resolve_ambiguous(0.5, true).unwrap(),
            &ModelId::from("strong")
        );
    }

    #[test]
    fn rejects_duplicate_pool_targets() {
        let error = TargetPool::new(ids(&["weak", "mid", "mid", "strong"]), vec![])
            .expect_err("duplicate pool target");
        assert!(
            error.to_string().contains("duplicate pool target: mid"),
            "{error}"
        );
    }
}
