// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use switchyard_costs::session::{
    Metadata, ModelCallObservation, Pricing, SessionCall, SessionState, Usage,
};

fn session() -> SessionState {
    let mut state = SessionState::new("s", vec!["a".into(), "b".into()]);
    state.pricing = Arc::new(Pricing::parse(br#"{"prices":[{"models":["a","b"],"input":10,"cache_read":0,"output":50,"cache_write":20}]}"#).unwrap());
    state
}

fn record(state: &mut SessionState, agent: Option<&str>, model: &str, usage: Option<Usage>) {
    let mut call = SessionCall::new(ModelCallObservation {
        selected_model: model.into(),
        is_success: true,
        duration: Duration::from_millis(12),
        usage,
    });
    call.request_metadata = Some(Metadata {
        agent_id: agent.map(str::to_owned),
        ..Default::default()
    });
    state.append_call(call).unwrap();
}

fn usage(regular: u64, cached: Option<u64>, writes: Option<u64>) -> Option<Usage> {
    Some(Usage {
        input_tokens: Some(regular),
        cache: Usage::cache_details(cached, writes),
        ..Default::default()
    })
}

fn close(actual: Option<f64>, expected: f64) {
    assert!(
        (actual.unwrap() - expected).abs() < 1e-10,
        "{actual:?} != {expected}"
    );
}

fn fraction_saved(state: &SessionState) -> Option<f64> {
    let stay = state.estimated_input_cost(None, &"a".into(), 100)?;
    let switch = state.estimated_input_cost(None, &"b".into(), 100)?;
    Some((switch - stay) / switch)
}

#[test]
fn continuation_estimates_match_the_reference_policy() {
    let mut state = session();
    for (model, regular, cached) in [
        ("b", 100, 0),
        ("b", 0, 100),
        ("b", 0, 100),
        ("a", 60, 40),
        ("a", 0, 100),
    ] {
        record(&mut state, None, model, usage(regular, Some(cached), None));
    }
    close(fraction_saved(&state), 0.1);
    record(&mut state, None, "a", usage(60, Some(140), None));
    close(fraction_saved(&state), 0.4);
    // The next prompt size scales the estimate, including fractional token counts.
    close(
        state.estimated_cached_input_tokens(None, &"a".into(), 200),
        160.0,
    );
    close(
        state.estimated_cached_input_tokens(None, &"a".into(), 1),
        0.8,
    );
    record(&mut state, None, "b", usage(100, Some(0), None));
    record(&mut state, None, "a", usage(100, Some(0), None));
    close(fraction_saved(&state), 0.6);
    for _ in 0..8 {
        record(&mut state, None, "b", usage(100, Some(0), None));
        record(&mut state, None, "a", usage(50, Some(50), None));
    }
    close(fraction_saved(&state), 0.5);
    assert_eq!(state.last_model(None), Some(&"a".into()));
    record(&mut state, None, "a", None);
    assert!(
        state
            .estimated_cached_input_tokens(None, &"a".into(), 100)
            .is_none()
    );
    assert!(state.estimated_input_cost(None, &"a".into(), 100).is_none());
}

#[test]
fn estimates_preserve_unknown_usage_and_isolate_agents_and_models() {
    let mut state = session();
    assert!(state.last_model(None).is_none());
    assert!(state.estimated_input_cost(None, &"a".into(), 100).is_none());
    record(&mut state, None, "b", usage(500, Some(0), None));
    record(&mut state, None, "a", usage(0, Some(200), Some(100)));
    record(&mut state, None, "a", usage(100, Some(0), None));
    close(fraction_saved(&state), 0.5);
    close(
        state.estimated_cached_input_tokens(None, &"b".into(), 100),
        0.0,
    );
    assert!(
        state
            .estimated_input_cost(Some("child"), &"a".into(), 100)
            .is_none()
    );
    record(&mut state, Some("child"), "b", usage(0, Some(100), None));
    assert_eq!(state.last_model(Some("child")), Some(&"b".into()));
    assert_eq!(state.last_model(None), Some(&"a".into()));
    close(fraction_saved(&state), 0.5);
    close(
        state.estimated_cached_input_tokens(Some("child"), &"b".into(), 100),
        100.0,
    );
    // Missing cache counts invalidate just this agent's evidence for this model.
    record(&mut state, None, "b", usage(10, None, None));
    assert!(state.estimated_input_cost(None, &"b".into(), 100).is_none());
    close(
        state.estimated_cached_input_tokens(Some("child"), &"b".into(), 100),
        100.0,
    );
    state.pricing = Arc::default();
    assert!(state.estimated_input_cost(None, &"a".into(), 100).is_none());
    close(
        state.estimated_cached_input_tokens(None, &"a".into(), 100),
        50.0,
    );
}

#[test]
fn invalid_input_and_failed_calls_clear_earlier_cache_evidence() {
    let mut state = session();
    for invalid in [
        usage(0, Some(0), None),
        usage(u64::MAX, Some(1), None),
        usage(1, Some(1), Some(u64::MAX)),
        Some(Usage {
            cache: Usage::cache_details(Some(10), None),
            ..Default::default()
        }),
    ] {
        record(&mut state, None, "a", usage(10, Some(90), None));
        record(&mut state, None, "a", invalid);
        assert!(
            state
                .estimated_cached_input_tokens(None, &"a".into(), 100)
                .is_none()
        );
    }
    record(&mut state, None, "a", usage(10, Some(90), None));
    let mut call = SessionCall::new(ModelCallObservation {
        selected_model: "a".into(),
        is_success: false,
        duration: Duration::ZERO,
        usage: usage(10, Some(90), None),
    });
    call.request_metadata = Some(Metadata::default());
    state.append_call(call).unwrap();
    assert!(
        state
            .estimated_cached_input_tokens(None, &"a".into(), 100)
            .is_none()
    );
    assert!(!state.calls().last().unwrap().outcome.is_success);
}
