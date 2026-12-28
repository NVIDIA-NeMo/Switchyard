// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::Duration;

use crate::session::{
    CostPrediction, Metadata, ModelCallObservation, ObservedCall, PredictionHorizon,
    PredictionMethod, PredictionRequest, SessionCall, SessionState, Usage,
};

const K: u64 = 1_000;

/// One completed call. `bytes` is the recorded size of the prompt, `tokens` is
/// the prompt in thousands of tokens, and `read` is the part of it that the model
/// read from its cache. `None` for `read` is usage without a read count.
#[derive(Clone, Copy)]
struct Call {
    agent: Option<&'static str>,
    target: &'static str,
    bytes: u64,
    tokens: u64,
    read: Option<u64>,
    output: Option<u64>,
    failed: bool,
}

/// A call by the root agent with a prompt of `kilobytes` thousand bytes.
fn call(target: &'static str, kilobytes: u64, tokens: u64, read: u64, output: u64) -> Call {
    Call {
        agent: None,
        target,
        bytes: kilobytes * K,
        tokens,
        read: Some(read),
        output: Some(output),
        failed: false,
    }
}

fn session(calls: &[Call]) -> SessionState {
    let mut session = SessionState::new("s", vec![]);
    for call in calls {
        // Half of what the model did not read is a cache write, and half is plain input.
        let read = call.read.map(|read| read * K);
        let fresh = call.tokens * K - read.unwrap_or(0);
        let usage = Usage {
            input_tokens: Some(fresh / 2),
            output_tokens: call.output,
            cache: Usage::cache_details(read, Some(fresh - fresh / 2)),
            ..Default::default()
        };
        let mut record = SessionCall::new(ObservedCall {
            outcome: ModelCallObservation {
                logical_call_id: None,
                selected_model: "provider-model".into(),
                is_success: !call.failed,
                duration: Duration::ZERO,
                usage: Some(usage),
            },
            request: Default::default(),
            response: None,
        });
        record.request_metadata = Some(Metadata {
            agent_id: call.agent.map(str::to_owned),
            ..Default::default()
        });
        record.response_metadata = Some(Metadata {
            served_model: Some(call.target.into()),
            ..Default::default()
        });
        record.record_sent_request(call.bytes);
        session.append_call(record).unwrap();
    }
    session
}

/// A prediction of `input` prompt tokens, of which the model reads `reused` from
/// its cache.
fn next(input: u64, output: u64, reused: u64) -> Option<(u64, u64, Option<u64>)> {
    Some((input, input - reused, Some(output)))
}

/// One agent moves between two models. `weak` counts one token for every four
/// bytes and `strong` counts one for every two. Each model reads most of the
/// prompt from its cache while it keeps the agent. After the other model has
/// served the agent, `weak` still reads most of it and `strong` reads little.
#[test]
fn a_trajectory_predicts_the_next_call_on_each_model() {
    let trajectory = [
        call("weak", 40, 10, 0, 400),     // 1: the first use of weak
        call("weak", 44, 11, 10, 500),    // 2: a stay
        call("weak", 48, 12, 11, 600),    // 3: a stay
        call("strong", 52, 26, 0, 2000),  // 4: the first use of strong
        call("strong", 56, 28, 26, 3000), // 5: a stay
        call("weak", 60, 15, 12, 500),    // 6: a return
        call("weak", 64, 16, 15, 700),    // 7: a stay
        call("strong", 68, 34, 0, 2500),  // 8: a return
        call("strong", 72, 36, 34, 1000), // 9: a stay
        call("weak", 76, 19, 16, 500),    // 10: a return
        call("strong", 80, 40, 9, 2600),  // 11: a return
        call("weak", 84, 21, 19, 450),    // 12: a return
    ];
    // Each row is the prediction after that many calls, for a prompt four thousand
    // bytes longer than the last one.
    let predict = |calls: usize, target: &str| {
        let bytes = (40 + 4 * calls as u64) * K;
        session(&trajectory[..calls])
            .predict_usage(None, &target.into(), bytes)
            .map(|call| (call.input, call.uncached, call.output))
    };

    // Two calls give too few prompt sizes for weak.
    assert_eq!(predict(2, "weak"), None);
    // Three calls give its token count per byte, and two of them were stays, which
    // read 21,000 of 23,000 tokens.
    assert_eq!(predict(3, "weak"), next(13_000, 500, 11_870));
    // No call of strong yet, then too few.
    assert_eq!(predict(3, "strong"), None);
    assert_eq!(predict(5, "strong"), None);
    // Strong has four calls, and only one of them was a return.
    assert_eq!(predict(10, "strong"), None);
    // After call 11 strong serves the agent, so its next call is a stay: its stays
    // read 60,000 of 64,000 tokens. A return to weak reads 28,000 of 34,000.
    assert_eq!(predict(11, "strong"), next(42_000, 2_500, 39_375));
    assert_eq!(predict(11, "weak"), next(21_000, 500, 17_294));
    // After call 12 weak serves the agent. Its three stays read 36,000 of 39,000
    // tokens. The two returns to strong read 9,000 of 74,000.
    let (stay, switch) = (predict(12, "weak"), predict(12, "strong"));
    assert_eq!(stay, next(22_000, 500, 20_308));
    assert_eq!(switch, next(44_000, 2_500, 5_351));
    assert_eq!(session(&trajectory).last_model(None), Some(&"weak".into()));
}

#[test]
fn only_reported_usage_of_the_same_agent_counts_as_reuse() {
    let stays = [
        call("weak", 40, 10, 0, 500),
        call("weak", 40, 10, 9, 500),
        call("weak", 40, 10, 9, 500),
    ];
    let predict = |calls: &[Call], agent| {
        session(calls)
            .predict_usage(agent, &"weak".into(), 40 * K)
            .map(|call| (call.input, call.uncached, call.output))
    };
    assert_eq!(predict(&stays, None), next(10_000, 500, 9_000));
    let with = |extra: Call| [&stays[..], &[extra]].concat();
    let stay = call("weak", 40, 10, 0, 500);

    // A reported zero is a stay that read nothing: 18,000 of 30,000.
    assert_eq!(predict(&with(stay), None), next(10_000, 500, 6_000));
    // Usage without a read count is not a reuse sample.
    let unreported = Call { read: None, ..stay };
    assert_eq!(predict(&with(unreported), None), next(10_000, 500, 9_000));
    // A failed call is not a sample, and it is not the agent's latest call.
    let failed = Call {
        failed: true,
        target: "strong",
        ..stay
    };
    assert_eq!(predict(&with(failed), None), next(10_000, 500, 9_000));
    // Another agent's calls give prompt sizes for the model, but not its reuse.
    let child = Call {
        agent: Some("child"),
        ..stay
    };
    assert_eq!(predict(&with(child), None), next(10_000, 500, 9_000));
    assert_eq!(predict(&with(child), Some("child")), None);
    // A call with a recorded prompt size of zero gives a reply size and a reuse
    // sample only. Two sized calls after three such calls are too few. With a
    // third, the first sized call is a stay that read nothing: 36,000 of 50,000.
    let unsized_calls = stays.map(|call| Call { bytes: 0, ..call });
    let sized = |calls: usize| [&unsized_calls[..], &stays[..calls]].concat();
    assert_eq!(predict(&sized(2), None), None);
    assert_eq!(predict(&sized(3), None), next(10_000, 500, 7_200));

    // Only the eight most recent stays count: these read all of the prompt, after
    // three that read none of it.
    let cold = [call("weak", 40, 10, 0, 500); 4];
    let warm = [call("weak", 40, 10, 10, 500); 8];
    assert_eq!(
        predict(&[&cold[..], &warm[..]].concat(), None),
        next(10_000, 500, 10_000)
    );
}

#[test]
fn sizing_window_and_optional_output_are_independent_of_reuse() {
    // Older prompts had half as many tokens per byte. Only two calls reported output.
    let old = [Call {
        output: None,
        ..call("weak", 40, 10, 9, 0)
    }; 32];
    let recent = [Call {
        output: None,
        ..call("weak", 40, 20, 18, 0)
    }; 32];
    let mut calls = [&old[..], &recent[..]].concat();
    calls[0].output = Some(500);
    calls[1].output = Some(500);
    let session = session(&calls);
    let target = "weak".into();
    let prediction = session.predict_cost(PredictionRequest::NextCall {
        agent_id: None,
        target: &target,
        prompt_bytes: 40 * K,
        method: PredictionMethod::CalibrationSamples,
    });
    assert_eq!(prediction.horizon, PredictionHorizon::NextCall);
    assert_eq!(
        prediction.usage,
        session.predict_usage(None, &target, 40 * K)
    );
    let predicted = prediction.usage.unwrap();
    assert_eq!(
        (predicted.input, predicted.uncached, predicted.output),
        (20_000, 2_000, None)
    );
    assert_eq!(
        (predicted.size_samples, predicted.reuse_samples),
        (Some(32), Some(8))
    );

    let mut serialized = serde_json::to_value(prediction).unwrap();
    assert_eq!(
        serde_json::from_value::<CostPrediction>(serialized.clone()).unwrap(),
        prediction
    );
    serialized["usage"]["cache_write"] = 2_001.into();
    assert!(serde_json::from_value::<CostPrediction>(serialized).is_err());
}
