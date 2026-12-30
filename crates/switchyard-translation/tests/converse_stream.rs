// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aws_smithy_eventstream::frame::{read_message_from, write_message_to};
use aws_smithy_types::event_stream::{Header, HeaderValue, Message};
use futures::{StreamExt, TryStreamExt, executor::block_on, stream};
use serde_json::{Value, json};
use switchyard_protocol::{
    LlmClientError, LlmResponseChunk, LlmResponseStreamEvent, LlmStreamError,
};
use switchyard_translation::codecs::converse::encode_frame;
use switchyard_translation::{StreamTranslationState, TranslationEngine, WireFormat};

const CONVERSE: WireFormat = WireFormat::AmazonConverse;

fn frame(headers: &[(&'static str, &str)], body: &[u8]) -> Vec<u8> {
    let headers = headers
        .iter()
        .map(|&(key, value)| Header::new(key, HeaderValue::String(value.to_owned().into())))
        .collect();
    let mut bytes = Vec::new();
    write_message_to(&Message::new_from_parts(headers, body.to_vec()), &mut bytes).unwrap();
    bytes
}

#[test]
fn converse_replays_native_events_and_translates_supported_chunks() {
    block_on(async {
        let engine = TranslationEngine::default();
        let events = [
            json!({"messageStart":{"role":"assistant"}}),
            json!({"contentBlockDelta":{"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"think"}}}}),
            json!({"contentBlockDelta":{"contentBlockIndex":0,"delta":{"reasoningContent":{"signature":"sig"}}}}),
            json!({"contentBlockStop":{"contentBlockIndex":0}}),
            json!({"contentBlockDelta":{"contentBlockIndex":1,"delta":{"text":"Héllo"}}}),
            json!({"contentBlockDelta":{"contentBlockIndex":1,"delta":{"citation":{"title":"source"}}}}),
            json!({"contentBlockStop":{"contentBlockIndex":1}}),
            json!({"contentBlockStart":{"contentBlockIndex":2,"start":{"toolUse":{"type":"server_tool_use","name":"search","toolUseId":"server"}}}}),
            json!({"contentBlockDelta":{"contentBlockIndex":2,"delta":{"toolUse":{"input":"{}"}}}}),
            json!({"contentBlockStop":{"contentBlockIndex":2}}),
            json!({"contentBlockStart":{"contentBlockIndex":3,"start":{"toolUse":{"type":"tool_use","name":"weather","toolUseId":"client"}}}}),
            json!({"contentBlockDelta":{"contentBlockIndex":3,"delta":{"toolUse":{"input":"{}"}}}}),
            json!({"contentBlockStop":{"contentBlockIndex":3}}),
            json!({"messageStop":{"stopReason":"tool_use"}}),
            json!({"metadata":{"usage":{"inputTokens":4,"outputTokens":2,"totalTokens":6},"metrics":{"latencyMs":42}}}),
        ];
        let bytes: Vec<u8> = events
            .iter()
            .flat_map(|event| encode_frame(event).unwrap())
            .collect();
        let chunks: Vec<_> = bytes.chunks(13).map(|c| Ok(c.to_vec())).collect();
        let decoded = engine
            .decode_stream(CONVERSE, stream::iter(chunks))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert!(
            matches!(decoded[2].normalized(), [LlmResponseChunk::ReasoningDetailsDelta { details, .. }] if details[0]["signature"] == "sig")
        );
        for index in [5, 7, 8] {
            assert!(decoded[index].normalized().is_empty());
        }
        let [stop, usage] = decoded.last_chunk().unwrap();
        assert!(matches!(
            (stop.normalized(), usage.normalized()),
            ([LlmResponseChunk::MessageStop { .. }], [LlmResponseChunk::Usage(u)])
                if u.total_tokens == Some(6)
        ));

        for target in [
            CONVERSE,
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            WireFormat::AnthropicMessages,
        ] {
            let input = Box::pin(stream::iter(decoded.clone().into_iter().map(Ok)));
            let wire: Vec<Value> = engine
                .encode_stream(target, input, None)
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            if target == CONVERSE {
                assert_eq!(wire, events);
                continue;
            }
            if target == WireFormat::OpenAiChat {
                let mut state = StreamTranslationState::default();
                let start = engine
                    .translate_event(&mut state, CONVERSE, target, &events[0])
                    .unwrap();
                assert_eq!(start.len(), 1);
                assert_eq!(start[0]["choices"][0]["delta"], json!({"role":"assistant"}));
                assert_eq!(wire[0]["choices"], start[0]["choices"]);
                assert!(
                    wire[0]["id"]
                        .as_str()
                        .unwrap()
                        .starts_with("chatcmpl_converse_id_")
                );
                assert_ne!(wire[0]["id"], start[0]["id"]);
                assert!(wire.iter().all(|chunk| chunk["id"] == wire[0]["id"]));
                assert!(
                    wire[1..]
                        .iter()
                        .all(|event| event["choices"][0]["delta"].get("role").is_none())
                );
            }
            let sse: String = wire
                .iter()
                .map(|event| format!("data: {event}\n\n"))
                .collect();
            let decoded = engine
                .decode_stream(target, stream::iter([Ok(sse.into_bytes())]))
                .unwrap();
            let rebuilt: Vec<Value> = engine
                .encode_stream(CONVERSE, decoded, None)
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let deltas: String = rebuilt
                .iter()
                .filter_map(|e| e["contentBlockDelta"]["delta"]["text"].as_str())
                .collect();
            let calls: Vec<_> = rebuilt
                .iter()
                .filter_map(|e| e["contentBlockStart"]["start"].get("toolUse"))
                .collect();
            assert_eq!(deltas, "Héllo", "{target}");
            assert_eq!(
                calls,
                [&json!({"name":"weather","toolUseId":"client"})],
                "{target}"
            );
            assert_eq!(rebuilt[rebuilt.len() - 2], events[13], "{target}");
            assert_eq!(
                rebuilt.last().unwrap()["metadata"]["usage"]["totalTokens"],
                6,
                "{target}"
            );
        }
    });
}

#[test]
fn normalized_converse_merges_text_and_keeps_each_reasoning_signature() {
    let engine = TranslationEngine::default();
    let mut state = StreamTranslationState::default();
    for (source, target, delta) in [
        (2, 0, json!({"text":"A"})),
        (3, 1, json!({"reasoningContent":{"text":"first"}})),
        (4, 2, json!({"reasoningContent":{"text":"second"}})),
        (5, 0, json!({"text":"B"})),
        (3, 1, json!({"reasoningContent":{"signature":"sig1"}})),
        (4, 2, json!({"reasoningContent":{"signature":"sig2"}})),
    ] {
        let event = json!({"contentBlockDelta":{"contentBlockIndex":source,"delta":delta}});
        let emitted = engine
            .translate_event(&mut state, CONVERSE, CONVERSE, &event)
            .unwrap();
        assert_eq!(
            emitted.last(),
            Some(&json!({"contentBlockDelta":{"contentBlockIndex":target,"delta":delta}}))
        );
    }
}

#[test]
fn normalized_converse_preserves_model_stop_reasons() {
    let engine = TranslationEngine::default();
    for reason in [
        "malformed_model_output",
        "malformed_tool_use",
        "model_context_window_exceeded",
    ] {
        let event = json!({"messageStop":{"stopReason":reason}});
        let emitted = engine
            .translate_event(
                &mut StreamTranslationState::default(),
                CONVERSE,
                CONVERSE,
                &event,
            )
            .unwrap();
        assert_eq!(emitted.last(), Some(&event));
    }
}

#[test]
fn finish_closes_only_open_replayed_converse_blocks() {
    let engine = TranslationEngine::default();
    let mut state = StreamTranslationState::default();
    for event in [
        json!({"messageStart":{"role":"assistant"}}),
        json!({"contentBlockDelta":{"contentBlockIndex":4,"delta":{"citation":{}}}}),
        json!({"contentBlockDelta":{"contentBlockIndex":2,"delta":{"text":"hello"}}}),
        json!({"contentBlockStop":{"contentBlockIndex":2}}),
    ] {
        let event = engine
            .decode_stream_event(&mut state, CONVERSE, event)
            .unwrap();
        engine
            .encode_stream_event(&mut state, CONVERSE, event)
            .unwrap();
    }
    assert_eq!(
        engine.finish_stream(&mut state, CONVERSE).unwrap(),
        [
            json!({"contentBlockStop":{"contentBlockIndex":4}}),
            json!({"messageStop":{"stopReason":"end_turn"}}),
        ]
    );
}

// A terminal marker must retain tool-use completion even without a finish-reason chunk.
#[test]
fn chat_tool_call_finishes_converse_with_tool_use_reason() {
    let engine = TranslationEngine::default();
    for (finish_reason, is_async) in [
        (Some("tool_calls"), false),
        (None, false),
        (Some("length"), false),
        (Some("tool_calls"), true),
        (None, true),
        (Some("length"), true),
    ] {
        let mut source = vec![
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_weather","type":"function","function":{"name":"lookup_","arguments":"{\"city\":"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"\"Paris\"}"}}]}}]}),
        ];
        if let Some(reason) = finish_reason {
            source.push(json!({"choices":[{"index":0,"delta":{},"finish_reason":reason}]}));
        }
        let events: Vec<Value> = if is_async {
            let mut sse: String = source
                .iter()
                .map(|event| format!("data: {event}\n\n"))
                .collect();
            sse.push_str("data: [DONE]\n\n");
            let decoded = engine
                .decode_stream(WireFormat::OpenAiChat, stream::iter([Ok(sse.into_bytes())]))
                .unwrap();
            block_on(
                engine
                    .encode_stream(CONVERSE, decoded, None)
                    .unwrap()
                    .try_collect(),
            )
            .unwrap()
        } else {
            let mut state = StreamTranslationState::new(WireFormat::OpenAiChat, CONVERSE);
            let mut events = Vec::new();
            for event in source {
                events.extend(
                    engine
                        .translate_event(&mut state, WireFormat::OpenAiChat, CONVERSE, &event)
                        .unwrap(),
                );
            }
            events.extend(engine.finish_stream(&mut state, CONVERSE).unwrap());
            assert!(
                engine
                    .finish_stream(&mut state, CONVERSE)
                    .unwrap()
                    .is_empty()
            );
            events
        };
        let tools: Vec<_> = events
            .iter()
            .filter_map(|event| event["contentBlockStart"]["start"].get("toolUse"))
            .collect();
        assert_eq!(
            tools,
            [&json!({"name":"lookup_weather","toolUseId":"call_weather"})]
        );
        let arguments: String = events
            .iter()
            .filter_map(|event| event["contentBlockDelta"]["delta"]["toolUse"]["input"].as_str())
            .collect();
        assert_eq!(arguments, r#"{"city":"Paris"}"#);
        let stop_reason = if finish_reason == Some("length") {
            "max_tokens"
        } else {
            "tool_use"
        };
        assert_eq!(
            events.last().unwrap(),
            &json!({"messageStop":{"stopReason":stop_reason}}),
            "finish_reason={finish_reason:?}, is_async={is_async}"
        );
    }
}

#[test]
fn converse_distinguishes_upstream_exceptions_from_invalid_frames() {
    block_on(async {
        let engine = TranslationEngine::default();
        let decode = |bytes| {
            engine
                .decode_stream(CONVERSE, stream::iter([Ok(bytes)]))
                .unwrap()
        };
        for (headers, body, kind) in [
            (
                vec![
                    (":message-type", "exception"),
                    (":exception-type", "throttlingException"),
                    (":content-type", "application/json"),
                ],
                br#"{"message":"slow down"}"#.as_slice(),
                "throttlingException",
            ),
            (
                vec![
                    (":message-type", "exception"),
                    (":exception-type", "futureFailure"),
                    (":content-type", "application/json"),
                ],
                br#"{"message":"slow down","retry":5}"#.as_slice(),
                "error",
            ),
            (
                vec![
                    (":message-type", "error"),
                    (":error-code", "Throttled"),
                    (":error-message", "slow down"),
                ],
                b"".as_slice(),
                "error",
            ),
        ] {
            let chunks =
                stream::iter([Ok(frame(&headers, body))]).chain(stream::poll_fn(move |_| {
                    panic!("polled the body after {kind}")
                }));
            let events: Vec<_> = engine
                .decode_stream(CONVERSE, chunks)
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            assert!(
                matches!(events[0].normalized(), [LlmResponseChunk::StreamError {message}] if message.contains("slow down"))
            );
            let input = stream::iter(events.into_iter().map(Ok)).boxed();
            let error = engine
                .encode_stream(CONVERSE, input, None)
                .unwrap()
                .next()
                .await
                .unwrap()
                .unwrap_err();
            let LlmStreamError::Upstream(event) = error else {
                panic!("expected an upstream error");
            };
            assert_eq!(event[kind]["message"], "slow down");
            let bytes = encode_frame(&event).unwrap();
            let replay = read_message_from(bytes.as_slice()).unwrap();
            for (name, value) in headers {
                assert!(replay.headers().contains(&Header::new(
                    name,
                    HeaderValue::String(value.to_owned().into())
                )));
            }
            assert_eq!(replay.payload().as_ref(), body);
        }
        // A source can close before supplying a fragmented tool's name.
        let partial = LlmResponseStreamEvent::new(vec![LlmResponseChunk::ToolCallDelta {
            index: 0,
            id: Some("call".into()),
            name: None,
            arguments_delta: Some("{}".into()),
        }]);
        let input = Box::pin(stream::iter([Ok(partial)]));
        let result = engine
            .encode_stream(CONVERSE, input, None)
            .unwrap()
            .try_collect::<Vec<_>>()
            .await;
        assert!(
            matches!(result, Err(LlmStreamError::Upstream(event)) if event["internalServerException"]["message"].as_str().unwrap().contains("tool ID and name"))
        );

        let complete = encode_frame(&json!({"messageStop":{"stopReason":"end_turn"}})).unwrap();
        let mut corrupt = complete.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        for bytes in [
            corrupt,
            complete[..12].to_vec(),
            encode_frame(&json!({"messageStart":{"role":"assistant"}})).unwrap(),
            frame(
                &[(":message-type", "event"), (":event-type", "messageStop")],
                b"{",
            ),
        ] {
            let result = decode(bytes).try_collect::<Vec<_>>().await;
            assert!(matches!(
                result,
                Err(LlmClientError::ResponseTranslation(_))
            ));
        }
    });
}
