// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for buffered response translation between provider formats.

pub mod common;

use futures::{TryStreamExt, executor::block_on};
use pretty_assertions::assert_eq;
use serde_json::{Value, json};
use switchyard_protocol::{LlmResponse, ToolCall, text_response};
use switchyard_translation::{
    ContentBlock, PreservationPolicy, ProviderExtensions, StopReason, TranslationEngine,
    TranslationPolicy, WireFormat, encode_stream,
};

use common::{
    REASONING_MODEL, normalized_policy, shell_tool_call, text_and_encrypted_reasoning_details,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error + Send + Sync>>;

#[test]
fn generated_responses_messages_have_distinct_ids() -> TestResult {
    let mut response = text_response(None, "first");
    response
        .outputs
        .extend(text_response(None, "second").outputs);

    let encoded = TranslationEngine::default().encode_response(
        WireFormat::OpenAiResponses,
        &response,
        &normalized_policy(),
    )?;
    let output = &encoded.body["output"];
    assert_eq!(output[0]["content"][0]["text"], "first");
    assert_eq!(output[1]["content"][0]["text"], "second");
    assert_eq!(output[0]["id"], "msg_switchyard");
    assert_ne!(
        output[0]["id"],
        output[1]["id"].as_str().ok_or("missing ID")?
    );
    Ok(())
}

#[test]
fn responses_tool_arguments_are_not_double_encoded() -> TestResult {
    let engine = TranslationEngine::default();
    let format = WireFormat::OpenAiResponses;
    let policy = TranslationPolicy::default();
    for (arguments, expected) in [
        (json!(r#"{"city": "Paris"}"#), json!({"city": "Paris"})),
        (json!("not JSON"), json!("not JSON")),
        (json!({"city": "Paris"}), json!({"city": "Paris"})),
    ] {
        let item = json!({"type": "function_call", "call_id": "call_1",
            "name": "lookup", "arguments": arguments});
        let body = json!({"model": "fixture", "input": [item]});
        let request = engine.decode_request(format, &body, &policy)?.request;
        assert_eq!(engine.encode_request(format, &request, &policy)?.body, body);
        let output = engine
            .encode_request(format, &request, &normalized_policy())?
            .body;
        let request_wire = expected
            .as_str()
            .map_or_else(|| expected.to_string(), str::to_owned);
        assert_eq!(output["input"][0]["arguments"], request_wire);

        let body = json!({"output": [item]});
        let response = engine.decode_response(format, &body, &policy)?.response;
        assert_eq!(
            engine.encode_response(format, &response, &policy)?.body,
            body
        );

        let output = engine
            .encode_response(format, &response, &normalized_policy())?
            .body;
        let arguments = output["output"][0]["arguments"]
            .as_str()
            .ok_or("missing arguments")?;
        assert_eq!(serde_json::from_str::<Value>(arguments)?, expected);

        let events =
            block_on(encode_stream(response.into_stream(), format, None)?.try_collect::<Vec<_>>())?;
        let arguments: String = events
            .iter()
            .filter(|event| event["type"] == "response.function_call_arguments.delta")
            .filter_map(|event| event["delta"].as_str())
            .collect();
        assert_eq!(serde_json::from_str::<Value>(&arguments)?, expected);
    }
    Ok(())
}

#[test]
fn chat_tool_arguments_keep_invalid_json_as_strings() -> TestResult {
    let engine = TranslationEngine::default();
    for (arguments, expected) in [
        ("not JSON", json!("not JSON")),
        (r#"{"path":"#, json!(r#"{"path":"#)),
        (r#"{"raw":"not JSON"}"#, json!({"raw": "not JSON"})),
        (r#"{"path":"README.md"}"#, json!({"path": "README.md"})),
    ] {
        let message = json!({"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_lookup", "type": "function",
            "function": {"name": "lookup", "arguments": arguments}
        }]});
        let body = json!({"choices": [{"message": message, "finish_reason": "tool_calls"}]});
        for policy in [TranslationPolicy::default(), normalized_policy()] {
            let response = engine
                .decode_response(WireFormat::OpenAiChat, &body, &policy)?
                .response;
            let ContentBlock::ToolCall(call) = &response.outputs[0].content[0] else {
                panic!("expected a tool call");
            };
            assert_eq!(call.arguments, expected);
            let encoded = engine
                .encode_response(WireFormat::OpenAiChat, &response, &policy)?
                .body;
            assert_eq!(
                encoded["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
                arguments
            );
            let request = engine
                .decode_request(
                    WireFormat::OpenAiChat,
                    &json!({"messages": [message]}),
                    &policy,
                )?
                .request;
            let ContentBlock::ToolCall(call) = &request.messages[0].content[0] else {
                panic!("expected a history tool call");
            };
            assert_eq!(call.arguments, expected);
        }
    }
    Ok(())
}

#[test]
fn responses_native_output_is_preserved_or_rejected() -> TestResult {
    use switchyard_translation::{StreamTranslationState, TranslationError};
    let engine = TranslationEngine::default();
    let source = WireFormat::OpenAiResponses;
    let items = [
        json!({"type": "apply_patch_call", "id": "ap_1", "call_id": "call_1", "status": "completed",
            "operation": {"type": "create_file", "path": "probe.txt", "diff": "+probe\n"}}),
        json!({"type": "shell_call", "id": "sh_1", "call_id": "call_1", "status": "completed",
            "action": {"commands": ["pwd"], "timeout_ms": 1000, "max_output_length": 1024}}),
        json!({"type": "computer_call", "id": "cu_1", "call_id": "call_1", "status": "completed",
            "action": {"type": "click", "x": 10, "y": 20, "button": "left"}, "pending_safety_checks": []}),
        json!({"type": "image_generation_call", "id": "ig_1", "status": "completed", "result": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l2QAAAAASUVORK5CYII="}),
    ];
    let text = json!({"type": "message", "role": "assistant", "content": [
        {"type": "output_text", "text": "Working."}
    ]});
    let mut failures = Vec::new();
    for item in items {
        let kind = item["type"].as_str().ok_or("missing item type")?;
        let body = json!({"id": "resp_native", "model": "provider", "status": "completed", "output": [item]});
        for policy in [TranslationPolicy::default(), normalized_policy()] {
            let decoded = engine.decode_response(source, &body, &policy)?.response;
            let replay = engine.encode_response(source, &decoded, &policy)?.body;
            if replay["output"] != body["output"] {
                failures.push(format!("{kind}: same-format buffered output lost"));
            }
            for target in [
                WireFormat::OpenAiChat,
                WireFormat::AnthropicMessages,
                WireFormat::AmazonConverse,
            ] {
                for output in [json!([item]), json!([text, item])] {
                    let mut body = body.clone();
                    body["output"] = output;
                    let result = engine.translate_response(source, target, &body, &policy);
                    if !matches!(result, Err(TranslationError::UnsupportedTranslation { .. })) {
                        failures.push(format!("{kind}: {target:?} buffered did not reject"));
                    }
                }
                if !matches!(
                    engine.encode_response(target, &decoded, &policy),
                    Err(TranslationError::UnsupportedTranslation { .. })
                ) {
                    failures.push(format!(
                        "{kind}: {target:?} separate buffered encode did not reject"
                    ));
                }
            }
        }
        let mut initial = item.clone();
        initial["status"] = json!("in_progress");
        let added =
            json!({"type": "response.output_item.added", "output_index": 0, "item": initial});
        let done = json!({"type": "response.output_item.done", "output_index": 0, "item": item});
        let completed = json!({"type": "response.completed", "response": body});
        let incomplete = json!({"type": "response.incomplete", "response": {
            "id": "resp_native", "status": "incomplete", "output": [item],
            "incomplete_details": {"reason": "max_output_tokens"}
        }});
        for frames in [
            vec![added, done.clone(), completed.clone()],
            vec![done, completed.clone()],
            vec![completed.clone()],
            vec![
                json!({"type": "response.output_text.delta", "output_index": 1, "delta": "Working."}),
                completed,
            ],
            vec![incomplete],
        ] {
            let mut decoder = StreamTranslationState::default();
            let mut replay_state = StreamTranslationState::default();
            let mut replay = Vec::new();
            for frame in &frames {
                let event = engine.decode_stream_event(&mut decoder, source, frame.clone())?;
                replay.extend(engine.encode_stream_event(&mut replay_state, source, event)?);
            }
            replay.extend(engine.finish_stream(&mut replay_state, source)?);
            assert_eq!(replay, frames, "{kind}: same-format stream");
            for target in [WireFormat::OpenAiChat, WireFormat::AnthropicMessages] {
                for is_preserved in [false, true] {
                    let mut decoder = StreamTranslationState::default();
                    let mut encoder = StreamTranslationState::default();
                    let mut events = Vec::new();
                    for frame in &frames {
                        let encoded = if is_preserved {
                            let event =
                                engine.decode_stream_event(&mut decoder, source, frame.clone())?;
                            engine.encode_stream_event(&mut encoder, target, event)?
                        } else {
                            engine.translate_event(&mut encoder, source, target, frame)?
                        };
                        events.extend(encoded);
                    }
                    events.extend(engine.finish_stream(&mut encoder, target)?);
                    let errors = events
                        .iter()
                        .filter(|event| event["error"].is_object())
                        .count();
                    let last = events.last().ok_or("missing terminal error")?;
                    if !encoder.errored
                        || errors != 1
                        || !last["error"]["message"]
                            .as_str()
                            .is_some_and(|message| message.contains("not supported"))
                        || events.iter().any(|event| {
                            event["type"] == "message_stop"
                                || event["choices"][0]["finish_reason"].is_string()
                        })
                    {
                        failures.push(format!("{kind}: {target:?} stream did not terminate with one unsupported-translation error"));
                    }
                    assert!(engine.finish_stream(&mut encoder, target)?.is_empty());
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
fn responses_hosted_output_is_retained_and_unknown_items_report_lossy() -> TestResult {
    let engine = TranslationEngine::default();
    let web_search = json!({
        "id": "ws_731",
        "type": "web_search_call",
        "status": "completed",
        "action": {"type": "search", "query": "Switchyard"}
    });
    let message = json!({
        "id": "msg_visible_731",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Visible answer", "annotations": []}]
    });
    let usage = json!({"input_tokens": 12, "output_tokens": 3, "total_tokens": 15});
    let body = json!({
        "id": "resp_web_731",
        "model": "provider",
        "status": "completed",
        "output": [web_search, message],
        "usage": usage
    });
    let reject = TranslationPolicy {
        lossy_conversion_policy: switchyard_translation::LossyConversionPolicy::Reject,
        ..TranslationPolicy::default()
    };

    let decoded = engine.decode_response(WireFormat::OpenAiResponses, &body, &reject)?;
    assert!(decoded.diagnostics.is_empty());
    assert!(
        decoded
            .response
            .outputs
            .iter()
            .flat_map(|out| &out.content)
            .any(|block| matches!(
                block,
                ContentBlock::Unknown { raw, .. } if raw["type"] == "web_search_call"
            ))
    );

    let mut stripped = decoded.response.clone();
    stripped.preservation.responses.clear();
    let reconstructed = engine.encode_response(
        WireFormat::OpenAiResponses,
        &stripped,
        &TranslationPolicy::default(),
    )?;
    assert_eq!(reconstructed.body["output"][0], web_search);
    assert_eq!(reconstructed.body["output"][1]["type"], "message");

    let chat = engine.encode_response(
        WireFormat::OpenAiChat,
        &stripped,
        &TranslationPolicy::default(),
    )?;
    assert_eq!(
        chat.body["choices"][0]["message"]["content"],
        "Visible answer"
    );
    assert_eq!(chat.diagnostics.len(), 1);
    let anthropic = engine.encode_response(
        WireFormat::AnthropicMessages,
        &stripped,
        &TranslationPolicy::default(),
    )?;
    assert_eq!(
        anthropic.body["content"],
        json!([{"type": "text", "text": "Visible answer"}])
    );
    assert_eq!(anthropic.diagnostics.len(), 1);
    let converse = engine.encode_response(
        WireFormat::AmazonConverse,
        &stripped,
        &TranslationPolicy::default(),
    )?;
    assert_eq!(
        converse.body["output"]["message"]["content"],
        json!([{"text": "Visible answer"}])
    );
    assert_eq!(converse.diagnostics.len(), 1);
    for target in [
        WireFormat::OpenAiChat,
        WireFormat::AnthropicMessages,
        WireFormat::AmazonConverse,
    ] {
        assert!(matches!(
            engine.encode_response(target, &stripped, &reject),
            Err(switchyard_translation::TranslationError::LossyConversion(_))
        ));
    }

    let hosted_only = json!({
        "id": "resp_hosted_only",
        "model": "provider",
        "status": "completed",
        "output": [web_search],
        "usage": usage
    });
    let mut hosted_ir = engine
        .decode_response(WireFormat::OpenAiResponses, &hosted_only, &reject)?
        .response;
    hosted_ir.preservation.responses.clear();
    let hosted_converse = engine.encode_response(
        WireFormat::AmazonConverse,
        &hosted_ir,
        &TranslationPolicy::default(),
    )?;
    assert_eq!(
        hosted_converse.body["output"]["message"]["content"],
        json!([{"text": ""}])
    );
    assert_eq!(hosted_converse.diagnostics.len(), 1);

    let unknown_body = json!({
        "id": "resp_unknown",
        "model": "provider",
        "status": "completed",
        "output": [{"type": "future_item", "id": "fi_1"}, message]
    });
    let warned = engine.decode_response(
        WireFormat::OpenAiResponses,
        &unknown_body,
        &TranslationPolicy::default(),
    )?;
    assert_eq!(warned.diagnostics.len(), 1);
    assert!(matches!(
        engine.decode_response(WireFormat::OpenAiResponses, &unknown_body, &reject),
        Err(switchyard_translation::TranslationError::LossyConversion(_))
    ));
    Ok(())
}

#[test]
fn url_citations_survive_chat_responses_and_converse_translation() -> TestResult {
    let engine = TranslationEngine::default();
    let citation = json!({
        "start_index": 13, "end_index": 20,
        "url": "https://example.test/source", "title": "Example"
    });
    let chat_annotations = json!([{"type": "url_citation", "url_citation": citation}]);
    let mut flat_citation = citation;
    flat_citation["type"] = json!("url_citation");
    let responses_annotations = json!([flat_citation]);
    let chat = json!({
        "choices": [{"message": {
            "role": "assistant", "content": "According to Example.",
            "annotations": chat_annotations
        }, "finish_reason": "stop"}]
    });
    let responses = json!({
        "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": [{
            "type": "output_text", "text": "According to Example.",
            "annotations": responses_annotations
        }]}]
    });
    let converse = json!({
        "output": {"message": {"role": "assistant", "content": [
            {"text": "According to "},
            {"citationsContent": {
                "content": [{"text": "Example"}],
                "citations": [{"title": "Example", "location": {
                    "web": {"url": "https://example.test/source"}
                }}]
            }},
            {"text": "."}
        ]}},
        "stopReason": "end_turn"
    });
    for policy in [TranslationPolicy::default(), normalized_policy()] {
        for other_format in [WireFormat::OpenAiResponses, WireFormat::AmazonConverse] {
            let other_body = match other_format {
                WireFormat::OpenAiResponses => &responses,
                WireFormat::AmazonConverse => &converse,
                _ => unreachable!(),
            };
            let output = engine
                .translate_response(WireFormat::OpenAiChat, other_format, &chat, &policy)?
                .body;
            match other_format {
                WireFormat::OpenAiResponses => assert_eq!(
                    output["output"][0]["content"],
                    other_body["output"][0]["content"]
                ),
                WireFormat::AmazonConverse => assert_eq!(
                    output["output"]["message"]["content"],
                    other_body["output"]["message"]["content"]
                ),
                _ => unreachable!(),
            }
            let output = engine
                .translate_response(other_format, WireFormat::OpenAiChat, other_body, &policy)?
                .body;
            assert_eq!(
                output["choices"][0]["message"]["annotations"],
                chat_annotations
            );
            assert_eq!(
                output["choices"][0]["message"]["content"],
                "According to Example."
            );
        }

        // Responses text parts and messages are concatenated in Chat.
        let mut multipart = responses.clone();
        multipart["output"][0]["content"]
            .as_array_mut()
            .unwrap()
            .insert(0, json!({"type": "output_text", "text": "🌍 "}));
        multipart["output"].as_array_mut().unwrap().insert(
            0,
            json!({"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "é"}
            ]}),
        );
        let output = engine
            .translate_response(
                WireFormat::OpenAiResponses,
                WireFormat::OpenAiChat,
                &multipart,
                &policy,
            )?
            .body;
        let mut shifted = chat_annotations.clone();
        shifted[0]["url_citation"]["start_index"] = json!(16);
        shifted[0]["url_citation"]["end_index"] = json!(23);
        assert_eq!(
            output["choices"][0]["message"]["content"],
            "é🌍 According to Example."
        );
        assert_eq!(output["choices"][0]["message"]["annotations"], shifted);
    }

    // An empty refusal marker must preserve point citations in the message text.
    let mut marked = chat;
    let message = &mut marked["choices"][0]["message"];
    message["refusal"] = json!("");
    message["annotations"][0]["url_citation"]["end_index"] = json!(13);
    let rebuilt = engine.translate_response(
        WireFormat::OpenAiChat,
        WireFormat::OpenAiChat,
        &marked,
        &normalized_policy(),
    )?;
    assert_eq!(
        rebuilt.body["choices"][0]["message"],
        marked["choices"][0]["message"]
    );
    Ok(())
}

// Verifies OpenAI Chat responses map to Anthropic message responses.
#[test]
fn openai_chat_response_translates_to_anthropic_message() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "chatcmpl-test",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hello world"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["type"], "message");
    assert_eq!(output["role"], "assistant");
    assert_eq!(output["model"], "gpt-4o");
    assert_eq!(
        output["content"],
        json!([{"type": "text", "text": "Hello world"}])
    );
    assert_eq!(output["stop_reason"], "end_turn");
    assert_eq!(
        output["usage"],
        json!({"input_tokens": 10, "output_tokens": 5})
    );
    Ok(())
}

#[test]
fn buffered_refusals_survive_translation() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    let refusal = "I cannot help with that request.";
    let chat = json!({
        "id": "chatcmpl-refusal",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "refusal": refusal
            },
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    });
    let responses = json!({
        "id": "resp_refusal",
        "model": "gpt-4o",
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "refusal", "refusal": refusal}]
        }]
    });

    for (source, body) in [
        (WireFormat::OpenAiChat, chat),
        (WireFormat::OpenAiResponses, responses),
    ] {
        let decoded = engine.decode_response(source, &body, &policy)?.response;
        let output = decoded.first_output().ok_or("missing output")?;
        assert_eq!(
            output.content,
            vec![ContentBlock::Refusal {
                text: refusal.to_string()
            }],
            "{source:?} decoded content"
        );
        assert_eq!(
            output.stop_reason,
            Some(StopReason::Refusal),
            "{source:?} decoded stop reason"
        );

        let events = block_on(
            encode_stream(decoded.clone().into_stream(), WireFormat::OpenAiChat, None)?
                .try_collect::<Vec<_>>(),
        )?;
        let deltas: Vec<_> = events
            .iter()
            .map(|event| &event["choices"][0]["delta"])
            .collect();
        assert!(deltas.iter().any(|delta| delta["content"] == refusal));
        assert!(deltas.iter().any(|delta| delta["refusal"] == ""));

        // Only text and the stop reason remain after aggregation. Rebuilding
        // either OpenAI format must restore the marker without repeating text.
        let agg = block_on(LlmResponse::Stream(decoded.clone().into_stream()).into_agg())?;
        assert_eq!(agg.outputs[0].stop_reason, Some(StopReason::Refusal));
        assert_eq!(
            agg.outputs[0].content,
            [ContentBlock::Text {
                text: refusal.into()
            }]
        );
        for target in [WireFormat::OpenAiChat, WireFormat::OpenAiResponses] {
            let rebuilt = engine.encode_response(target, &agg, &policy)?.body;
            let round_trip = engine.decode_response(target, &rebuilt, &policy)?.response;
            assert_eq!(round_trip.outputs[0].stop_reason, Some(StopReason::Refusal));
            assert_eq!(
                round_trip.outputs[0].content,
                [
                    ContentBlock::Text {
                        text: refusal.into()
                    },
                    ContentBlock::Refusal {
                        text: String::new()
                    },
                ]
            );
        }

        let converse = engine.encode_response(WireFormat::AmazonConverse, &decoded, &policy)?;
        assert_eq!(converse.body["stopReason"], "content_filtered");
        assert_eq!(
            converse.body["output"]["message"]["content"],
            json!([{"text":refusal}])
        );
        assert!(
            converse
                .diagnostics
                .iter()
                .any(|d| d.code == "lossy_conversion" && d.message.contains("refusal"))
        );
        let strict = TranslationPolicy {
            lossy_conversion_policy: switchyard_translation::LossyConversionPolicy::Reject,
            ..normalized_policy()
        };
        assert!(
            matches!(engine.encode_response(WireFormat::AmazonConverse, &decoded, &strict),
            Err(switchyard_translation::TranslationError::LossyConversion(message)) if message.contains("refusal"))
        );
        let chat = engine
            .encode_response(WireFormat::OpenAiChat, &decoded, &policy)?
            .body;
        assert_eq!(
            chat["choices"][0]["message"],
            json!({"role": "assistant", "content": null, "refusal": refusal}),
            "{source:?} to Chat"
        );
        assert_eq!(chat["choices"][0]["finish_reason"], "stop");

        let responses = engine
            .encode_response(WireFormat::OpenAiResponses, &decoded, &policy)?
            .body;
        assert_eq!(
            responses["output"][0]["content"],
            json!([{"type": "refusal", "refusal": refusal}]),
            "{source:?} to Responses"
        );
        assert_eq!(responses["status"], "completed");

        let anthropic = engine
            .encode_response(WireFormat::AnthropicMessages, &decoded, &policy)?
            .body;
        assert_eq!(anthropic["content"], json!([]), "{source:?} to Anthropic");
        assert_eq!(anthropic["stop_reason"], "refusal");
        assert_eq!(
            anthropic["stop_details"],
            json!({"type": "refusal", "category": null, "explanation": refusal})
        );
    }

    for (finish, marker, expected) in [
        ("length", "", "max_tokens"),
        ("tool_calls", "", "tool_use"),
        ("length", refusal, "max_tokens"),
        ("tool_calls", refusal, "tool_use"),
    ] {
        let mut message = json!({"role": "assistant", "content": "partial", "refusal": marker});
        if finish == "tool_calls" {
            message["tool_calls"] = json!([shell_tool_call()]);
        }
        let body = json!({"choices": [{"index": 0, "message": message, "finish_reason": finish}]});
        let anthropic = engine.translate_response(
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &body,
            &policy,
        )?;
        assert_eq!(anthropic.body["stop_reason"], expected, "{finish}");
        assert!(anthropic.body["stop_details"].is_null());
        if !marker.is_empty() {
            assert_eq!(
                anthropic.body["content"][1],
                json!({"type": "text", "text": marker})
            );
        }
    }
    Ok(())
}

// Verifies Anthropic message responses map to OpenAI Chat completions.
#[test]
fn anthropic_message_response_translates_to_openai_chat_completion() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet",
        "content": [{"type": "text", "text": "Hi there"}],
        "stop_reason": "max_tokens",
        "usage": {"input_tokens": 12, "output_tokens": 7}
    });

    let output = engine
        .translate_response(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["object"], "chat.completion");
    assert_eq!(output["model"], "claude-sonnet");
    assert_eq!(output["choices"][0]["message"]["content"], "Hi there");
    assert_eq!(output["choices"][0]["finish_reason"], "length");
    assert_eq!(
        output["usage"],
        json!({"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19})
    );

    let tool_ids = [
        "call_1",
        "sy64_Y2FsbF8x",
        "sy64_ZnVuY3Rpb25zLmxpc3Rfc2tpbGxzOjA",
    ];
    let tool_body = json!({
        "id": "msg_tools",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet",
        "content": tool_ids
            .iter()
            .enumerate()
            .map(|(index, id)| json!({
                "type": "tool_use",
                "id": id,
                "name": format!("tool_{index}"),
                "input": {}
            }))
            .collect::<Vec<_>>(),
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 3, "output_tokens": 4}
    });
    let tool_output = engine
        .translate_response(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &tool_body,
            &TranslationPolicy::default(),
        )?
        .body;
    let translated_ids: Vec<&str> = tool_output["choices"][0]["message"]["tool_calls"]
        .as_array()
        .ok_or("expected tool_calls array")?
        .iter()
        .filter_map(|call| call["id"].as_str())
        .collect();
    assert_eq!(translated_ids, tool_ids);
    Ok(())
}

// Verifies Responses usage details survive when translating back to Chat Completions.
#[test]
fn responses_reasoning_usage_translates_to_openai_chat_usage_details() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "resp_test",
        "object": "response",
        "model": "gpt-reasoning",
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Visible answer"}]
        }],
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2},
            "output_tokens_details": {"reasoning_tokens": 3}
        }
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["usage"]["prompt_tokens"], 10);
    assert_eq!(output["usage"]["completion_tokens"], 5);
    assert_eq!(
        output["usage"]["completion_tokens_details"],
        json!({"reasoning_tokens": 3})
    );
    assert_eq!(
        output["usage"]["prompt_tokens_details"]["cache_write_tokens"],
        2
    );
    let decoded = engine
        .decode_response(WireFormat::OpenAiResponses, &body, &normalized_policy())?
        .response;
    assert_eq!(decoded.usage.input_tokens, Some(4));
    assert_eq!(decoded.usage.cached_input_tokens(), Some(4));
    assert_eq!(decoded.usage.cache_creation_input_tokens(), Some(2));
    assert_eq!(decoded.usage.total_tokens, Some(15));
    let mut aliased = body.clone();
    aliased["usage"] = output["usage"].clone();
    assert_eq!(
        engine
            .decode_response(WireFormat::OpenAiResponses, &aliased, &normalized_policy())?
            .response
            .usage,
        decoded.usage
    );
    let encoded = engine
        .encode_response(WireFormat::OpenAiResponses, &decoded, &normalized_policy())?
        .body;
    assert_eq!(encoded["usage"], body["usage"]);

    let mut state = switchyard_translation::StreamTranslationState::new(
        WireFormat::OpenAiResponses,
        WireFormat::OpenAiChat,
    );
    let events = engine.translate_event(
        &mut state,
        WireFormat::OpenAiResponses,
        WireFormat::OpenAiChat,
        &json!({"type": "response.completed", "response": body}),
    )?;
    assert_eq!(state.usage, decoded.usage);
    let chat = events
        .iter()
        .find(|event| event.get("usage").is_some())
        .ok_or("missing usage")?;
    assert_eq!(chat["usage"], output["usage"]);
    let mut state = switchyard_translation::StreamTranslationState::new(
        WireFormat::OpenAiChat,
        WireFormat::OpenAiResponses,
    );
    let mut events = engine.translate_event(
        &mut state,
        WireFormat::OpenAiChat,
        WireFormat::OpenAiResponses,
        &json!({"id": "chat_usage", "model": "model", "usage": output["usage"],
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
    )?;
    events.extend(engine.finish_stream(&mut state, WireFormat::OpenAiResponses)?);
    let completed = events
        .iter()
        .find(|event| event["type"] == "response.completed")
        .ok_or("missing completion")?;
    assert_eq!(completed["response"]["usage"], body["usage"]);
    Ok(())
}

// Verifies Responses reasoning and its following message remain one semantic assistant output.
#[test]
fn responses_reasoning_and_message_preserve_the_final_answer() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "resp_test",
        "object": "response",
        "model": "gpt-reasoning",
        "status": "completed",
        "output": [
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "private reasoning"}]
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Visible answer"}]
            }
        ]
    });

    let anthropic = engine
        .translate_response(
            WireFormat::OpenAiResponses,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;
    assert_eq!(
        anthropic["content"],
        json!([
            {"type": "thinking", "thinking": "private reasoning", "signature": ""},
            {"type": "text", "text": "Visible answer"}
        ])
    );

    let chat = engine
        .translate_response(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;
    assert_eq!(chat["choices"][0]["message"]["content"], "Visible answer");
    assert_eq!(
        chat["choices"][0]["message"]["reasoning_content"],
        "private reasoning"
    );
    let converse = engine.translate_response(
        WireFormat::OpenAiResponses,
        WireFormat::AmazonConverse,
        &body,
        &normalized_policy(),
    )?;
    assert_eq!(
        converse.body["output"]["message"]["content"],
        json!([
            {"reasoningContent":{"reasoningText":{"text":"private reasoning"}}},
            {"text":"Visible answer"}
        ])
    );
    Ok(())
}

// Verifies OpenAI cache usage survives the Chat-to-Responses translation used by Codex.
#[test]
fn openai_chat_cache_usage_translates_to_responses_usage_details() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "chatcmpl-test",
        "model": "gpt-cached",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Cached answer"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": 80}
        }
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["usage"]["input_tokens"], 100);
    assert_eq!(
        output["usage"]["input_tokens_details"],
        json!({"cached_tokens": 80, "cache_write_tokens": 0})
    );
    Ok(())
}

// Verifies OpenRouter's cache-write field and the legacy alias normalize identically.
#[test]
fn openai_chat_cache_write_aliases_translate_to_anthropic_usage_fields() -> TestResult {
    let engine = TranslationEngine::default();
    for cache_write_field in ["cache_write_tokens", "cache_creation_tokens"] {
        let mut body = json!({
            "id": "chatcmpl-test",
            "model": "gpt-cached",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Cached answer"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "total_tokens": 105,
                "prompt_tokens_details": {"cached_tokens": 70}
            }
        });
        body["usage"]["prompt_tokens_details"][cache_write_field] = json!(10);

        let output = engine
            .translate_response(
                WireFormat::OpenAiChat,
                WireFormat::AnthropicMessages,
                &body,
                &TranslationPolicy::default(),
            )?
            .body;

        assert_eq!(output["usage"]["input_tokens"], 20);
        assert_eq!(output["usage"]["cache_read_input_tokens"], 70);
        assert_eq!(output["usage"]["cache_creation_input_tokens"], 10);
        assert_eq!(output["usage"]["output_tokens"], 5);
    }
    Ok(())
}

// Verifies Anthropic thinking response blocks become OpenAI reasoning_content.
#[test]
fn anthropic_thinking_response_translates_to_openai_reasoning_content() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus",
        "content": [
            {"type": "thinking", "thinking": "private reasoning"},
            {"type": "text", "text": "Visible answer"}
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 12, "output_tokens": 7}
    });

    let output = engine
        .translate_response(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    let message = &output["choices"][0]["message"];
    assert_eq!(message["content"], "Visible answer");
    assert_eq!(message["reasoning_content"], "private reasoning");
    let converse = engine.translate_response(
        WireFormat::AnthropicMessages,
        WireFormat::AmazonConverse,
        &body,
        &normalized_policy(),
    )?;
    assert_eq!(
        converse.body["output"]["message"]["content"],
        json!([
            {"reasoningContent":{"reasoningText":{"text":"private reasoning"}}},
            {"text":"Visible answer"}
        ])
    );
    for (details, thinking_tokens) in [
        (json!({"thinking_tokens": 0}), 0),
        (json!({"thinking_tokens": 5}), 5),
        (json!({"thinking_tokens": null, "reasoning_tokens": 5}), 5),
    ] {
        let mut body = body.clone();
        body["usage"]["output_tokens_details"] = details;
        let decoded = engine
            .decode_response(WireFormat::AnthropicMessages, &body, &normalized_policy())?
            .response;
        assert_eq!(decoded.usage.reasoning_tokens, Some(thinking_tokens));
        assert_eq!(decoded.usage.output_tokens, Some(7));
        assert_eq!(decoded.usage.total_tokens, Some(19));

        for (target, details, field) in [
            (
                WireFormat::OpenAiChat,
                "completion_tokens_details",
                "reasoning_tokens",
            ),
            (
                WireFormat::OpenAiResponses,
                "output_tokens_details",
                "reasoning_tokens",
            ),
            (
                WireFormat::AnthropicMessages,
                "output_tokens_details",
                "thinking_tokens",
            ),
        ] {
            let output = engine
                .translate_response(
                    WireFormat::AnthropicMessages,
                    target,
                    &body,
                    &normalized_policy(),
                )?
                .body;
            assert_eq!(output["usage"][details][field], thinking_tokens);
            let mut state = switchyard_translation::StreamTranslationState::new(
                WireFormat::AnthropicMessages,
                target,
            );
            engine.translate_event(
                &mut state,
                WireFormat::AnthropicMessages,
                target,
                &json!({"type": "message_start", "message": {
                    "id": "msg_test", "model": "claude-opus", "usage": {"input_tokens": 12}
                }}),
            )?;
            engine.translate_event(
                &mut state,
                WireFormat::AnthropicMessages,
                target,
                &json!({"type": "message_delta", "delta": {}, "usage": body["usage"]}),
            )?;
            let mut events = engine.translate_event(
                &mut state,
                WireFormat::AnthropicMessages,
                target,
                &json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 7}}),
            )?;
            assert_eq!(state.usage.reasoning_tokens, Some(thinking_tokens));
            assert_eq!(state.usage.output_tokens, Some(7));
            events.extend(engine.finish_stream(&mut state, target)?);
            let usage = events
                .iter()
                .find_map(|event| {
                    event
                        .get("usage")
                        .or_else(|| event.get("response")?.get("usage"))
                })
                .ok_or("missing terminal usage")?;
            assert_eq!(usage[details][field], thinking_tokens);
        }
    }
    Ok(())
}

// Verifies OpenAI reasoning_content becomes a separate Responses reasoning item.
#[test]
fn openai_reasoning_response_translates_to_responses_reasoning_item() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "chatcmpl-test",
        "model": "gpt-reasoning",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "reasoning_content": "private reasoning",
                "content": "Visible answer"
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 4,
            "completion_tokens": 3,
            "total_tokens": 7,
            "completion_tokens_details": {"reasoning_tokens": 2}
        }
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["output"][0]["type"], "reasoning");
    assert_eq!(
        output["output"][0]["summary"][0],
        json!({"type": "summary_text", "text": "private reasoning"})
    );
    assert_eq!(output["output"][1]["type"], "message");
    assert_eq!(output["output"][1]["content"][0]["text"], "Visible answer");
    assert_eq!(
        output["usage"]["output_tokens_details"],
        json!({"reasoning_tokens": 2})
    );
    Ok(())
}

#[test]
fn openai_reasoning_response_preserves_visible_content_presence() -> TestResult {
    let engine = TranslationEngine::default();
    for content in [json!(null), json!(""), json!("Answer")] {
        let mut body = json!({
            "id": "chatcmpl-test",
            "model": "gpt-reasoning",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning_content": "private reasoning"
                },
                "finish_reason": "length"
            }]
        });
        let mut expected = vec![json!({
            "type": "thinking",
            "thinking": "private reasoning",
            "signature": ""
        })];
        if let Some(text) = content.as_str() {
            expected.push(json!({"type": "text", "text": text}));
        }
        body["choices"][0]["message"]["content"] = content;

        let output = engine
            .translate_response(
                WireFormat::OpenAiChat,
                WireFormat::AnthropicMessages,
                &body,
                &normalized_policy(),
            )?
            .body;

        assert_eq!(output["content"], json!(expected), "input: {body}");
        assert_eq!(output["stop_reason"], "max_tokens");
    }
    Ok(())
}

#[test]
fn openai_chat_response_round_trips_reasoning_details() -> TestResult {
    let engine = TranslationEngine::default();
    // Exercise the normalized IR path instead of replaying the original JSON.
    let policy = normalized_policy();
    let details = text_and_encrypted_reasoning_details();
    let body = json!({
        "id": "chatcmpl-test",
        "model": REASONING_MODEL,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "reasoning": "fallback text",
                "reasoning_details": details,
                "tool_calls": [shell_tool_call()]
            },
            "finish_reason": "tool_calls"
        }]
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiChat,
            &body,
            &policy,
        )?
        .body;

    assert_eq!(
        output["choices"][0]["message"]["reasoning_details"],
        details
    );
    assert_eq!(
        output["choices"][0]["message"]["reasoning_content"],
        "Inspect the tool result."
    );
    Ok(())
}

// Verifies reasoning-only responses do not synthesize visible output text.
#[test]
fn openai_reasoning_only_response_translates_to_responses_reasoning_only() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "chatcmpl-test",
        "model": "gpt-reasoning",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "reasoning_content": "private reasoning",
                "content": null
            },
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    let items = output["output"]
        .as_array()
        .ok_or("Responses output should be an array")?;
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["type"], "reasoning");
    assert_eq!(items[0]["summary"][0]["text"], "private reasoning");
    Ok(())
}

// Verifies OpenAI tool-call responses become Responses function-call output items.
#[test]
fn openai_chat_response_with_tool_call_translates_to_responses_output_item() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "chatcmpl-test",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{\"q\":\"rust\"}"}
                }, {
                    "id": "call_2", "type": "function",
                    "function": {"name": "mcp__docs__search", "arguments": "{\"query\":\"streaming\"}"}
                }, {
                    "id": "call_3", "type": "function",
                    "function": {"name": "exec", "arguments": "{\"input\":\"ls -la\"}"}
                }, {
                    "id": "call_4", "type": "function",
                    "function": {"name": "docs__search", "arguments": "{}"}
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["object"], "response");
    assert_eq!(
        output["output"],
        json!([
            {"type": "function_call", "call_id": "call_1", "name": "search",
                "arguments": "{\"q\": \"rust\"}"},
            {"type": "function_call", "call_id": "call_2", "name": "mcp__docs__search",
                "arguments": "{\"query\": \"streaming\"}"},
            {"type": "function_call", "call_id": "call_3", "name": "exec",
                "arguments": "{\"input\": \"ls -la\"}"},
            {"type": "function_call", "call_id": "call_4", "name": "docs__search",
                "arguments": "{}"}
        ])
    );
    assert_eq!(
        output["usage"],
        json!({
            "input_tokens": 4,
            "output_tokens": 3,
            "total_tokens": 7,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0}
        })
    );

    let policy = TranslationPolicy::default();
    let request = engine.decode_request(
        WireFormat::OpenAiResponses,
        &json!({
            "input": "Search and list files",
            "tools": [
                {"type": "function", "name": "search", "parameters": {}},
                {"type": "function", "name": "docs__search", "parameters": {}},
                {"type": "namespace", "name": "mcp__docs", "tools": [
                    {"type": "function", "name": "search", "parameters": {}}
                ]},
                {"type": "custom", "name": "exec", "format": {"type": "text"}}
            ]
        }),
        &policy,
    )?;
    let extensions = &request.request.extensions;
    let empty = ProviderExtensions::default();
    let mut restored = output.clone();
    restored["output"] = json!([
        {"type": "function_call", "call_id": "call_1", "name": "search",
            "arguments": "{\"q\": \"rust\"}"},
        {"type": "function_call", "call_id": "call_2", "name": "search",
            "namespace": "mcp__docs", "arguments": "{\"query\": \"streaming\"}"},
        {"type": "custom_tool_call", "call_id": "call_3", "name": "exec", "input": "ls -la"},
        {"type": "function_call", "call_id": "call_4", "name": "docs__search", "arguments": "{}"}
    ]);
    let anthropic = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &body,
            &policy,
        )?
        .body;
    let converse = json!({
        "output":{"message":{"role":"assistant","content":[
            {"toolUse":{"toolUseId":"call_1","name":"search","input":{"q":"rust"}}},
            {"toolUse":{"toolUseId":"call_2","name":"mcp__docs__search","input":{"query":"streaming"}}},
            {"toolUse":{"toolUseId":"call_3","name":"exec","input":{"input":"ls -la"}}},
            {"toolUse":{"toolUseId":"call_4","name":"docs__search","input":{}}}
        ]}},
        "stopReason":"tool_use","usage":{"inputTokens":4,"outputTokens":3,"totalTokens":7}
    });
    let mut preserved = output.clone();
    preserved["output"][2]["id"] = json!("fc_custom");
    let mut restored_preserved = restored.clone();
    restored_preserved["output"][2]["id"] = json!("ctc_custom");

    for (name, source, target, body, extensions, expected) in [
        (
            "no extensions",
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &empty,
            &output,
        ),
        (
            "namespace and custom restored",
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            extensions,
            &restored,
        ),
        (
            "Converse tool calls",
            WireFormat::OpenAiChat,
            WireFormat::AmazonConverse,
            &body,
            extensions,
            &converse,
        ),
        (
            "Anthropic unchanged",
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &body,
            extensions,
            &anthropic,
        ),
        (
            "preserved response restored",
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            &preserved,
            extensions,
            &restored_preserved,
        ),
    ] {
        let translated =
            engine.translate_response_with_extensions(source, target, body, extensions, &policy)?;
        assert_eq!(&translated.body, expected, "{name}");
        assert!(translated.diagnostics.is_empty(), "{name}");
    }
    Ok(())
}

// Custom tools match before namespaces are restored, buffered and streamed.
#[test]
fn namespaced_function_sharing_a_custom_tool_name_stays_a_function() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let request = engine.decode_request(
        WireFormat::OpenAiResponses,
        &json!({
            "input": "Patch the file",
            "tools": [
                {"type": "custom", "name": "apply_patch", "format": {"type": "text"}},
                {"type": "namespace", "name": "workspace", "tools": [
                    {"type": "function", "name": "apply_patch", "parameters": {}}
                ]}
            ]
        }),
        &policy,
    )?;
    let extensions = &request.request.extensions;
    let calls = [
        ("call_1", "apply_patch", r#"{"input": "*** Begin Patch"}"#),
        ("call_2", "workspace__apply_patch", "{}"),
    ];
    let expected = [
        json!(["custom_tool_call", "apply_patch", null]),
        json!(["function_call", "apply_patch", "workspace"]),
    ];
    let items = |output: &[Value]| -> Vec<Value> {
        output
            .iter()
            .map(|item| json!([item["type"], item["name"], item["namespace"]]))
            .collect()
    };

    let body = json!({
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "m",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": calls.map(|(id, name, arguments)| json!({
                    "id": id, "type": "function", "function": {"name": name, "arguments": arguments}
                }))
            }
        }],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
    });
    let buffered = engine
        .translate_response_with_extensions(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            extensions,
            &policy,
        )?
        .body;
    let output = buffered["output"]
        .as_array()
        .ok_or("output should be an array")?;
    assert_eq!(items(output), expected, "buffered");

    let mut sse = String::new();
    for (index, (id, name, arguments)) in calls.iter().enumerate() {
        let chunk = json!({"id": "chatcmpl-1", "model": "m", "choices": [{"index": 0, "delta": {
            "tool_calls": [{"index": index, "id": id, "type": "function",
                "function": {"name": name, "arguments": arguments}}]
        }}]});
        sse.push_str(&format!("data: {chunk}\n\n"));
    }
    let finish = json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]});
    sse.push_str(&format!("data: {finish}\n\ndata: [DONE]\n\n"));
    let decoded = engine.decode_stream(
        WireFormat::OpenAiChat,
        futures::stream::iter([Ok(sse.into_bytes())]),
    )?;
    let events = block_on(
        engine
            .encode_stream_with_extensions(WireFormat::OpenAiResponses, decoded, None, extensions)?
            .try_collect::<Vec<_>>(),
    )?;
    let done: Vec<Value> = events
        .iter()
        .filter(|event| event["type"] == "response.output_item.done")
        .map(|event| event["item"].clone())
        .collect();
    assert_eq!(items(&done), expected, "streamed items");
    let completed = events
        .iter()
        .find(|event| event["type"] == "response.completed")
        .ok_or("expected response.completed")?;
    let output = completed["response"]["output"]
        .as_array()
        .ok_or("completed output should be an array")?;
    assert_eq!(items(output), expected, "streamed response.completed");
    Ok(())
}

// Verifies mixed assistant text and tool calls both survive into Responses output.
#[test]
fn openai_chat_response_with_text_and_tool_call_translates_both_to_responses() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "chatcmpl-test",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Let me check.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":\"rust\"}"}
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
    });

    let mut output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["output"][0]["type"], "message");
    assert_eq!(output["output"][0]["content"][0]["text"], "Let me check.");
    assert_eq!(output["output"][1]["type"], "function_call");
    assert_eq!(output["output"][1]["call_id"], "call_1");

    // Check text before the tool call, then reverse the items to check text after it.
    for _ in 0..2 {
        let decoded = engine
            .decode_response(
                WireFormat::OpenAiResponses,
                &output,
                &TranslationPolicy::default(),
            )?
            .response;
        assert_eq!(decoded.outputs[0].stop_reason, Some(StopReason::ToolUse));
        output["output"]
            .as_array_mut()
            .ok_or("output should be an array")?
            .reverse();
    }
    Ok(())
}

// Verifies both Responses usage detail objects are emitted even when the upstream reports no
// cache or reasoning breakdown. The Responses schema types them as required, so omitting them
// makes the payload unparseable by OpenAI-SDK clients.
#[test]
fn openai_chat_usage_without_breakdowns_still_emits_responses_usage_details() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "chatcmpl-test",
        "model": "plain-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hi"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 41, "completion_tokens": 3, "total_tokens": 44}
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["usage"],
        json!({
            "input_tokens": 41,
            "output_tokens": 3,
            "total_tokens": 44,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0}
        })
    );
    Ok(())
}

// Verifies a partial breakdown does not suppress the other detail object: an upstream that
// reports cached tokens but no reasoning tokens must still carry both.
#[test]
fn openai_chat_cache_only_usage_still_emits_reasoning_details() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "chatcmpl-test",
        "model": "cache-only-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hi"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 41,
            "completion_tokens": 3,
            "total_tokens": 44,
            "prompt_tokens_details": {"cached_tokens": 32}
        }
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["usage"]["input_tokens_details"],
        json!({"cached_tokens": 32, "cache_write_tokens": 0})
    );
    assert_eq!(
        output["usage"]["output_tokens_details"],
        json!({"reasoning_tokens": 0})
    );
    Ok(())
}

// Verifies a token-limit stop is reported as an incomplete Responses result.
#[test]
fn openai_chat_length_finish_translates_to_incomplete_responses_status() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "chatcmpl-test",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Half an ans"},
            "finish_reason": "length"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["status"], "incomplete");
    assert_eq!(
        output["incomplete_details"],
        json!({"reason": "max_output_tokens"})
    );
    assert_eq!(output["output"][0]["status"], "incomplete");
    Ok(())
}

// Verifies a filter stop is reported as an incomplete Responses result, not a completed one.
#[test]
fn openai_chat_content_filter_finish_translates_to_incomplete_responses_status() -> TestResult {
    let engine = TranslationEngine::default();
    for (finish_reason, status, incomplete_details) in [
        ("stop", "completed", Value::Null),
        (
            "content_filter",
            "incomplete",
            json!({"reason": "content_filter"}),
        ),
    ] {
        let body = json!({
            "id": "chatcmpl-test",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Partial answer"},
                "finish_reason": finish_reason
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        });

        let output = engine
            .translate_response(
                WireFormat::OpenAiChat,
                WireFormat::OpenAiResponses,
                &body,
                &TranslationPolicy::default(),
            )?
            .body;

        assert_eq!(output["status"], status, "{finish_reason}");
        assert_eq!(
            output["incomplete_details"], incomplete_details,
            "{finish_reason}"
        );
        assert_eq!(output["output"][0]["status"], status, "{finish_reason}");
        assert_eq!(
            output["output"][0]["content"][0]["text"], "Partial answer",
            "{finish_reason}"
        );
    }
    Ok(())
}

// Verifies a truncated Responses source keeps its stop reason when re-encoded.
#[test]
fn incomplete_responses_source_survives_translation() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "resp_1",
        "object": "response",
        "model": "gpt-4o",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Half an ans"}]
        }],
        "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["choices"][0]["finish_reason"], "length");
    Ok(())
}

#[test]
fn responses_stop_reason_precedence_and_fallbacks() -> TestResult {
    use StopReason::{EndTurn, MaxTokens, Refusal, ToolUse};

    let engine = TranslationEngine::default();
    let message = json!({"type": "message", "content": [{"type": "output_text", "text": "Hi"}]});
    let refusal = json!({"type": "message", "content": [{"type": "refusal", "refusal": "No"}]});
    let tool =
        json!({"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": "{}"});
    let reasoning = json!({"type": "reasoning", "summary": []});
    let no_status = json!({"incomplete_details": null});
    let incomplete = json!({"status": "incomplete", "incomplete_details": null});
    let completed = json!({"status": "completed", "incomplete_details": null});
    let truncated = json!({
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"}
    });
    for (mut body, output, expected) in [
        (no_status.clone(), json!([message]), EndTurn),
        (no_status, json!([reasoning]), EndTurn),
        (incomplete.clone(), json!([message]), EndTurn),
        (incomplete.clone(), json!([reasoning]), EndTurn),
        (incomplete.clone(), json!([tool]), ToolUse),
        (incomplete, json!([]), EndTurn),
        (completed.clone(), json!([reasoning]), EndTurn),
        (completed.clone(), json!([refusal, message]), Refusal),
        (completed, json!([tool, refusal]), ToolUse),
        (truncated, json!([tool]), MaxTokens),
    ] {
        body["output"] = output;
        let decoded =
            engine.decode_response(WireFormat::OpenAiResponses, &body, &normalized_policy())?;
        assert_eq!(
            decoded.response.outputs[0].stop_reason,
            Some(expected),
            "{body}"
        );
    }

    for (output, tool_index) in [(json!([tool, refusal]), 0), (json!([refusal, tool]), 1)] {
        let anthropic = engine.translate_response(
            WireFormat::OpenAiResponses,
            WireFormat::AnthropicMessages,
            &json!({"status": "completed", "output": output}),
            &normalized_policy(),
        )?;
        assert_eq!(anthropic.body["stop_reason"], "tool_use");
        assert_eq!(anthropic.body["content"][tool_index]["type"], "tool_use");
        assert_eq!(anthropic.body["content"][1 - tool_index]["text"], "No");
    }
    Ok(())
}

// Incomplete responses can carry a stop reason even when the output list is empty.
#[test]
fn incomplete_responses_reason_reaches_other_clients() -> TestResult {
    let engine = TranslationEngine::default();
    let message = json!({
        "type": "message",
        "role": "assistant",
        "status": "incomplete",
        "content": [{"type": "output_text", "text": "Partial answer", "annotations": []}]
    });
    for (reason, output, finish_reason, stop_reason, converse_reason) in [
        (
            "content_filter",
            json!([message]),
            "content_filter",
            "refusal",
            "content_filtered",
        ),
        (
            "content_filter",
            json!([]),
            "content_filter",
            "refusal",
            "content_filtered",
        ),
        (
            "max_output_tokens",
            json!([]),
            "length",
            "max_tokens",
            "max_tokens",
        ),
    ] {
        let body = json!({
            "id": "resp_1",
            "object": "response",
            "model": "gpt-4o",
            "status": "incomplete",
            "incomplete_details": {"reason": reason},
            "output": output,
            "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14}
        });
        let converse = engine.translate_response(
            WireFormat::OpenAiResponses,
            WireFormat::AmazonConverse,
            &body,
            &normalized_policy(),
        )?;
        assert_eq!(
            converse.body["stopReason"], converse_reason,
            "{reason} with output {output}"
        );
        let chat = engine
            .translate_response(
                WireFormat::OpenAiResponses,
                WireFormat::OpenAiChat,
                &body,
                &TranslationPolicy::default(),
            )?
            .body;
        assert_eq!(
            chat["choices"][0]["finish_reason"], finish_reason,
            "{reason} with output {}",
            body["output"]
        );
        let anthropic = engine
            .translate_response(
                WireFormat::OpenAiResponses,
                WireFormat::AnthropicMessages,
                &body,
                &TranslationPolicy::default(),
            )?
            .body;
        assert_eq!(
            anthropic["stop_reason"], stop_reason,
            "{reason} with output {}",
            body["output"]
        );
    }
    Ok(())
}

#[test]
fn failed_responses_return_upstream_failure_with_provider_message() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "resp_failed",
        "object": "response",
        "model": "gpt-4o",
        "status": "failed",
        "error": {"code": "server_error", "message": "deterministic upstream failure"},
        "output": [],
        "usage": null
    });

    let target = WireFormat::OpenAiChat;
    let error = engine
        .translate_response(
            WireFormat::OpenAiResponses,
            target,
            &body,
            &TranslationPolicy::default(),
        )
        .err()
        .ok_or_else(|| format!("{target:?} accepted a failed response"))?;
    assert_eq!(error.kind(), "UpstreamFailure");
    assert!(error.to_string().contains("deterministic upstream failure"));
    Ok(())
}

// Verifies Chat `abort`, `error` and `repetition` finish reasons fail the turn.
#[test]
fn failed_finish_reasons_return_upstream_failure() -> TestResult {
    let engine = TranslationEngine::default();
    for reason in ["abort", "error", "repetition"] {
        let body = json!({
            "id": "chatcmpl-test", "object": "chat.completion", "model": "gpt-4o",
            "choices": [{"index": 0, "finish_reason": reason,
                "message": {"role": "assistant", "content": "partial"}}]
        });
        let error = engine
            .translate_response(
                WireFormat::OpenAiChat,
                WireFormat::AnthropicMessages,
                &body,
                &TranslationPolicy::default(),
            )
            .err()
            .ok_or_else(|| format!("accepted finish_reason {reason}"))?;
        assert_eq!(error.kind(), "UpstreamFailure");
        assert!(error.to_string().contains(reason), "{error}");
    }
    Ok(())
}

// Moderation stops retain their signal; refusal details become opaque IR text.
#[test]
fn content_filter_and_refusal_translate_across_formats() -> TestResult {
    let engine = TranslationEngine::default();

    // An OpenAI moderation stop reaches Anthropic clients as `refusal`, not `end_turn`.
    // OpenAI reports no policy category, so the refusal carries the null form that
    // Anthropic documents for a refusal mapping to no named category.
    let openai = json!({
        "id": "chatcmpl-test",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Partial answer"},
            "finish_reason": "content_filter"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    });
    let output = engine
        .translate_response(
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &openai,
            &TranslationPolicy::default(),
        )?
        .body;
    assert_eq!(output["stop_reason"], "refusal");
    assert_eq!(
        output["stop_details"],
        json!({"type": "refusal", "category": null, "explanation": null})
    );

    // The distinction survives the other direction rather than being flattened.
    let anthropic = json!({
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "Partial answer"}],
        "stop_reason": "refusal",
        "stop_details": {
            "type": "refusal",
            "category": "cyber",
            "explanation": "This request was declined because it could enable cyber harm."
        },
        "usage": {"input_tokens": 10, "output_tokens": 5}
    });
    let output = engine
        .translate_response(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &anthropic,
            &TranslationPolicy::default(),
        )?
        .body;
    assert_eq!(output["choices"][0]["finish_reason"], "stop");
    assert_eq!(output["choices"][0]["message"]["content"], "Partial answer");
    assert_eq!(
        output["choices"][0]["message"]["refusal"],
        "cyber: This request was declined because it could enable cyber harm."
    );

    // Without preservation, the category prefix remains part of the explanation.
    let output = engine
        .translate_response(
            WireFormat::AnthropicMessages,
            WireFormat::AnthropicMessages,
            &anthropic,
            &TranslationPolicy {
                preservation: switchyard_translation::PreservationPolicy::Disabled,
                ..TranslationPolicy::default()
            },
        )?
        .body;
    assert_eq!(output["stop_reason"], "refusal");
    assert_eq!(output["content"], anthropic["content"]);
    assert_eq!(
        output["stop_details"],
        json!({
            "type": "refusal",
            "category": null,
            "explanation": "cyber: This request was declined because it could enable cyber harm."
        })
    );
    Ok(())
}

// A Responses reasoning item that carries only `encrypted_content` must survive a
// buffered decode/encode through the codec (preservation disabled so the same-format
// shortcut cannot mask a lossy codec), or a buffering caller loses the client's only
// replayable reasoning payload.
#[test]
fn responses_encrypted_reasoning_item_survives_buffered_round_trip() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "resp_1",
        "object": "response",
        "status": "completed",
        "model": "kimi-k3",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_upstream",
                "status": "completed",
                "summary": [],
                "encrypted_content": "opaque-encrypted-reasoning"
            },
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "done", "annotations": []}]
            }
        ],
        "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7}
    });
    let policy = TranslationPolicy {
        preservation: PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    };

    let output = engine
        .translate_response(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            &body,
            &policy,
        )?
        .body;

    let reasoning = output["output"]
        .as_array()
        .ok_or("Responses output should be an array")?
        .iter()
        .find(|item| item["type"] == "reasoning")
        .ok_or("output should include the reasoning item")?;
    assert_eq!(reasoning["encrypted_content"], "opaque-encrypted-reasoning");
    // The payload only verifies upstream under the id it was issued with.
    assert_eq!(reasoning["id"], "rs_upstream");
    Ok(())
}

// A freeform tool call returned by the upstream must reach the client as a `custom_tool_call`
// again once the response is re-encoded with the request's extensions, and as a function-style
// call with an `input` argument when the client speaks chat.
#[test]
fn responses_custom_tool_call_output_round_trips_with_request_extensions() -> TestResult {
    let engine = TranslationEngine::default();
    let request = json!({
        "model": "gpt-5.6-luna",
        "input": "List files",
        "tools": [{
            "type": "custom",
            "name": "exec",
            "description": "Runs a shell command.",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.*/"}
        }]
    });
    let decoded_request = engine.decode_request(
        WireFormat::OpenAiResponses,
        &request,
        &TranslationPolicy::default(),
    )?;
    let response = json!({
        "id": "resp_1",
        "object": "response",
        "status": "completed",
        "model": "gpt-5.6-luna",
        "output": [{
            "type": "custom_tool_call",
            "id": "ctc_1",
            "call_id": "call_1",
            "name": "exec",
            "input": "ls -la",
            "status": "completed"
        }],
        "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7}
    });
    let policy = TranslationPolicy {
        preservation: PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    };

    let ir = engine
        .decode_response(WireFormat::OpenAiResponses, &response, &policy)?
        .response;
    let encoded = engine
        .encode_response_with_extensions(
            WireFormat::OpenAiResponses,
            &ir,
            &decoded_request.request.extensions,
            &policy,
        )?
        .body;
    let item = encoded["output"]
        .as_array()
        .ok_or("output should be an array")?
        .iter()
        .find(|item| item["type"] == "custom_tool_call")
        .ok_or("the call must be re-emitted as custom_tool_call")?;
    assert_eq!(item["name"], "exec");
    assert_eq!(item["call_id"], "call_1");
    assert_eq!(item["input"], "ls -la");
    assert!(item.get("arguments").is_none(), "{item}");

    // Without the request extensions (e.g. a plain chat client) the call stays function-style.
    let chat = engine
        .encode_response(WireFormat::OpenAiChat, &ir, &policy)?
        .body;
    let call = &chat["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "exec");
    assert_eq!(call["function"]["arguments"], "{\"input\":\"ls -la\"}");
    Ok(())
}

#[test]
fn buffered_responses_to_chat_preserves_upstream_inference_cost_and_provider_cost() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "id": "resp_luna", "object": "response", "model": "openai/gpt-6-luna", "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]}],
        "usage": {
            "input_tokens": 9, "output_tokens": 16, "total_tokens": 25,
            "cost": 0, "is_byok": true,
            "cost_details": {"upstream_inference_cost": 0.0000089}
        }
    });

    let output = engine
        .translate_response(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["usage"]["prompt_tokens"], 9);
    assert_eq!(output["usage"]["completion_tokens"], 16);
    assert_eq!(output["usage"]["total_tokens"], 25);
    assert_eq!(output["usage"]["cost"], 0.0);
    assert_eq!(
        output["usage"]["cost_details"]["upstream_inference_cost"],
        0.0000089
    );
    Ok(())
}

// Start from normalized IR so provider replay cannot mask an encoder mismatch.
#[test]
fn buffered_and_streaming_stop_reasons_match() -> TestResult {
    use StopReason::*;
    use WireFormat::{AmazonConverse, AnthropicMessages, OpenAiChat, OpenAiResponses};

    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    let context = "model_context_window_exceeded";
    let schema = "schema_enforcement_failed";
    for (reason, chat, incomplete, anthropic, converse) in [
        (EndTurn, "stop", None, "end_turn", "end_turn"),
        (StopSequence, "stop", None, "stop_sequence", "stop_sequence"),
        (
            MaxTokens,
            "length",
            Some("max_output_tokens"),
            "max_tokens",
            "max_tokens",
        ),
        (ToolUse, "tool_calls", None, "tool_use", "tool_use"),
        (
            ContentFilter,
            "content_filter",
            Some("content_filter"),
            "refusal",
            "content_filtered",
        ),
        (Refusal, "stop", None, "refusal", "content_filtered"),
        (ContextWindowExceeded, "stop", None, context, context),
        (
            MalformedModelOutput,
            "stop",
            None,
            schema,
            "malformed_model_output",
        ),
        (MalformedToolUse, "stop", None, schema, "malformed_tool_use"),
        (Error, "stop", None, "end_turn", "end_turn"),
        (Unknown, "stop", None, "end_turn", "end_turn"),
    ] {
        let mut response = text_response(None, "answer");
        let output = &mut response.outputs[0];
        output.stop_reason = Some(reason);
        if reason == ToolUse {
            output.content = vec![ContentBlock::ToolCall(ToolCall {
                id: "call_1".into(),
                name: "lookup".into(),
                arguments: json!({}),
            })];
        } else if reason == Refusal {
            output.content = vec![ContentBlock::Refusal {
                text: "declined".into(),
            }];
        }
        for (format, buffered, streamed, expected) in [
            (
                OpenAiChat,
                "/choices/0/finish_reason",
                "/choices/0/finish_reason",
                chat,
            ),
            (
                AnthropicMessages,
                "/stop_reason",
                "/delta/stop_reason",
                anthropic,
            ),
            (
                AmazonConverse,
                "/stopReason",
                "/messageStop/stopReason",
                converse,
            ),
            (
                OpenAiResponses,
                "/status",
                "/response/status",
                if incomplete.is_some() {
                    "incomplete"
                } else {
                    "completed"
                },
            ),
        ] {
            let body = engine.encode_response(format, &response, &policy)?.body;
            assert_eq!(
                body.pointer(buffered),
                Some(&json!(expected)),
                "{format:?} {reason:?}"
            );
            let events = block_on(
                encode_stream(response.clone().into_stream(), format, None)?
                    .try_collect::<Vec<_>>(),
            )?;
            let stops: Vec<_> = events
                .iter()
                .filter_map(|event| event.pointer(streamed).and_then(Value::as_str))
                .filter(|status| *status != "in_progress")
                .collect();
            assert_eq!(stops, [expected], "{format:?} {reason:?}");
            if format == OpenAiResponses {
                let terminal = events.last().ok_or("missing Responses event")?;
                assert_eq!(terminal["type"], format!("response.{expected}"));
                let details = json!(incomplete.map(|reason| json!({"reason": reason})));
                assert_eq!(body["incomplete_details"], details);
                assert_eq!(terminal["response"]["incomplete_details"], details);
            }
        }
    }
    Ok(())
}
