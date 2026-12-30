// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};
use switchyard_translation::codecs::converse::{decode_response, encode_response};
use switchyard_translation::{
    ContentBlock, DeterministicIdPolicy, LossyConversionPolicy, PreservationPolicy, Result, Role,
    StopReason, TranslationEngine, TranslationError, TranslationPolicy, UrlCitation, WireFormat,
};

fn response(content: Value) -> Value {
    json!({
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 4, "outputTokens": 2, "totalTokens": 6},
        "metrics": {"latencyMs": 82}
    })
}

#[test]
fn decodes_one_ordered_output_including_parallel_tool_calls() -> Result<()> {
    let redacted = json!({"reasoningContent":{"redactedContent":"AQID"}});
    let future = json!({"futureContent":{"value":1}});
    let mut body = response(json!([
        {"reasoningContent":{"reasoningText":{"text":"Check both.","signature":"sig"}}},
        redacted, {"text":"Checking."},
        {"toolUse":{"toolUseId":"a","name":"check","input":{"job":1}}},
        {"toolUse":{"type":"tool_use","toolUseId":"b","name":"check","input":{"job":2}}},
        future
    ]));
    body["stopReason"] = json!("tool_use");
    let preserve = TranslationPolicy {
        deterministic_ids: DeterministicIdPolicy::Preserve,
        ..strict_rebuild()
    };
    let decoded = decode_response(&body, &preserve)?;
    assert!(decoded.diagnostics.is_empty());
    let response = decoded.response;
    assert_eq!(response.id, None);
    let custom = TranslationPolicy {
        deterministic_ids: DeterministicIdPolicy::GenerateStable {
            prefix: "claim12".into(),
        },
        ..strict_rebuild()
    };
    for (prefix, policy) in [("sw_", TranslationPolicy::default()), ("claim12_", custom)] {
        let generated = decode_response(&body, &policy)?;
        assert!(generated.diagnostics.is_empty());
        assert_eq!(generated.response.outputs, response.outputs);
        let id = generated.response.id.as_deref().unwrap();
        let uuid = uuid::Uuid::parse_str(id.strip_prefix(prefix).unwrap()).unwrap();
        assert_eq!(uuid.get_version_num(), 7);
        assert_ne!(
            generated.response.id,
            decode_response(&body, &policy)?.response.id
        );
    }
    assert_eq!(response.model, None);
    assert_eq!(response.outputs.len(), 1);
    let output = &response.outputs[0];
    assert_eq!(output.role, Role::Assistant);
    assert_eq!(output.stop_reason, Some(StopReason::ToolUse));
    let [
        ContentBlock::Reasoning {
            text, signature, ..
        },
        ContentBlock::Unknown { provider, raw },
        ContentBlock::Text { text: visible },
        ContentBlock::ToolCall(first),
        ContentBlock::ToolCall(second),
        ContentBlock::Unknown {
            provider: future_provider,
            raw: future_raw,
        },
    ] = output.content.as_slice()
    else {
        panic!("unexpected output: {:?}", output.content)
    };
    assert_eq!(text, "Check both.");
    assert_eq!(signature.as_deref(), Some("sig"));
    assert_eq!(provider, &WireFormat::AmazonConverse.into());
    assert_eq!(raw, &redacted);
    assert_eq!(visible, "Checking.");
    assert_eq!(
        (&first.id[..], &first.name[..], &first.arguments),
        ("a", "check", &json!({"job":1}))
    );
    assert_eq!(
        (&second.id[..], &second.name[..], &second.arguments),
        ("b", "check", &json!({"job":2}))
    );
    assert_eq!(future_provider, provider);
    assert_eq!(future_raw, &future);
    Ok(())
}

#[test]
fn web_citations_span_generated_characters_only() -> Result<()> {
    let body = response(json!([
        {"text":"🦀 "}, {"reasoningContent":{"reasoningText":{"text":"hidden"}}},
        {"citationsContent":{"content":[{"text":"café"},{"text":"!"}],"citations":[
            {"title":"A","location":{"web":{"url":"https://a.example"}}},
            {"location":{"web":{"url":"https://b.example"}}}
        ]}},
        {"text":" — "},
        {"citationsContent":{"content":[{"text":"月"}],"citations":[
            {"title":"C","location":{"web":{"url":"https://c.example"}}}
        ]}}
    ]));
    let decoded = decode_response(&body, &TranslationPolicy::default())?;
    assert!(decoded.diagnostics.is_empty());
    let expected = [
        (2, 7, "A", "https://a.example"),
        (2, 7, "", "https://b.example"),
        (10, 11, "C", "https://c.example"),
    ]
    .map(|(start_index, end_index, title, url)| UrlCitation {
        start_index,
        end_index,
        title: title.into(),
        url: url.into(),
    });
    assert_eq!(decoded.response.outputs[0].url_citations, expected);
    let encoded = TranslationEngine::default().encode_response(
        WireFormat::OpenAiResponses,
        &decoded.response,
        &TranslationPolicy::default(),
    )?;
    assert!(encoded.diagnostics.is_empty());
    let content = &encoded.body["output"][1]["content"];
    let expected_content: Vec<_> = [
        ("🦀 ", vec![]),
        (
            "café",
            vec![("A", "https://a.example"), ("", "https://b.example")],
        ),
        (
            "!",
            vec![("A", "https://a.example"), ("", "https://b.example")],
        ),
        (" — ", vec![]),
        ("月", vec![("C", "https://c.example")]),
    ]
    .into_iter()
    .map(|(text, sources)| {
        let annotations: Vec<_> = sources
            .into_iter()
            .map(|(title, url)| {
                json!({
                    "type": "url_citation", "start_index": 0, "end_index": text.chars().count(),
                    "title": title, "url": url
                })
            })
            .collect();
        json!({"type": "output_text", "text": text, "annotations": annotations})
    })
    .collect();
    assert_eq!(*content, json!(expected_content));
    Ok(())
}

#[test]
fn non_web_citations_keep_text_and_report_lost_attribution() -> Result<()> {
    for location in [
        json!({"documentPage":{"documentIndex":0,"start":1,"end":2}}),
        json!({"documentChar":{"documentIndex":0,"start":14,"end":25}}),
        json!({"documentChunk":{"documentIndex":0,"start":1,"end":2}}),
        json!({"searchResultLocation":{"searchResultIndex":0,"start":1,"end":2}}),
    ] {
        let body = response(json!([{"citationsContent":{
            "content":[{"text":"Thirty days."}],"citations":[{"location":location}]
        }}]));
        let decoded = decode_response(&body, &TranslationPolicy::default())?;
        assert_eq!(
            decoded.response.outputs[0].content,
            [ContentBlock::Text {
                text: "Thirty days.".into()
            }]
        );
        assert!(decoded.response.outputs[0].url_citations.is_empty());
        assert_eq!(decoded.diagnostics.len(), 1);
        assert_eq!(decoded.diagnostics[0].code, "lossy_conversion");
        assert_eq!(
            decoded.response.preservation.responses[&WireFormat::AmazonConverse.into()],
            body
        );
        let strict = TranslationPolicy {
            lossy_conversion_policy: LossyConversionPolicy::Reject,
            ..Default::default()
        };
        assert!(matches!(
            decode_response(&body, &strict),
            Err(TranslationError::LossyConversion(_))
        ));
    }
    Ok(())
}

#[test]
fn normalizes_stop_reasons_and_keeps_native_distinctions_without_preservation() -> Result<()> {
    let policy = TranslationPolicy {
        preservation: PreservationPolicy::Disabled,
        ..Default::default()
    };
    for (wire, reason, keep_native) in [
        ("end_turn", StopReason::EndTurn, false),
        ("stop_sequence", StopReason::StopSequence, false),
        ("tool_use", StopReason::ToolUse, false),
        ("max_tokens", StopReason::MaxTokens, false),
        ("content_filtered", StopReason::ContentFilter, false),
        ("guardrail_intervened", StopReason::ContentFilter, true),
        ("malformed_model_output", StopReason::Error, true),
        ("malformed_tool_use", StopReason::Error, true),
        ("model_context_window_exceeded", StopReason::Unknown, true),
        ("future_reason", StopReason::Unknown, true),
    ] {
        let mut body = response(json!([{"text":"done"}]));
        body["stopReason"] = json!(wire);
        let decoded = decode_response(&body, &policy)?.response;
        assert_eq!(decoded.outputs[0].stop_reason, Some(reason), "{wire}");
        let native = &decoded.extensions.fields["switchyard_converse_fields"];
        assert_eq!(native["stopReason"].as_str(), keep_native.then_some(wire));
        assert!(decoded.preservation.responses.is_empty());
    }
    let engine = TranslationEngine::default();
    let mut body = response(json!([{"text":"PREFIX"}]));
    body["stopReason"] = json!("stop_sequence");
    let messages = engine.translate_response(
        WireFormat::AmazonConverse,
        WireFormat::AnthropicMessages,
        &body,
        &strict_rebuild(),
    )?;
    assert_eq!(messages.body["stop_reason"], "stop_sequence");
    assert_eq!(
        messages.body["content"],
        json!([{"type":"text","text":"PREFIX"}])
    );
    let ir = engine
        .decode_response(WireFormat::AnthropicMessages, &messages.body, &policy)?
        .response;
    assert_eq!(
        encode_response(&ir, &strict_rebuild())?.body["stopReason"],
        "stop_sequence"
    );
    for (target, path, expected) in [
        (WireFormat::OpenAiChat, "/choices/0/finish_reason", "stop"),
        (WireFormat::OpenAiResponses, "/status", "completed"),
    ] {
        let encoded = engine.encode_response(target, &ir, &strict_rebuild())?;
        assert_eq!(encoded.body.pointer(path), Some(&json!(expected)));
        assert!(encoded.diagnostics.is_empty());
        let decoded = engine.decode_response(target, &encoded.body, &policy)?;
        assert_eq!(decoded.response.outputs[0].content, ir.outputs[0].content);
        assert_eq!(
            decoded.response.outputs[0].stop_reason,
            Some(StopReason::EndTurn)
        );
    }
    Ok(())
}

#[test]
fn keeps_reported_usage_separate_from_missing_counts() -> Result<()> {
    let mut body = response(json!([{"text":"done"}]));
    body["usage"] = json!({"inputTokens":2, "outputTokens":3, "totalTokens":35,
        "cacheReadInputTokens":10,
        "cacheDetails":[{"ttl":"1h","inputTokens":12},{"ttl":"5m","inputTokens":8}]
    });
    let usage = decode_response(&body, &TranslationPolicy::default())?
        .response
        .usage;
    assert_eq!(
        (usage.input_tokens, usage.output_tokens, usage.total_tokens),
        (Some(2), Some(3), Some(35))
    );
    assert_eq!(usage.cached_input_tokens(), Some(10));
    assert_eq!(usage.cache_creation_input_tokens(), Some(20));
    assert_eq!(
        usage.cache.unwrap().cache_creation_1h_input_tokens,
        Some(12)
    );

    body["usage"]["cacheWriteInputTokens"] = json!(0);
    let usage = decode_response(&body, &TranslationPolicy::default())?
        .response
        .usage;
    assert_eq!(usage.cache_creation_input_tokens(), Some(0));

    body["usage"] = json!({"inputTokens":0, "cacheReadInputTokens":0});
    let usage = decode_response(&body, &TranslationPolicy::default())?
        .response
        .usage;
    assert_eq!(
        (usage.input_tokens, usage.output_tokens, usage.total_tokens),
        (Some(0), None, None)
    );
    assert_eq!(usage.cached_input_tokens(), Some(0));
    assert_eq!(usage.cache_creation_input_tokens(), None);
    Ok(())
}

fn strict_rebuild() -> TranslationPolicy {
    TranslationPolicy {
        preservation: PreservationPolicy::Disabled,
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..Default::default()
    }
}

#[test]
fn rebuilds_native_response_with_zero_latency_and_specific_stop_reason() -> Result<()> {
    let policy = strict_rebuild();
    let mut body = response(json!([
        {"reasoningContent":{"reasoningText":{"text":"thinking","signature":"abc"}}},
        {"reasoningContent":{"redactedContent":"AQID"}}, {"text":"answer"}
    ]));
    body["metrics"] = json!({"latencyMs":0});
    body["stopReason"] = json!("stop_sequence");
    body["additionalModelResponseFields"] = json!({"stop_sequence":"END"});
    body["trace"] = json!({"guardrail":{}});
    body["futureField"] = json!([1, 2]);
    let mut ir = decode_response(&body, &policy)?.response;
    assert_eq!(
        ir.extensions.fields["switchyard_converse_fields"]["futureField"],
        body["futureField"]
    );
    let encoded = encode_response(&ir, &policy)?;
    assert_eq!(encoded.body, body);
    assert!(encoded.diagnostics.is_empty());
    let anthropic = TranslationEngine::default().encode_response(
        WireFormat::AnthropicMessages,
        &ir,
        &policy,
    )?;
    assert_eq!(anthropic.body["stop_reason"], "stop_sequence");
    assert_eq!(
        anthropic.body["content"][1],
        json!({"type":"redacted_thinking","data":"AQID"})
    );
    ir.outputs[0].stop_reason = Some(StopReason::MaxTokens);
    assert_eq!(
        encode_response(&ir, &policy)?.body["stopReason"],
        "max_tokens"
    );
    for reason in [StopReason::Unknown, StopReason::Error] {
        ir.outputs[0].stop_reason = Some(reason);
        assert_eq!(
            encode_response(&ir, &policy)?.body["stopReason"],
            "end_turn"
        );
    }
    body["stopReason"] = json!("future_reason");
    assert_eq!(
        encode_response(&decode_response(&body, &policy)?.response, &policy)?.body,
        body
    );
    Ok(())
}

#[test]
fn encodes_anthropic_response_without_metrics_under_strict_policy() -> Result<()> {
    let policy = strict_rebuild();
    let body = json!({
        "role":"assistant","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn",
        "usage":{"input_tokens":3,"output_tokens":1}
    });
    let encoded = switchyard_translation::TranslationEngine::default().translate_response(
        WireFormat::AnthropicMessages,
        WireFormat::AmazonConverse,
        &body,
        &policy,
    )?;
    assert!(encoded.diagnostics.is_empty());
    assert_eq!(
        encoded.body,
        json!({
            "output":{"message":{"role":"assistant","content":[{"text":"hello"}]}},
            "usage":{"inputTokens":3,"outputTokens":1,"totalTokens":4}, "stopReason":"end_turn"
        })
    );
    Ok(())
}

#[test]
fn exact_replay_precedes_embed_and_rebuilding() -> Result<()> {
    let body = response(json!([{"text":"original"}]));
    let policy = TranslationPolicy::default();
    let mut ir = decode_response(&body, &policy)?.response;
    ir.outputs.clear();
    assert_eq!(encode_response(&ir, &policy)?.body, body);
    let policy = TranslationPolicy {
        preservation: PreservationPolicy::Embed,
        ..policy
    };
    assert_eq!(encode_response(&ir, &policy)?.body, body);
    ir.preservation.responses.clear();
    assert!(
        matches!(encode_response(&ir, &policy), Err(TranslationError::LossyConversion(msg)) if msg.contains("preservation envelope"))
    );
    Ok(())
}

#[test]
fn preserves_parallel_calls_and_reports_alternative_outputs() -> Result<()> {
    let policy = strict_rebuild();
    let mut body = response(json!([
        {"toolUse":{"toolUseId":"a","name":"run","input":{"job":1}}},
        {"toolUse":{"toolUseId":"b","name":"run","input":{"job":2}}}
    ]));
    body["stopReason"] = json!("tool_use");
    let mut ir = decode_response(&body, &policy)?.response;
    ir.outputs[0].stop_reason = None;
    assert_eq!(encode_response(&ir, &policy)?.body, body);
    ir.outputs.push(switchyard_translation::ResponseOutput {
        role: Role::Assistant,
        content: vec![ContentBlock::Text {
            text: "Alternative answer".into(),
        }],
        stop_reason: Some(StopReason::EndTurn),
        url_citations: vec![],
    });
    let allowed = encode_response(&ir, &TranslationPolicy::default())?;
    assert_eq!(allowed.body, body);
    assert_eq!(allowed.diagnostics.len(), 1);
    assert!(matches!(
        encode_response(&ir, &policy),
        Err(TranslationError::LossyConversion(_))
    ));
    Ok(())
}

#[test]
fn reconstructs_cache_details_and_handles_missing_usage() -> Result<()> {
    let policy = strict_rebuild();
    let mut body = response(json!([{"text":"ok"}]));
    body["usage"] = json!({"inputTokens":0,"outputTokens":4,"totalTokens":37,
        "cacheReadInputTokens":3,"cacheWriteInputTokens":30,
        "cacheDetails":[{"ttl":"1h","inputTokens":20},{"ttl":"5m","inputTokens":10}]});
    let mut ir = decode_response(&body, &policy)?.response;
    ir.usage.total_tokens = None;
    assert_eq!(encode_response(&ir, &policy)?.body["usage"], body["usage"]);
    ir.usage.input_tokens = None;
    assert!(matches!(
        encode_response(&ir, &policy),
        Err(TranslationError::LossyConversion(_))
    ));
    let allowed = encode_response(&ir, &TranslationPolicy::default())?;
    assert_eq!(allowed.body["usage"], body["usage"]);
    assert_eq!(allowed.diagnostics.len(), 1);
    ir.usage.total_tokens = Some(0);
    assert_eq!(
        encode_response(&ir, &TranslationPolicy::default())?.body["usage"]["totalTokens"],
        0
    );
    Ok(())
}

#[test]
fn encodes_unicode_citations_across_text_blocks_and_preserves_tool_order() -> Result<()> {
    let policy = strict_rebuild();
    let source = json!({"location":{"web":{"url":"https://example.com"}},"title":"A"});
    let other = json!({"location":{"web":{"url":"https://example.org"}},"title":"B"});
    let tool = json!({"toolUse":{"toolUseId":"a","name":"run","input":{}}});
    let mut ir = decode_response(
        &response(json!([
            {"text":"🦀 café"},{"text":" 月!"},tool,{"text":"done."}
        ])),
        &policy,
    )?
    .response;
    let cites = vec![
        UrlCitation {
            start_index: 2,
            end_index: 8,
            url: "https://example.com".into(),
            title: "A".into(),
        },
        UrlCitation {
            start_index: 2,
            end_index: 8,
            url: "https://example.org".into(),
            title: "B".into(),
        },
        UrlCitation {
            start_index: 9,
            end_index: 13,
            url: "https://example.com".into(),
            title: "A".into(),
        },
    ];
    ir.outputs[0].url_citations = cites.clone();
    let encoded = encode_response(&ir, &policy)?;
    assert_eq!(
        encoded.body["output"]["message"]["content"],
        json!([
            {"text":"🦀 "},{"citationsContent":{"content":[{"text":"café"},{"text":" 月"}],"citations":[source,other]}},
            {"text":"!"},tool,{"citationsContent":{"content":[{"text":"done"}],"citations":[source]}},{"text":"."}
        ])
    );
    assert_eq!(
        decode_response(&encoded.body, &policy)?.response.outputs[0].url_citations,
        cites
    );
    ir.outputs[0].url_citations[0].end_index = 100;
    assert!(matches!(
        encode_response(&ir, &policy),
        Err(TranslationError::LossyConversion(_))
    ));
    let allowed = encode_response(&ir, &TranslationPolicy::default())?;
    assert_eq!(allowed.diagnostics.len(), 1);
    Ok(())
}

#[test]
fn foreign_unknown_content_keeps_its_own_text_outside_citation_offsets() -> Result<()> {
    let policy = strict_rebuild();
    let mut ir = decode_response(&response(json!([{"text":"abc"}])), &policy)?.response;
    ir.outputs[0].content.insert(
        0,
        ContentBlock::Unknown {
            provider: WireFormat::OpenAiResponses.into(),
            raw: json!({"futurePart":1}),
        },
    );
    ir.outputs[0].url_citations.push(UrlCitation {
        start_index: 1,
        end_index: 3,
        url: "https://example.com".into(),
        title: "A".into(),
    });
    let allowed = encode_response(&ir, &TranslationPolicy::default())?;
    assert_eq!(allowed.diagnostics.len(), 1);
    let blocks = &allowed.body["output"]["message"]["content"];
    assert_eq!(blocks[0]["text"], r#"{"futurePart":1}"#);
    assert_eq!(blocks[1]["text"], "a");
    assert_eq!(blocks[2]["citationsContent"]["content"][0]["text"], "bc");
    ir.outputs[0].content[0] = ContentBlock::Unknown {
        provider: WireFormat::OpenAiResponses.into(),
        raw: json!({"type":"shell_call"}),
    };
    assert!(matches!(
        encode_response(&ir, &policy),
        Err(TranslationError::UnsupportedTranslation { .. })
    ));
    Ok(())
}
