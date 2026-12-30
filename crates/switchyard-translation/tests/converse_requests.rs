// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Value, json};
use switchyard_translation::codecs::converse::{decode_request, encode_request};
use switchyard_translation::{
    ContentBlock, FileSource, ImageSource, LossyConversionPolicy, MediaSource, PreservationPolicy,
    ProviderExtensions, Result, TranslationEngine, TranslationPolicy, WireFormat,
};

const TARGETS: [WireFormat; 3] = [
    WireFormat::OpenAiChat,
    WireFormat::OpenAiResponses,
    WireFormat::AnthropicMessages,
];

fn normalized() -> TranslationPolicy {
    TranslationPolicy {
        preservation: PreservationPolicy::Disabled,
        ..Default::default()
    }
}

fn strict() -> TranslationPolicy {
    TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..normalized()
    }
}

fn user(content: Value) -> Value {
    json!({"messages":[{"role":"user","content":content}]})
}

fn tool_history(result: Value) -> Value {
    json!({
        "system":[{"text":"Be brief."}],
        "messages":[
            {"role":"user","content":[{"text":"Check the build."}]},
            {"role":"assistant","content":[{"toolUse":{"toolUseId":"call_1","name":"check","input":{"job":1}}}]},
            {"role":"user","content":[{"toolResult":{"toolUseId":"call_1","content":[result]}}]}
        ],
        "toolConfig":{
            "tools":[{"toolSpec":{"name":"check","description":"Check a job",
                "inputSchema":{"json":{"type":"object","properties":{"job":{"type":"integer"}}}}}}],
            "toolChoice":{"tool":{"name":"check"}}
        }
    })
}

#[test]
fn tools_and_explicit_history_translate_in_both_directions() -> Result<()> {
    let engine = TranslationEngine::default();
    let policy = normalized();
    let body = tool_history(json!({"text":"passed"}));
    let mut request = decode_request(&body, &policy)?.request;
    assert!(!request.stream);
    assert!(request.model.is_none());
    request.stream = true;
    request.model = Some("chosen-by-router".into());
    for target in TARGETS {
        let wire = engine.encode_request(target, &request, &policy)?.body;
        assert_eq!(wire["model"], "chosen-by-router");
        let decoded = engine.decode_request(target, &wire, &policy)?.request;
        let rebuilt = encode_request(&decoded, &policy)?.body;
        assert!(rebuilt.get("model").is_none());
        assert!(rebuilt.get("stream").is_none());
        assert_eq!(rebuilt["system"], body["system"], "{target:?}");
        assert_eq!(rebuilt["messages"], body["messages"], "{target:?}");
        assert_eq!(rebuilt["toolConfig"], body["toolConfig"], "{target:?}");
    }

    let report = tool_history(json!({"document":{
        "name":"report","format":"txt","source":{"text":"検査完了"},
        "citations":{"enabled":true},"context":"Quarterly results"
    }}));
    let messages = engine.translate_request(
        WireFormat::AmazonConverse,
        WireFormat::AnthropicMessages,
        &report,
        &policy,
    )?;
    let rebuilt = engine.translate_request(
        WireFormat::AnthropicMessages,
        WireFormat::AmazonConverse,
        &messages.body,
        &policy,
    )?;
    assert_eq!(rebuilt.body["messages"], report["messages"]);

    let mut anthropic = engine
        .encode_request(WireFormat::AnthropicMessages, &request, &policy)?
        .body;
    anthropic["messages"][2]["content"][0]["content"] = json!([]);
    let empty_result = engine.translate_request(
        WireFormat::AnthropicMessages,
        WireFormat::AmazonConverse,
        &anthropic,
        &policy,
    )?;
    assert_eq!(
        empty_result.body["messages"][2]["content"][0]["toolResult"],
        json!({"toolUseId":"call_1","content":[{"text":""}]})
    );

    for pointer in [
        "/toolConfig/tools/0/toolSpec/name",
        "/toolConfig/toolChoice/tool/name",
        "/messages/1/content/0/toolUse/name",
        "/messages/1/content/0/toolUse/toolUseId",
        "/messages/2/content/0/toolResult/toolUseId",
    ] {
        let mut at_limit = body.clone();
        let field = at_limit
            .pointer_mut(pointer)
            .expect("tool field in test fixture");
        *field = json!("a".repeat(64));
        let request = decode_request(&at_limit, &policy)?.request;
        encode_request(&request, &policy)?;

        let field = at_limit
            .pointer_mut(pointer)
            .expect("tool field in test fixture");
        *field = json!("a".repeat(65));
        let request = decode_request(&at_limit, &policy)?.request;
        assert!(
            matches!(
                encode_request(&request, &policy),
                Err(switchyard_translation::TranslationError::InvalidValue { message, .. })
                    if message.contains("64 characters")
            ),
            "{pointer}"
        );
    }
    Ok(())
}

#[test]
fn anthropic_tool_followup_replays_redacted_converse_reasoning() -> Result<()> {
    let engine = TranslationEngine::default();
    let converse = WireFormat::AmazonConverse;
    let anthropic = WireFormat::AnthropicMessages;
    let mut history = tool_history(json!({"text":"passed"}));
    let call = history["messages"][1]["content"][0].clone();
    history["messages"][1]["content"] = json!([
        {"reasoningContent":{"redactedContent":"+/8="}}, call
    ]);
    let reply = engine.translate_response(
        converse,
        anthropic,
        &json!({"output":{"message":history["messages"][1]},"stopReason":"tool_use"}),
        &strict(),
    )?;
    let followup = json!({
        "model":"test","max_tokens":128,
        "tools":[{"name":"check","input_schema":{"type":"object"}}],
        "messages":[
            {"role":"user","content":"Check the build."},
            {"role":"assistant","content":reply.body["content"]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":"passed"}]}
        ]
    });
    let request = engine.translate_request(anthropic, converse, &followup, &strict())?;
    assert_eq!(request.body["messages"], history["messages"]);
    Ok(())
}

#[test]
fn only_valid_json_objects_and_arrays_in_tool_text_change_wire_type() -> Result<()> {
    let policy = normalized();
    for (text, result) in [
        ("  {\"count\":2}", json!({"json":{"count":2}})),
        ("\n[2,3]", json!({"json":[2,3]})),
        ("false", json!({"text":"false"})),
        ("\"ready\"", json!({"text":"\"ready\""})),
        (" {invalid", json!({"text":" {invalid"})),
    ] {
        let request = decode_request(&tool_history(json!({"text":text})), &policy)?.request;
        let rebuilt = encode_request(&request, &policy)?.body;
        assert_eq!(
            rebuilt["messages"][2]["content"][0]["toolResult"]["content"][0],
            result
        );
    }
    Ok(())
}

#[test]
fn json_tool_results_translate_as_text_under_strict_policy() -> Result<()> {
    let engine = TranslationEngine::default();
    let policy = strict();
    let value = json!({"count":2});
    let request = decode_request(&tool_history(json!({"json":value})), &policy)?.request;
    for target in TARGETS {
        let output = engine.encode_request(target, &request, &policy)?;
        assert!(output.diagnostics.is_empty(), "{target:?}");
        let decoded = engine
            .decode_request(target, &output.body, &policy)?
            .request;
        let Some(ContentBlock::ToolResult(result)) =
            decoded.messages.last().and_then(|m| m.content.first())
        else {
            panic!("missing tool result from {target:?}");
        };
        assert_eq!(
            result.content,
            [ContentBlock::Text {
                text: value.to_string()
            }]
        );
    }
    let scalar = decode_request(&tool_history(json!({"json":false})), &policy)?.request;
    assert_eq!(
        encode_request(&scalar, &policy)?.body,
        tool_history(json!({"text":"false"}))
    );
    Ok(())
}

#[test]
fn s3_images_keep_the_raw_source_in_messages_and_tool_results() -> Result<()> {
    let image = json!({"image":{"format":"png","source":{
        "s3Location":{"uri":"s3://example/image","bucketOwner":"111122223333"}
    }}});
    let policy = normalized();
    let request = decode_request(&user(json!([image])), &policy)?.request;
    assert!(matches!(&request.messages[0].content[0],
        ContentBlock::Image { source: ImageSource::Raw(raw) } if raw == &image));
    let chat =
        TranslationEngine::default().encode_request(WireFormat::OpenAiChat, &request, &policy)?;
    assert_eq!(
        chat.body["messages"][0]["content"][0],
        json!({"type":"text","text":image.to_string()})
    );
    assert!(
        chat.diagnostics
            .iter()
            .any(|d| d.code == "lossy_conversion")
    );

    let body = tool_history(image);
    let nested = decode_request(&body, &policy)?.request;
    assert_eq!(encode_request(&nested, &policy)?.body, body);
    Ok(())
}

#[test]
fn prompt_variables_require_explicit_target_support_when_rebuilding() -> Result<()> {
    let variables = json!({"genre":{"text":"pop"}});
    let prompt_only = json!({"promptVariables":variables});
    let mut with_message = user(json!([{"text":"Before 1990."}]));
    with_message["promptVariables"] = variables;
    let default_policy = TranslationPolicy::default();
    let prompt = decode_request(&prompt_only, &default_policy)?.request;
    let conversation = decode_request(&with_message, &default_policy)?.request;
    assert_eq!(encode_request(&prompt, &default_policy)?.body, prompt_only);

    for (request, support) in [(&prompt, None), (&conversation, Some(false))] {
        let mut policy = normalized();
        policy
            .target_capabilities
            .supports_bedrock_prompt_management = support;
        assert!(matches!(encode_request(request, &policy),
            Err(switchyard_translation::TranslationError::LossyConversion(message)) if message.contains("promptVariables")));
    }
    let mut policy = strict();
    policy
        .target_capabilities
        .supports_bedrock_prompt_management = Some(true);
    assert_eq!(encode_request(&conversation, &policy)?.body, with_message);
    let chat = TranslationEngine::default().encode_request(
        WireFormat::OpenAiChat,
        &conversation,
        &policy,
    )?;
    assert!(chat.body.get("promptVariables").is_none());
    assert!(chat.diagnostics.is_empty());
    Ok(())
}

#[test]
fn model_fields_remain_opaque_and_schema_and_sampling_are_portable() -> Result<()> {
    let policy = normalized();
    let schema =
        json!({"type":"object","properties":{"n":{"type":"integer"}},"additionalProperties":false});
    let mut body = user(json!([{"text":"Count."}]));
    body["inferenceConfig"] =
        json!({"maxTokens":100,"temperature":0.5,"topP":0.8,"stopSequences":["END"]});
    body["additionalModelRequestFields"] = json!({"top_k":40});
    body["additionalModelResponseFieldPaths"] = json!(["/stop_sequence"]);
    // An unknown Converse field can have a name also understood by another codec.
    body["user"] = json!({"reference":"example"});
    body["outputConfig"] = json!({"textFormat":{"type":"json_schema","structure":{
        "jsonSchema":{"name":"count","schema":schema.to_string()}
    }}});
    body["outputConfig"]["effort"] = json!("high");
    let decoded = decode_request(&body, &policy)?;
    assert_eq!(decoded.diagnostics.len(), 1);
    let warning = &decoded.diagnostics[0];
    assert_eq!(warning.code, "lossy_conversion");
    assert!(warning.message.contains("additionalModelRequestFields"));
    assert!(matches!(
        decode_request(&body, &strict()),
        Err(switchyard_translation::TranslationError::LossyConversion(message)) if message == warning.message
    ));
    let request = decoded.request;
    assert_eq!(request.sampling.top_k, None);
    assert_eq!(request.sampling.temperature, Some(1.0));
    assert_eq!(request.output.is_schema_enforced, Some(true));
    assert_eq!(encode_request(&request, &policy)?.body, body);
    let output = TranslationEngine::default()
        .encode_request(WireFormat::OpenAiChat, &request, &policy)?
        .body;
    assert_eq!(output["response_format"]["json_schema"]["schema"], schema);
    assert_eq!(output["stop"], json!(["END"]));
    assert_eq!(output["reasoning_effort"], "high");
    assert!(output.get("additionalModelRequestFields").is_none());
    assert!(output.get("user").is_none());
    Ok(())
}

#[test]
fn rebuilding_closes_nested_output_schemas_and_preserves_literal_data() -> Result<()> {
    let mut schema = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "child": {"type": "object", "additionalProperties": true},
            "other": {"type": "object"}
        },
        "default": {"type": "object"},
        "examples": [{"type": "object", "additionalProperties": true}]
    });
    let mut request = user(json!([{"text":"Return an object."}]));
    request["outputConfig"] = json!({"textFormat":{"type":"json_schema","structure":{
        "jsonSchema":{"name":"result","schema":schema.to_string()}
    }}});
    let ir = decode_request(&request, &normalized())?.request;
    let encoded = encode_request(&ir, &normalized())?;
    let [warning] = encoded.diagnostics.as_slice() else {
        panic!("expected one schema diagnostic");
    };
    assert_eq!(warning.code, "lossy_conversion");
    assert!(warning.message.contains("additionalProperties"));
    assert!(matches!(encode_request(&ir, &strict()),
        Err(switchyard_translation::TranslationError::LossyConversion(message)) if message == warning.message));
    schema["properties"]["child"]["additionalProperties"] = json!(false);
    schema["properties"]["other"]["additionalProperties"] = json!(false);
    let wire = &encoded.body["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"];
    assert_eq!(
        serde_json::from_str::<Value>(wire.as_str().unwrap())?,
        schema
    );
    Ok(())
}

#[test]
fn text_document_bytes_are_decoded_only_when_citations_are_enabled() -> Result<()> {
    let replay = TranslationPolicy::default();
    for (enabled, expected) in [
        (None, json!({"bytes":"SGVsbG8="})),
        (Some(false), json!({"bytes":"SGVsbG8="})),
        (Some(true), json!({"text":"Hello"})),
    ] {
        let mut doc = json!({"name":"report","format":"txt","source":{"bytes":"SGVsbG8="}});
        if let Some(enabled) = enabled {
            doc["citations"] = json!({"enabled":enabled});
        }
        let body = user(json!([{"text":"Read the report."}, {"document":doc}]));
        let request = decode_request(&body, &replay)?.request;
        assert_eq!(encode_request(&request, &replay)?.body, body);
        let rebuilt = encode_request(&request, &strict())?;
        assert_eq!(
            rebuilt.body["messages"][0]["content"][1]["document"]["source"],
            expected
        );

        for (bytes, expected_error) in [
            ("!!!", "invalid base64 text document"),
            ("/w==", "text document must be UTF-8"),
        ] {
            doc["source"]["bytes"] = bytes.into();
            let body = user(json!([{"text":"Read the report."}, {"document":doc}]));
            let request = decode_request(&body, &strict())?.request;
            let result = encode_request(&request, &strict());
            if enabled == Some(true) {
                assert!(matches!(
                    result,
                    Err(switchyard_translation::TranslationError::InvalidValue { message, .. })
                        if message == expected_error
                ));
            } else {
                assert_eq!(result?.body, body);
            }
        }
    }
    Ok(())
}

#[test]
fn inline_documents_preserve_citations_and_context() -> Result<()> {
    let engine = TranslationEngine::default();
    for (citations, context) in [
        (None, None),
        (Some(false), None),
        (Some(true), None),
        (None, Some("Quarterly results")),
        (Some(false), Some("")),
        (Some(true), Some("Quarterly results")),
    ] {
        let mut doc = json!({"name":"report","format":"pdf","source":{"bytes":"JVBERg=="}});
        if let Some(enabled) = citations {
            doc["citations"] = json!({"enabled": enabled});
        }
        if let Some(context) = context {
            doc["context"] = context.into();
        }
        let body = user(json!([{"text":"Read the report."}, {"document":doc}]));
        let request = decode_request(&body, &strict())?.request;
        assert_eq!(
            request.messages[0].content[1],
            ContentBlock::File {
                source: FileSource::FileData {
                    data: "data:application/pdf;base64,JVBERg==".into(),
                    filename: Some("report.pdf".into()),
                    citations,
                    context: context.map(str::to_owned),
                    extensions: None,
                }
            }
        );
        assert_eq!(encode_request(&request, &strict())?.body, body);
        let anthropic =
            engine.encode_request(WireFormat::AnthropicMessages, &request, &strict())?;
        let block = &anthropic.body["messages"][0]["content"][1];
        assert_eq!(block.get("citations"), doc.get("citations"));
        assert_eq!(block.get("context"), doc.get("context"));
        let decoded =
            engine.decode_request(WireFormat::AnthropicMessages, &anthropic.body, &strict())?;
        assert_eq!(
            decoded.request.messages[0].content,
            request.messages[0].content
        );

        let losses = usize::from(citations == Some(true)) + usize::from(context.is_some());
        for target in [WireFormat::OpenAiChat, WireFormat::OpenAiResponses] {
            let output = engine.encode_request(target, &request, &normalized())?;
            assert_eq!(output.diagnostics.len(), losses, "{target:?}");
            assert!(
                output
                    .diagnostics
                    .iter()
                    .all(|d| d.code == "lossy_conversion")
            );
            let part = if target == WireFormat::OpenAiChat {
                &output.body["messages"][0]["content"][1]["file"]
            } else {
                &output.body["input"][0]["content"][1]
            };
            assert_eq!(part["file_data"], "data:application/pdf;base64,JVBERg==");
            assert!(part.get("citations").is_none() && part.get("context").is_none());
            let result = engine.encode_request(target, &request, &strict());
            if losses == 0 {
                assert_eq!(result?.body, output.body);
            } else {
                assert!(matches!(
                    result,
                    Err(switchyard_translation::TranslationError::LossyConversion(_))
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn citations_expose_visible_text_alongside_redacted_reasoning() -> Result<()> {
    let body = json!({"messages":[{"role":"assistant","content":[
        {"reasoningContent":{"redactedContent":"c2VjcmV0"}},
        {"citationsContent":{"content":[{"text":"Thirty days."}],"citations":[{
            "location":{"documentPage":{"documentIndex":0,"start":1,"end":1}}
        }]}}
    ]}]});
    let request = decode_request(&body, &TranslationPolicy::default())?.request;
    assert_eq!(
        encode_request(&request, &TranslationPolicy::default())?.body,
        body
    );
    for target in TARGETS {
        let engine = TranslationEngine::default();
        let output = engine.encode_request(target, &request, &normalized())?;
        assert!(!output.diagnostics.is_empty());
        assert!(output.body.to_string().contains("Thirty days."));
        if target == WireFormat::OpenAiChat {
            assert_eq!(output.body["messages"][0]["content"], "Thirty days.");
        } else {
            assert!(output.body.to_string().contains("c2VjcmV0"));
        }
        assert!(engine.encode_request(target, &request, &strict()).is_err());
    }
    Ok(())
}

#[test]
fn parallel_calls_share_one_user_turn_and_keep_their_ids() -> Result<()> {
    let mut body = json!({
        "messages":[{"role":"user","content":"Check jobs."},{"role":"assistant",
            "tool_calls":[{"id":"a","type":"function","function":{"name":"check","arguments":"{}"}},
                          {"id":"b","type":"function","function":{"name":"check","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"b","content":"second"},
            {"role":"tool","tool_call_id":"a","content":"first"}],
        "tools":[{"type":"function","function":{"name":"check","parameters":{"type":"object"}}}],
        "tool_choice":"required"
    });
    let engine = TranslationEngine::default();
    let request = engine
        .decode_request(WireFormat::OpenAiChat, &body, &normalized())?
        .request;
    let output = encode_request(&request, &normalized())?.body;
    assert_eq!(output["messages"].as_array().map(Vec::len), Some(3));
    assert_eq!(
        output["messages"][2],
        json!({"role":"user","content":[
            {"toolResult":{"toolUseId":"b","content":[{"text":"second"}]}},
            {"toolResult":{"toolUseId":"a","content":[{"text":"first"}]}}
        ]})
    );
    assert_eq!(output["toolConfig"]["toolChoice"], json!({"any":{}}));
    for (choice, tools) in [("none", body["tools"].clone()), ("auto", json!([]))] {
        body["tool_choice"] = json!(choice);
        body["tools"] = tools;
        for policy in [normalized(), strict()] {
            let result = engine.translate_request(
                WireFormat::OpenAiChat,
                WireFormat::AmazonConverse,
                &body,
                &policy,
            );
            assert!(
                matches!(result, Err(switchyard_translation::TranslationError::LossyConversion(message)) if message.contains("toolConfig"))
            );
        }
    }
    body["messages"] = json!([{"role":"user","content":"Hello"}]);
    body["tool_choice"] = json!("none");
    let plain = engine.translate_request(
        WireFormat::OpenAiChat,
        WireFormat::AmazonConverse,
        &body,
        &strict(),
    )?;
    assert!(plain.body.get("toolConfig").is_none());

    let mut namespaced = json!({
        "input": "Search for jobs.",
        "tools": [
            {"type": "namespace", "name": "a", "tools": [
                {"type": "function", "name": "b__search", "parameters": {}}
            ]},
            {"type": "namespace", "name": "a__b", "tools": [
                {"type": "function", "name": "search", "parameters": {}}
            ]}
        ]
    });
    let translate = |body: &Value| {
        engine.translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::AmazonConverse,
            body,
            &strict(),
        )
    };
    assert!(matches!(
        translate(&namespaced),
        Err(switchyard_translation::TranslationError::InvalidValue { path, message })
            if path == "$.toolConfig.tools" && message == "duplicate tool name: \"a__b__search\""
    ));
    namespaced["tools"][1]["tools"][0]["name"] = json!("lookup");
    let distinct = translate(&namespaced)?.body;
    let tools = &distinct["toolConfig"]["tools"];
    assert_eq!(tools[0]["toolSpec"]["name"], "a__b__search");
    assert_eq!(tools[1]["toolSpec"]["name"], "a__b__lookup");
    Ok(())
}

#[test]
fn guardrails_require_explicit_target_support_when_rebuilding() -> Result<()> {
    let guarded_text =
        json!({"guardContent":{"text":{"text":"Reference","qualifiers":["grounding_source"]}}});
    let guarded_image =
        json!({"guardContent":{"image":{"format":"png","source":{"bytes":"YQ=="}}}});
    let mut config_only = user(json!([{"text":"Check this."}]));
    config_only["guardrailConfig"] =
        json!({"guardrailIdentifier":"example","guardrailVersion":"1"});
    let policy = normalized();
    for body in [
        config_only,
        json!({"system":[{"text":"first"},guarded_text],"messages":[{"role":"user","content":[{"text":"Check this."}]}]}),
        user(json!([guarded_image])),
    ] {
        let request = decode_request(&body, &policy)?.request;
        assert!(matches!(encode_request(&request, &policy),
            Err(switchyard_translation::TranslationError::LossyConversion(message)) if message.contains("Bedrock Guardrails")));
    }

    let body = user(json!([guarded_image]));
    let mut replay = TranslationPolicy::default();
    replay.target_capabilities.supports_bedrock_guardrails = Some(false);
    let request = decode_request(&body, &replay)?.request;
    assert_eq!(encode_request(&request, &replay)?.body, body);
    let mut policy = strict();
    policy.target_capabilities.supports_bedrock_guardrails = Some(false);
    assert!(
        matches!(TranslationEngine::default().encode_request(WireFormat::OpenAiChat, &request, &policy),
        Err(switchyard_translation::TranslationError::LossyConversion(message)) if message.contains("Bedrock Guardrails"))
    );
    policy.target_capabilities.supports_bedrock_guardrails = Some(true);
    assert_eq!(encode_request(&request, &policy)?.body, body);
    Ok(())
}

#[test]
fn guardrail_field_names_in_tool_payloads_are_ordinary_data() -> Result<()> {
    let mut body = tool_history(json!({"json":{"guardContent":"sample output"}}));
    body["messages"][1]["content"][0]["toolUse"]["input"] =
        json!({"guardrailConfig":"sample input"});
    let request = decode_request(&body, &strict())?.request;
    assert_eq!(encode_request(&request, &strict())?.body, body);
    Ok(())
}

#[test]
fn inline_audio_and_video_map_to_media_blocks() -> Result<()> {
    let body = user(json!([
        {"audio":{"format":"wav","source":{"bytes":"YQ=="}}},
        {"video":{"format":"webm","source":{"bytes":"Yg=="}}},
        {"audio":{"format":"mp3","source":{"bytes":"YQ=="}}},
        {"audio":{"format":"mka","source":{"bytes":"YQ=="}}}
    ]));
    let request = decode_request(&body, &normalized())?.request;
    assert!(matches!(
        &request.messages[0].content[0],
        ContentBlock::Audio {
            source: MediaSource::Base64 { .. }
        }
    ));
    assert!(matches!(
        &request.messages[0].content[1],
        ContentBlock::Video { .. }
    ));
    for block in &request.messages[0].content[2..] {
        assert!(matches!(
            block,
            ContentBlock::Audio {
                source: MediaSource::Raw(_)
            }
        ));
    }
    assert_eq!(encode_request(&request, &normalized())?.body, body);
    Ok(())
}

#[test]
fn rebuilding_with_embedded_preservation_returns_an_error() -> Result<()> {
    let body = json!({"model":"route","messages":[{"role":"user","content":"Hi."}]});
    let request = TranslationEngine::default()
        .decode_request(WireFormat::OpenAiChat, &body, &TranslationPolicy::default())?
        .request;
    for mut policy in [normalized(), strict()] {
        policy.preservation = PreservationPolicy::Embed;
        assert!(matches!(
            encode_request(&request, &policy),
            Err(switchyard_translation::TranslationError::LossyConversion(message))
                if message.contains("preservation envelope")
        ));
    }
    Ok(())
}

#[test]
fn foreign_unknown_message_blocks_encode_as_converse_text() -> Result<()> {
    let engine = TranslationEngine::default();
    for role in ["user", "assistant"] {
        let input = json!({"input":[{"role":role,"content":[{"type":"future_part"}]}]});
        let request = engine
            .decode_request(WireFormat::OpenAiResponses, &input, &normalized())?
            .request;
        let output = encode_request(&request, &normalized())?;
        assert_eq!(
            output.body["messages"],
            json!([{"role":role,"content":[{"text":r#"{"type":"future_part"}"#}]}])
        );
        assert_eq!(output.diagnostics.len(), 1);
        assert_eq!(output.diagnostics[0].code, "lossy_conversion");
        assert!(matches!(
            encode_request(&request, &strict()),
            Err(switchyard_translation::TranslationError::LossyConversion(_))
        ));
    }
    Ok(())
}

#[test]
fn converse_unknown_blocks_follow_each_destinations_message_policy() -> Result<()> {
    let engine = TranslationEngine::default();
    for (role, raw) in [
        (
            "assistant",
            json!({"reasoningContent":{"redactedContent":"YWJj"}}),
        ),
        ("user", json!({"futurePart":{"value":1}})),
    ] {
        let body = json!({"messages":[{"role":role,"content":[raw]}]});
        let request = decode_request(&body, &strict())?.request;
        assert_eq!(encode_request(&request, &strict())?.body, body);
        for target in TARGETS {
            let output = engine.encode_request(target, &request, &normalized())?;
            assert_eq!(output.diagnostics.len(), 1, "{target:?}");
            assert_eq!(output.diagnostics[0].code, "lossy_conversion");
            let decoded = engine
                .decode_request(target, &output.body, &normalized())?
                .request;
            assert_eq!(decoded.messages.len(), 1);
            assert_eq!(decoded.messages[0].role, request.messages[0].role);
            assert_eq!(
                decoded.messages[0].content,
                [ContentBlock::Text {
                    text: if target == WireFormat::OpenAiChat && role == "assistant" {
                        String::new()
                    } else {
                        raw.to_string()
                    }
                }],
                "{target:?}"
            );
            assert!(matches!(
                engine.encode_request(target, &request, &strict()),
                Err(switchyard_translation::TranslationError::LossyConversion(_))
            ));
        }
    }
    Ok(())
}

#[test]
fn unknown_converse_tool_result_parts_round_trip_and_translate_as_text() -> Result<()> {
    let engine = TranslationEngine::default();
    let raw = json!({"futureResult": "done"});
    let body = tool_history(raw.clone());
    let request = decode_request(&body, &strict())?.request;
    assert_eq!(encode_request(&request, &strict())?.body, body);
    let responses = engine.encode_request(WireFormat::OpenAiResponses, &request, &normalized())?;
    let input = responses.body["input"].as_array().expect("Responses input");
    let result = input
        .iter()
        .find(|item| item["type"] == "function_call_output")
        .expect("function call output");
    assert_eq!(
        result["output"],
        json!([{"type":"input_text","text":raw.to_string()}])
    );
    assert_eq!(responses.diagnostics.len(), 1);
    assert_eq!(responses.diagnostics[0].code, "lossy_conversion");
    Ok(())
}

#[test]
fn unknown_tool_choices_pass_through_all_request_encoders() -> Result<()> {
    use switchyard_translation::ToolChoice;

    let engine = TranslationEngine::default();
    let policy = strict();
    let mut body = tool_history(json!({"text":"passed"}));
    let choice = json!({"futureChoice":{"names":["check"]}});
    body["toolConfig"]["toolChoice"] = choice.clone();
    let request = decode_request(&body, &policy)?.request;
    assert_eq!(request.tool_choice, Some(ToolChoice::Raw(choice.clone())));
    assert_eq!(encode_request(&request, &policy)?.body, body);
    for target in TARGETS {
        let encoded = engine.encode_request(target, &request, &policy)?;
        assert_eq!(encoded.body["tool_choice"], choice);
    }
    Ok(())
}

#[test]
fn s3_document_urls_keep_the_owner_only_in_converse() -> Result<()> {
    let engine = TranslationEngine::default();
    let uri = "s3://example-bucket/object";
    let body = user(json!([{"text":"Read this."},{"document":{
        "name":"Quarterly Report","format":"csv","context":"Q3",
        "source":{"s3Location":{"uri":uri,"bucketOwner":"123456789012"}}
    }}]));
    let mut request = decode_request(&body, &strict())?.request;
    assert_eq!(
        request.messages[0].content[1],
        ContentBlock::File {
            source: FileSource::FileUrl {
                url: uri.into(),
                filename: Some("Quarterly Report.csv".into()),
                citations: None,
                context: Some("Q3".into()),
                extensions: Some(ProviderExtensions {
                    fields: Map::from_iter([(
                        "amazon_converse".into(),
                        json!({"bucket_owner":"123456789012"}),
                    )]),
                }),
            }
        }
    );
    assert_eq!(encode_request(&request, &strict())?.body, body);
    for target in TARGETS {
        let output = engine.encode_request(target, &request, &normalized())?;
        let (part, kind) = if target == WireFormat::OpenAiResponses {
            (&output.body["input"][0]["content"][1], "input_text")
        } else {
            (&output.body["messages"][0]["content"][1], "text")
        };
        let text = format!("Filename: Quarterly Report.csv\nContext: Q3\nURL: {uri}");
        assert_eq!(part, &json!({"type":kind,"text":text}));
        assert_eq!(output.diagnostics.len(), 2);
        assert!(
            output
                .diagnostics
                .iter()
                .any(|d| d.message.contains("bucket owner"))
        );
        assert!(engine.encode_request(target, &request, &strict()).is_err());
    }
    if let ContentBlock::File {
        source: FileSource::FileUrl { citations, .. },
    } = &mut request.messages[0].content[1]
    {
        *citations = Some(true);
    }
    let output = encode_request(&request, &normalized())?;
    assert_eq!(output.body, body);
    assert_eq!(output.diagnostics.len(), 1);
    assert!(encode_request(&request, &strict()).is_err());

    if let ContentBlock::File {
        source:
            FileSource::FileUrl {
                filename,
                citations,
                ..
            },
    } = &mut request.messages[0].content[1]
    {
        *filename = Some("Slides.pptx".into());
        *citations = None;
    }
    let output = encode_request(&request, &normalized())?;
    assert_eq!(
        output.body["messages"][0]["content"][1],
        json!({"text":format!("Filename: Slides.pptx\nContext: Q3\nURL: {uri}")})
    );
    assert_eq!(output.diagnostics.len(), 1);
    assert!(encode_request(&request, &strict()).is_err());

    let body = user(json!([{"text":"Read this."},{"document":{
        "name":"Report","source":{"s3Location":{"uri":"s3://example-bucket/data.pdf"}}
    }}]));
    let request = decode_request(&body, &strict())?.request;
    let output = encode_request(&request, &strict())?;
    let doc = &output.body["messages"][0]["content"][1]["document"];
    assert_eq!(doc["name"], "Report");
    assert_eq!(doc["format"], "pdf");
    assert_eq!(
        doc["source"],
        body["messages"][0]["content"][1]["document"]["source"]
    );
    Ok(())
}
