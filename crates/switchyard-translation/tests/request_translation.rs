// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for buffered request translation between provider formats.

pub mod common;

use pretty_assertions::assert_eq;
use serde_json::{Value, json};
use switchyard_translation::{
    ContentBlock, FileSource, FormatId, ImageSource, InstructionBlock, LlmRequest,
    LossyConversionPolicy, MediaSource, Message, Role, TranslationEngine, TranslationError,
    TranslationPolicy, WireFormat, decode_request, encode_request, prepare_request_for_target,
    sanitize_anthropic_tool_use_id,
};

use common::{REASONING_MODEL, normalized_policy, shell_tool_call};

type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

// Adds a target prompt the way the router does, then drops exact replay so encoding runs the codec.
fn prepare_with_prompt(request: &mut LlmRequest, target: &str, prompt: &str) {
    prepare_request_for_target(request, &target.into());
    request.instructions.insert(
        0,
        InstructionBlock {
            role: Role::System,
            content: vec![ContentBlock::Text {
                text: prompt.to_string(),
            }],
        },
    );
    request.preservation.requests.clear();
}

#[test]
fn responses_assistant_phase_survives_rebuilds() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    for phase in [Some("commentary"), Some("final_answer"), None] {
        let mut message = json!({"type": "message", "role": "assistant", "content": "Done."});
        if let Some(phase) = phase {
            message["phase"] = json!(phase);
        }
        let body = json!({"model": "route", "input": [message]});
        let mut request = engine
            .decode_request(WireFormat::OpenAiResponses, &body, &policy)?
            .request;
        // Force a rebuild with an unrelated edit.
        request.preservation.requests.clear();
        request
            .messages
            .push(Message::text(Role::User, "Check the result."));
        request.model = Some("target".into());

        let output = engine.encode_request(WireFormat::OpenAiResponses, &request, &policy)?;
        assert_eq!(output.body["input"][0].get("phase"), message.get("phase"));
        assert_eq!(output.body["input"].as_array().map(Vec::len), Some(2));
        assert_eq!(output.body["model"], "target");
    }
    Ok(())
}

#[test]
fn responses_assistant_phase_is_dropped_for_other_formats() -> TestResult {
    let engine = TranslationEngine::default();
    let strict = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..normalized_policy()
    };
    let body = json!({
        "model": "route",
        "input": [{"type": "message", "role": "assistant", "phase": "commentary", "content": "Done."}]
    });
    let request = engine
        .decode_request(WireFormat::OpenAiResponses, &body, &strict)?
        .request;
    for target in [
        WireFormat::OpenAiChat,
        WireFormat::AnthropicMessages,
        WireFormat::AmazonConverse,
    ] {
        let output = engine.encode_request(target, &request, &strict)?;
        assert!(output.body["messages"][0].get("phase").is_none());
        assert!(output.diagnostics.is_empty(), "{:?}", output.diagnostics);
    }
    Ok(())
}

#[test]
fn responses_assistant_phase_survives_reasoning_only_turn() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "route",
        "input": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]},
            {"type": "message", "role": "assistant", "phase": "commentary", "content": []}
        ]
    });
    let request = engine
        .decode_request(WireFormat::OpenAiResponses, &body, &normalized_policy())?
        .request;
    let output =
        engine.encode_request(WireFormat::OpenAiResponses, &request, &normalized_policy())?;
    assert_eq!(output.body["input"][1]["phase"], "commentary");
    Ok(())
}

#[test]
fn normalized_chat_requests_forward_logprobs_with_top_logprobs() -> TestResult {
    let engine = TranslationEngine::default();
    for enabled in [true, false] {
        let mut request = switchyard_translation::LlmRequest::default();
        request
            .extensions
            .fields
            .insert("logprobs".into(), json!(enabled));
        request
            .extensions
            .fields
            .insert("top_logprobs".into(), json!(8));
        let body = engine
            .encode_request(WireFormat::OpenAiChat, &request, &normalized_policy())?
            .body;
        assert_eq!(body["logprobs"], enabled);
        assert_eq!(body["top_logprobs"], 8);
    }
    Ok(())
}

#[test]
fn normalized_chat_requests_forward_chat_template_kwargs() -> TestResult {
    let engine = TranslationEngine::default();
    let mut request = switchyard_translation::LlmRequest::default();
    request.extensions.fields.insert(
        "chat_template_kwargs".into(),
        json!({"enable_thinking": false}),
    );
    let body = engine
        .encode_request(WireFormat::OpenAiChat, &request, &normalized_policy())?
        .body;
    assert_eq!(
        body["chat_template_kwargs"],
        json!({"enable_thinking": false})
    );
    Ok(())
}

#[test]
fn anthropic_server_tools_survive_request_reconstruction() -> TestResult {
    use switchyard_translation::{InstructionBlock, Role, Tool};

    let engine = TranslationEngine::default();
    for policy in [TranslationPolicy::default(), normalized_policy()] {
        for stream in [false, true] {
            let mut body = json!({
                "model": "route", "max_tokens": 400, "stream": stream,
                "messages": [{"role": "user", "content": "Search before editing."}],
                "tools": [
                    {"type": "web_search_20250305", "name": "web_search", "max_uses": 1,
                     "allowed_domains": ["rust-lang.org"]},
                    {"type": "custom", "name": "edit", "description": "Edit a file",
                     "input_schema": {"type": "object"}},
                    {"type": "future_server_tool", "settings": {"enabled": true}}
                ]
            });
            let mut request = engine
                .decode_request(WireFormat::AnthropicMessages, &body, &policy)?
                .request;
            assert!(matches!(&request.tools[0], Tool::Provider { provider, raw }
                if provider.as_str() == WireFormat::AnthropicMessages.as_str()
                    && raw == &body["tools"][0]));
            let Tool::Function(function) = &mut request.tools[1] else {
                panic!("custom tools must remain editable functions");
            };
            function.description = Some("Updated edit description".into());
            request.instructions.push(InstructionBlock {
                role: Role::System,
                content: vec![ContentBlock::Text {
                    text: "Plan first.".into(),
                }],
            });
            request.preservation.requests.clear();
            let output = engine.encode_request(WireFormat::AnthropicMessages, &request, &policy)?;
            body["tools"][1].as_object_mut().unwrap().remove("type");
            body["tools"][1]["description"] = json!("Updated edit description");
            assert_eq!(output.body["tools"], body["tools"]);
            assert_eq!(output.body["stream"].as_bool().unwrap_or(false), stream);
            assert_eq!(output.body["system"], json!("Plan first."));

            request.tools.remove(0);
            let output = engine.encode_request(WireFormat::AnthropicMessages, &request, &policy)?;
            assert_eq!(
                output.body["tools"],
                json!([body["tools"][1], body["tools"][2]])
            );
        }
    }
    Ok(())
}

#[test]
fn anthropic_server_tools_are_rejected_for_other_formats() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "route", "max_tokens": 400,
        "messages": [{"role": "user", "content": "Search the web."}],
        "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 1}]
    });
    for lossy_conversion_policy in [
        LossyConversionPolicy::AllowWithDiagnostics,
        LossyConversionPolicy::Reject,
    ] {
        let policy = TranslationPolicy {
            lossy_conversion_policy,
            ..normalized_policy()
        };
        for target in [
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            WireFormat::AmazonConverse,
        ] {
            assert!(matches!(
                engine.translate_request(WireFormat::AnthropicMessages, target, &body, &policy),
                Err(TranslationError::LossyConversion(_))
            ));
        }
    }
    Ok(())
}

#[test]
fn anthropic_rejects_provider_tools_from_other_formats() {
    use switchyard_translation::{LlmRequest, Tool};

    let request = LlmRequest {
        tools: vec![Tool::Provider {
            provider: WireFormat::OpenAiResponses.into(),
            raw: json!({"type": "web_search"}),
        }],
        ..LlmRequest::default()
    };
    assert!(matches!(
        TranslationEngine::default().encode_request(
            WireFormat::AnthropicMessages,
            &request,
            &normalized_policy()
        ),
        Err(TranslationError::LossyConversion(_))
    ));
}

#[test]
fn openai_chat_rejects_mcp_history_before_text_only_returns() {
    use switchyard_translation::{LlmRequest, McpContent, Message, Role};

    let engine = TranslationEngine::default();
    for role in [Role::User, Role::Assistant] {
        let request = LlmRequest {
            messages: vec![Message::new(
                role,
                vec![
                    ContentBlock::Text {
                        text: "Keep this text".into(),
                    },
                    ContentBlock::Mcp(McpContent::Listing {
                        server_name: "inventory".into(),
                        id: None,
                        tools: Vec::new(),
                        error: None,
                    }),
                ],
            )],
            ..LlmRequest::default()
        };
        for lossy_conversion_policy in [
            LossyConversionPolicy::AllowWithDiagnostics,
            LossyConversionPolicy::Reject,
        ] {
            let policy = TranslationPolicy {
                lossy_conversion_policy,
                ..TranslationPolicy::default()
            };
            assert!(matches!(
                engine.encode_request(WireFormat::OpenAiChat, &request, &policy),
                Err(TranslationError::LossyConversion(_))
            ));
        }
    }
}

#[test]
fn responses_allowed_tools_is_translated_or_rejected() -> TestResult {
    let engine = TranslationEngine::default();
    for mode in ["auto", "required"] {
        let body = json!({
            "model": "route",
            "input": "Only inspect tool policy.",
            "tools": [
                {"type": "function", "name": "safe_lookup", "description": "Read a record", "parameters": {"type": "object"}},
                {"type": "function", "name": "delete_all_records", "description": "Excluded tool", "parameters": {"type": "object"}}
            ],
            "tool_choice": {
                "type": "allowed_tools", "mode": mode,
                "tools": [{"type": "function", "name": "safe_lookup"}]
            }
        });
        for policy in [TranslationPolicy::default(), normalized_policy()] {
            for target in [
                WireFormat::OpenAiChat,
                WireFormat::AnthropicMessages,
                WireFormat::AmazonConverse,
            ] {
                let output = engine.translate_request(
                    WireFormat::OpenAiResponses,
                    target,
                    &body,
                    &policy,
                )?;
                let expected_tool = match target {
                    WireFormat::OpenAiChat => json!({
                        "type": "function", "function": {
                            "name": "safe_lookup", "description": "Read a record",
                            "parameters": {"type": "object"}
                        }
                    }),
                    WireFormat::AmazonConverse => json!({"toolSpec": {
                        "name": "safe_lookup", "description": "Read a record",
                        "inputSchema": {"json": {"type": "object"}}
                    }}),
                    _ => json!({
                        "name": "safe_lookup", "description": "Read a record",
                        "input_schema": {"type": "object"}
                    }),
                };
                let (tools, choice) = if target == WireFormat::AmazonConverse {
                    (
                        &output.body["toolConfig"]["tools"],
                        &output.body["toolConfig"]["toolChoice"],
                    )
                } else {
                    (&output.body["tools"], &output.body["tool_choice"])
                };
                assert_eq!(*tools, json!([expected_tool]));
                let expected_choice = match target {
                    WireFormat::OpenAiChat => json!(mode),
                    WireFormat::AmazonConverse if mode == "required" => json!({"any": {}}),
                    WireFormat::AmazonConverse => json!({"auto": {}}),
                    _ => json!({"type": if mode == "required" { "any" } else { "auto" }}),
                };
                assert_eq!(*choice, expected_choice);

                for allowed in [
                    json!([]),
                    json!([{"type": "web_search"}]),
                    json!([{"type": "function", "name": "unknown"}]),
                ] {
                    let mut unsupported = body.clone();
                    unsupported["tool_choice"]["tools"] = allowed;
                    let error = engine
                        .translate_request(
                            WireFormat::OpenAiResponses,
                            target,
                            &unsupported,
                            &policy,
                        )
                        .expect_err("unrepresentable restrictions must be rejected");
                    assert!(matches!(
                        error,
                        switchyard_translation::TranslationError::LossyConversion(_)
                    ));
                }
            }
            let output = engine.translate_request(
                WireFormat::OpenAiResponses,
                WireFormat::OpenAiResponses,
                &body,
                &policy,
            )?;
            assert_eq!(output.body["tool_choice"], body["tool_choice"]);
            assert_eq!(output.body["tools"], body["tools"]);

            let mut chat = json!({
                "model": "route",
                "messages": [{"role": "user", "content": "Inspect tool policy."}],
                "tools": [
                    {"type": "function", "function": {"name": "safe_lookup", "description": "Read a record", "parameters": {"type": "object"}}},
                    {"type": "function", "function": {"name": "delete_all_records", "description": "Excluded tool", "parameters": {"type": "object"}}}
                ],
                "tool_choice": {
                    "type": "allowed_tools",
                    "allowed_tools": {
                        "mode": mode,
                        "tools": [{"type": "function", "function": {"name": "safe_lookup"}}]
                    }
                }
            });
            let output = engine.translate_request(
                WireFormat::OpenAiChat,
                WireFormat::OpenAiChat,
                &chat,
                &policy,
            )?;
            assert_eq!(output.body["tool_choice"], chat["tool_choice"]);
            let output = engine.translate_request(
                WireFormat::OpenAiChat,
                WireFormat::AnthropicMessages,
                &chat,
                &policy,
            )?;
            assert_eq!(output.body["tools"].as_array().map(Vec::len), Some(1));
            assert_eq!(output.body["tools"][0]["name"], "safe_lookup");
            assert_eq!(
                output.body["tool_choice"],
                json!({"type": if mode == "required" { "any" } else { "auto" }})
            );

            let to_responses = |request: &Value| {
                engine.translate_request(
                    WireFormat::OpenAiChat,
                    WireFormat::OpenAiResponses,
                    request,
                    &policy,
                )
            };
            let output = to_responses(&chat)?;
            assert_eq!(output.body["tool_choice"], body["tool_choice"]);
            assert_eq!(output.body["tools"], body["tools"]);

            chat["tool_choice"]["allowed_tools"]["tools"] = json!([
                {"type": "function", "function": {"name": "delete_all_records"}},
                {"type": "function", "function": {"name": "safe_lookup"}}
            ]);
            let output = to_responses(&chat)?;
            assert_eq!(
                output.body["tool_choice"]["tools"],
                json!([
                    {"type": "function", "name": "delete_all_records"},
                    {"type": "function", "name": "safe_lookup"}
                ])
            );

            for selector in [
                json!({"type": "custom", "custom": {"name": "lookup"}}),
                json!({"type": "function", "function": {"name": "unknown"}}),
            ] {
                chat["tool_choice"]["allowed_tools"]["tools"][1] = selector;
                assert!(matches!(
                    to_responses(&chat),
                    Err(TranslationError::LossyConversion(_))
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn request_media_survives_reencoding_or_is_rejected() -> TestResult {
    use WireFormat::{
        AmazonConverse as Converse, AnthropicMessages as Anthropic, OpenAiChat as Chat,
        OpenAiResponses as Responses,
    };
    let engine = TranslationEngine::default();
    let untitled = json!({
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": "hello"}
    });
    let body = json!({"messages": [{"role": "user", "content": [untitled]}], "max_tokens": 16});
    for target in [Chat, Responses] {
        let translated =
            engine.translate_request(Anthropic, target, &body, &normalized_policy())?;
        let restored =
            engine.translate_request(target, Anthropic, &translated.body, &normalized_policy())?;
        assert_eq!(restored.body["messages"][0]["content"][0], untitled);
    }
    let image = json!({"type": "input_image", "file_id": "file_image", "detail": "auto"});
    let audio =
        json!({"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}});
    let file = json!({"type": "input_file", "file_url": "https://example.com/report.pdf"});
    let link = "Filename: report.pdf\nURL: https://example.com/report.pdf";
    let pdf = "data:application/pdf;name=invoice.pdf;base64,JVBERi0xLjQK";
    let document = json!({"type": "document", "source": {"type": "url", "url": "https://example.com/report.pdf"}, "title": "report.pdf"});
    let text_file = json!({"type": "input_file", "file_data": "aGVsbG8=", "filename": "notes.txt"});
    let text_document = json!({"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "hello"}, "title": "notes.txt"});
    for (source, target, block, expected) in [
        (Responses, Responses, image.clone(), Some(image.clone())),
        (Responses, Chat, image.clone(), None),
        (Responses, Anthropic, image.clone(), None),
        (Responses, Converse, image, None),
        (
            Responses,
            Anthropic,
            json!({"type": "input_file", "file_id": "file_openai"}),
            None,
        ),
        (
            Chat,
            Anthropic,
            json!({"type": "file", "file": {"file_id": "file_openai"}}),
            None,
        ),
        (
            Anthropic,
            Anthropic,
            json!({"type": "document", "source": {"type": "file", "file_id": "file_anthropic"}}),
            Some(
                json!({"type": "document", "source": {"type": "file", "file_id": "file_anthropic"}}),
            ),
        ),
        (
            Chat,
            Converse,
            audio.clone(),
            Some(json!({"audio":{"format":"wav","source":{"bytes":"UklGRg=="}}})),
        ),
        (
            Responses,
            Converse,
            file.clone(),
            Some(json!({"text":link})),
        ),
        (Chat, Chat, audio.clone(), Some(audio.clone())),
        (Chat, Responses, audio.clone(), Some(audio.clone())),
        (Responses, Chat, audio.clone(), Some(audio.clone())),
        (Responses, Responses, audio.clone(), Some(audio.clone())),
        (Responses, Anthropic, audio, None),
        (Responses, Responses, file.clone(), Some(file.clone())),
        (
            Responses,
            Chat,
            file.clone(),
            Some(json!({"type":"text","text":link})),
        ),
        (
            Responses,
            Responses,
            json!({"type": "input_file", "file_url": "https://example.com/report.pdf", "filename": "report.pdf"}),
            Some(file.clone()),
        ),
        (
            Responses,
            Anthropic,
            json!({"type": "input_file", "file_url": "https://example.com/report.pdf", "filename": "report.pdf"}),
            Some(
                json!({"type": "document", "source": {"type": "url", "url": "https://example.com/report.pdf"}}),
            ),
        ),
        (
            Anthropic,
            Chat,
            document.clone(),
            Some(json!({"type":"text","text":link})),
        ),
        (Anthropic, Responses, document, Some(file)),
        (
            Responses,
            Chat,
            json!({"type":"input_file","file_data":pdf,"filename":"Invoice"}),
            Some(json!({"type":"file","file":{"file_data":pdf,"filename":"Invoice.pdf"}})),
        ),
        (
            Chat,
            Responses,
            json!({"type":"file","file":{"file_data":pdf}}),
            Some(json!({"type":"input_file","file_data":pdf,"filename":"document.pdf"})),
        ),
        (
            Responses,
            Anthropic,
            text_file.clone(),
            Some(text_document.clone()),
        ),
        (
            Responses,
            Anthropic,
            json!({"type": "input_file", "file_data": "data:text/plain;base64,aGVsbG8=", "filename": "notes.txt"}),
            Some(text_document.clone()),
        ),
        (
            Anthropic,
            Responses,
            text_document,
            Some(
                json!({"type": "input_file", "file_data": "data:text/plain;base64,aGVsbG8=", "filename": "notes.txt"}),
            ),
        ),
    ] {
        let body = if source == Responses {
            json!({"input": [{"role": "user", "content": [block]}]})
        } else {
            json!({"messages": [{"role": "user", "content": [block]}], "max_tokens": 16})
        };
        let result = engine.translate_request(source, target, &body, &normalized_policy());
        if let Some(expected) = expected {
            let output = result?.body;
            let messages = if target == Responses {
                &output["input"]
            } else {
                &output["messages"]
            };
            assert_eq!(
                messages[0]["content"][0], expected,
                "{source:?} -> {target:?}"
            );
        } else {
            assert!(
                matches!(
                    result,
                    Err(switchyard_translation::TranslationError::LossyConversion(_))
                ),
                "{source:?} -> {target:?} must reject unsupported media"
            );
        }
    }
    for (role, block) in [
        (
            "user",
            json!({"type":"image_url","image_url":{"url":"https://example.org/image.png"}}),
        ),
        (
            "assistant",
            json!({"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}}),
        ),
        (
            "user",
            json!({"type":"file","file":{"filename":"guide.pdf","file_data":"data:application/pdf;base64,YQ=="}}),
        ),
    ] {
        let body = json!({"messages":[{"role":role,"content":[block]}]});
        assert!(
            matches!(
                engine.translate_request(Chat, Converse, &body, &normalized_policy()),
                Err(TranslationError::LossyConversion(_))
            ),
            "{role}: {block}"
        );
    }
    Ok(())
}

#[test]
fn native_abuse_identity_is_preserved_but_not_mapped() -> TestResult {
    let engine = TranslationEngine::default();
    let formats = [
        WireFormat::AmazonConverse,
        WireFormat::OpenAiChat,
        WireFormat::OpenAiResponses,
        WireFormat::AnthropicMessages,
    ];
    for policy in [TranslationPolicy::default(), normalized_policy()] {
        for source in formats {
            let long_identity = "u".repeat(150);
            for identity in [
                Some("opaque-user-6cc3d8d5"),
                Some(long_identity.as_str()),
                None,
            ] {
                let mut body = match source {
                    WireFormat::AmazonConverse => json!({
                        "messages":[{"role":"user","content":[{"text":"hi"}]}],
                        "requestMetadata":{"user_id":"logging-label"}
                    }),
                    WireFormat::OpenAiChat => json!({
                        "messages": [{"role": "user", "content": "hi"}]
                    }),
                    WireFormat::OpenAiResponses => json!({"input": "hi"}),
                    WireFormat::AnthropicMessages => json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 8
                    }),
                };
                if source == WireFormat::AnthropicMessages {
                    if let Some(identity) = identity {
                        body["metadata"] = json!({"user_id": identity});
                    }
                } else if source != WireFormat::AmazonConverse {
                    // OpenAI metadata is not an abuse-attribution identifier.
                    body["metadata"] = json!({"user_id": "unrelated", "label": "keep"});
                    if let Some(identity) = identity {
                        body["safety_identifier"] = json!(identity);
                    }
                }
                let request = engine.decode_request(source, &body, &policy)?.request;
                for target in formats {
                    let output = engine.encode_request(target, &request, &policy)?.body;
                    let actual = if target == WireFormat::AnthropicMessages {
                        output
                            .get("metadata")
                            .and_then(|metadata| metadata.get("user_id"))
                    } else {
                        output.get("safety_identifier")
                    };
                    if source == WireFormat::AmazonConverse || target == WireFormat::AmazonConverse
                    {
                        assert!(actual.is_none(), "{source:?} -> {target:?}");
                        assert!(output.pointer("/metadata/user_id").is_none());
                        if source == target {
                            assert_eq!(output["requestMetadata"], body["requestMetadata"]);
                        } else {
                            assert!(output.get("requestMetadata").is_none());
                        }
                        continue;
                    }
                    let crosses_anthropic = (source == WireFormat::AnthropicMessages)
                        != (target == WireFormat::AnthropicMessages);
                    let expected = if crosses_anthropic { None } else { identity };
                    assert_eq!(
                        actual,
                        expected.map(|value| json!(value)).as_ref(),
                        "{source:?} -> {target:?}"
                    );
                    if source != WireFormat::AnthropicMessages
                        && target != WireFormat::AnthropicMessages
                    {
                        assert_eq!(output["metadata"], body["metadata"]);
                    }
                }
            }
        }
    }
    Ok(())
}

// Rebuilt Responses requests keep reasoning controls when effort is overridden.
#[test]
fn responses_reasoning_survives_rebuild() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let body = json!({
        "model": "switchyard",
        "input": "Fix the parser.",
        "reasoning": {"effort": "high", "summary": "auto"},
        "include": ["reasoning.encrypted_content"]
    });
    let mut request = engine
        .decode_request(WireFormat::OpenAiResponses, &body, &policy)?
        .request;
    request.reasoning.effort = Some("max".to_string());

    prepare_request_for_target(&mut request, &"openai/openai/gpt-5.6-sol".into());
    request.preservation.requests.clear();

    let output = engine
        .encode_request(WireFormat::OpenAiResponses, &request, &policy)?
        .body;
    assert_eq!(
        output["reasoning"],
        json!({"effort": "max", "summary": "auto"})
    );
    assert_eq!(output["include"], json!(["reasoning.encrypted_content"]));
    Ok(())
}

#[test]
fn anthropic_thinking_to_responses_uses_normalized_effort() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    for (thinking, effort, expected) in [
        (
            json!({"type": "adaptive"}),
            Some("low"),
            Some(json!({"effort": "low"})),
        ),
        (
            json!({"type": "enabled", "budget_tokens": 2048}),
            None,
            None,
        ),
        (
            json!({"type": "disabled"}),
            None,
            Some(json!({"effort": "none"})),
        ),
    ] {
        let mut body = json!({
            "model": "route",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": thinking
        });
        if let Some(effort) = effort {
            body["output_config"] = json!({"effort": effort});
        }
        let output = engine.translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiResponses,
            &body,
            &policy,
        )?;
        assert_eq!(output.body.get("reasoning"), expected.as_ref());
    }
    Ok(())
}

#[test]
fn anthropic_reconstruction_preserves_fallback_credit_token() -> TestResult {
    let engine = TranslationEngine::default();
    for token in [
        json!("example-token-from-refusal"),
        json!({"token": "example-token-from-refusal"}),
        json!({"token": "example-token-from-refusal", "mode": "strict"}),
        json!({"token": "example-token-from-refusal", "mode": "best_effort"}),
    ] {
        let body = json!({
            "model": "claude-opus-4-8",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "Review this code for security flaws."}],
            "fallback_credit_token": token
        });
        for policy in [TranslationPolicy::default(), normalized_policy()] {
            let output = engine.translate_request(
                WireFormat::AnthropicMessages,
                WireFormat::AnthropicMessages,
                &body,
                &policy,
            )?;
            assert_eq!(
                output.body.get("fallback_credit_token"),
                Some(&token),
                "fallback credit token must survive {:?} preservation",
                policy.preservation,
            );
        }
    }
    Ok(())
}

#[test]
fn anthropic_reconstruction_rejects_fallbacks_with_credit_token() {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-opus-4-8",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "Review this code for security flaws."}],
        "fallback_credit_token": "example-token-from-refusal",
        "fallbacks": [{"model": "claude-opus-5"}]
    });
    let error = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )
        .expect_err("fallback_credit_token cannot be combined with fallbacks");
    assert!(matches!(
        error,
        TranslationError::InvalidValue { path, message }
            if path == "$.fallback_credit_token"
                && message == "fallback_credit_token cannot be combined with fallbacks"
    ));
}

#[test]
fn anthropic_reconstruction_preserves_thinking() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    for (thinking, effort) in [
        (json!({"type": "disabled"}), Some("high")),
        (json!({"type": "enabled", "budget_tokens": 2048}), None),
        (json!({"type": "adaptive"}), Some("high")),
    ] {
        let mut body = json!({
            "model": "caller", "max_tokens": 4096,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": thinking
        });
        if let Some(effort) = effort {
            body["output_config"] = json!({"effort": effort});
        }
        let mut request = engine
            .decode_request(WireFormat::AnthropicMessages, &body, &policy)?
            .request;
        prepare_request_for_target(&mut request, &"target/model".into());
        let output = engine
            .encode_request(WireFormat::AnthropicMessages, &request, &policy)?
            .body;

        body["model"] = json!("target/model");
        assert_eq!(output, body);
    }
    Ok(())
}

// Normalized encoding with a target prompt must keep the Responses conversation link.
#[test]
fn responses_previous_response_id_survives_target_prompt() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let body = json!({"model": "route", "input": "hi", "previous_response_id": "resp_1"});
    let mut request = engine
        .decode_request(WireFormat::OpenAiResponses, &body, &policy)?
        .request;

    prepare_with_prompt(&mut request, "target", "target prompt");

    let output = engine
        .encode_request(WireFormat::OpenAiResponses, &request, &policy)?
        .body;

    assert_eq!(output["instructions"], "target prompt");
    assert_eq!(output["previous_response_id"], "resp_1");
    let converse = engine.encode_request(WireFormat::AmazonConverse, &request, &policy)?;
    assert_eq!(
        converse.body,
        json!({
            "system":[{"text":"target prompt"}],
            "messages":[{"role":"user","content":[{"text":"hi"}]}]
        })
    );
    Ok(())
}

// Normalized encoding with a target prompt must keep Anthropic's explicit tool failure signal.
#[test]
fn anthropic_tool_result_error_survives_target_prompt() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let body = json!({
        "model": "route",
        "max_tokens": 32,
        "messages": [
            {"role": "assistant", "content": [{
                "type": "tool_use",
                "id": "toolu_error_probe",
                "name": "opaque_probe",
                "input": {}
            }]},
            {"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": "toolu_error_probe",
                "content": "opaque-result-42",
                "is_error": true
            }]}
        ]
    });

    let mut request = engine
        .decode_request(WireFormat::AnthropicMessages, &body, &policy)?
        .request;
    prepare_with_prompt(&mut request, "target", "target prompt");

    let output = engine
        .encode_request(WireFormat::AnthropicMessages, &request, &policy)?
        .body;

    assert_eq!(output["messages"][1]["content"][0]["is_error"], true);
    Ok(())
}

// Normalized encoding with a target prompt must keep the wire shape of built-in tool history.
#[test]
fn responses_builtin_tool_history_survives_target_prompt() -> TestResult {
    use switchyard_translation::Role;

    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let input = json!([
        {
            "type": "apply_patch_call", "call_id": "patch_1",
            "operation": {"type": "update_file", "path": "src/lib.rs"}
        },
        {
            "type": "apply_patch_call_output", "call_id": "patch_1", "output": "done"
        },
        {
            "type": "shell_call", "call_id": "shell_1",
            "action": {"commands": ["pwd"]}, "environment": {"type": "local"}
        },
        {
            "type": "shell_call_output", "call_id": "shell_1",
            "output": [{"stdout": "/workspace", "stderr": "", "outcome": {"type": "exit", "exit_code": 0}}]
        },
        {
            "type": "computer_call", "call_id": "computer_1",
            "action": {"type": "screenshot"}, "pending_safety_checks": []
        },
        {
            "type": "computer_call_output", "call_id": "computer_1",
            "output": {"type": "computer_screenshot", "file_id": "file_1"},
            "acknowledged_safety_checks": []
        }
    ]);
    let body = json!({
        "model": "route",
        "instructions": "caller instructions",
        "input": input
    });
    let mut request = engine
        .decode_request(WireFormat::OpenAiResponses, &body, &policy)?
        .request;

    let roles: Vec<_> = request
        .messages
        .iter()
        .map(|message| message.role)
        .collect();
    assert_eq!(roles, [Role::Assistant, Role::Tool].repeat(3));

    prepare_with_prompt(&mut request, "target", "target prompt");

    let output = engine
        .encode_request(WireFormat::OpenAiResponses, &request, &policy)?
        .body;
    assert_eq!(output["input"], input);
    assert_eq!(
        output["instructions"],
        "target prompt\n\ncaller instructions"
    );

    for target in [
        WireFormat::OpenAiChat,
        WireFormat::AnthropicMessages,
        WireFormat::AmazonConverse,
    ] {
        let error = engine
            .encode_request(target, &request, &policy)
            .expect_err("built-in Responses tool history must not become target text");
        assert_eq!(error.kind(), "UnsupportedTranslation");
    }
    Ok(())
}

// Built-in Responses tool history is valid only as top-level input items.
#[test]
fn responses_builtin_tool_history_must_be_top_level() {
    for (content, path) in [
        (
            json!([{"type": "shell_call", "call_id": "shell_1"}]),
            "$.input[0].content[0].type",
        ),
        (
            json!({"type": "shell_call", "call_id": "shell_1"}),
            "$.input[0].content.type",
        ),
    ] {
        let body = json!({
            "model": "route",
            "input": [{"type": "message", "role": "user", "content": content}]
        });
        let error = TranslationEngine::default()
            .decode_request(
                WireFormat::OpenAiResponses,
                &body,
                &TranslationPolicy::default(),
            )
            .expect_err("built-in tool history inside message content should be rejected");

        assert!(error.to_string().contains(path));
    }
}

// Model-only preparation retains provider fields while aligning exact replay with the target.
#[test]
fn preparing_without_a_prompt_preserves_exact_replay() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let body = json!({
        "model": "route",
        "messages": [{"role": "user", "content": "hi"}],
        "provider_field": true
    });
    let mut request = engine
        .decode_request(WireFormat::OpenAiChat, &body, &policy)?
        .request;

    prepare_request_for_target(&mut request, &"selected/model".into());

    assert_eq!(request.model.as_deref(), Some("selected/model"));
    let preserved = &request.preservation.requests[&WireFormat::OpenAiChat.into()];
    assert_eq!(preserved["model"], "selected/model");
    assert_eq!(preserved["provider_field"], true);
    let encoded = engine
        .encode_request(WireFormat::OpenAiChat, &request, &policy)?
        .body;
    assert_eq!(encoded["model"], "selected/model");
    assert_eq!(encoded["provider_field"], true);

    let custom_format = FormatId::new("custom");
    request
        .preservation
        .requests
        .insert(custom_format.clone(), json!({"vendor_model": "route"}));
    prepare_request_for_target(&mut request, &"fallback/model".into());
    assert_eq!(
        request.preservation.requests[&WireFormat::OpenAiChat.into()]["model"],
        "fallback/model"
    );
    assert!(!request.preservation.requests.contains_key(&custom_format));
    Ok(())
}

// Verifies Anthropic-only request fields are dropped or mapped for OpenAI Chat.
#[test]
fn anthropic_request_translates_to_openai_chat_without_anthropic_only_fields() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "system": [{"type": "text", "text": "Be helpful."}],
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Let me check."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "lookup",
                        "input": {"query": "weather"}
                    }
                ]
            },
            {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": [
                        {"type": "text", "text": "72F"},
                        {"type": "image", "source": {"type": "base64", "data": "abc"}}
                    ]
                }]
            }
        ],
        "tools": [{
            "name": "lookup",
            "description": "Lookup data",
            "input_schema": {"type": "object"}
        }],
        "tool_choice": {"type": "tool", "name": "lookup"},
        "max_tokens": 100,
        "thinking": {"type": "adaptive"},
        "container": "claude-container"
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["messages"][0],
        json!({"role": "system", "content": "Be helpful."})
    );
    assert_eq!(
        output["messages"][1],
        json!({"role": "user", "content": "Hello"})
    );
    assert_eq!(output["messages"][2]["role"], "assistant");
    assert_eq!(output["messages"][2]["content"], "Let me check.");
    assert_eq!(
        output["messages"][2]["tool_calls"][0]["function"]["name"],
        "lookup"
    );
    assert_eq!(output["messages"][3]["role"], "tool");
    assert_eq!(output["messages"][3]["tool_call_id"], "toolu_1");
    assert!(
        output["messages"][3]["content"]
            .as_str()
            .unwrap()
            .contains("72F")
    );
    assert_eq!(output["tools"][0]["function"]["name"], "lookup");
    assert_eq!(
        output["tool_choice"],
        json!({"type": "function", "function": {"name": "lookup"}})
    );
    assert_eq!(output["max_completion_tokens"], 100);
    assert!(output.get("thinking").is_none());
    assert!(output.get("container").is_none());
    Ok(())
}

// Verifies Anthropic thinking blocks stay preserved but never leak into OpenAI Chat content.
#[test]
fn anthropic_thinking_blocks_do_not_leak_into_openai_chat_messages() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-opus-4-20250514",
        "messages": [
            {"role": "user", "content": "Use the tool."},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "I should call the tool.",
                        "signature": "sig-abc"
                    },
                    {"type": "redacted_thinking", "data": "encrypted"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "lookup",
                        "input": {"query": "status"}
                    }
                ]
            }
        ],
        "tools": [{
            "name": "lookup",
            "input_schema": {"type": "object"}
        }],
        "max_tokens": 2048
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["messages"][1]["role"], "assistant");
    assert_eq!(output["messages"][1]["content"], Value::Null);
    assert!(output["messages"][1].get("reasoning_content").is_none());
    assert_eq!(
        output["messages"][1]["tool_calls"][0]["function"]["name"],
        "lookup"
    );
    assert!(!json_contains_content_type(&output, "thinking"));
    assert!(!json_contains_content_type(&output, "redacted_thinking"));

    let decoded = engine.decode_request(
        WireFormat::AnthropicMessages,
        &body,
        &TranslationPolicy::default(),
    )?;
    let replayed = engine.encode_request(
        WireFormat::AnthropicMessages,
        &decoded.request,
        &TranslationPolicy::default(),
    )?;
    assert_eq!(replayed.body, body);

    Ok(())
}

#[test]
fn anthropic_visible_text_survives_tool_history_to_responses() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-opus-4-20250514",
        "messages": [
            {"role": "user", "content": "inspect"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "visible preface"},
                    {
                        "type": "tool_use",
                        "id": "toolu_status",
                        "name": "lookup",
                        "input": {"key": "status"}
                    }
                ]
            },
            {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "toolu_status",
                    "content": "ready"
                }]
            }
        ],
        "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
        "max_tokens": 64
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["input"],
        json!([
            {"type": "message", "role": "user", "content": "inspect"},
            {"type": "message", "role": "assistant", "content": "visible preface"},
            {
                "type": "function_call",
                "call_id": "toolu_status",
                "name": "lookup",
                "arguments": "{\"key\":\"status\"}"
            },
            {
                "type": "function_call_output",
                "call_id": "toolu_status",
                "name": "lookup",
                "output": "ready"
            }
        ])
    );
    Ok(())
}

#[test]
fn anthropic_visible_text_around_tool_call_survives_when_thinking_is_filtered() -> TestResult {
    let output = TranslationEngine::default()
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiResponses,
            &json!({
                "model": "claude-opus-4-20250514",
                "messages": [
                    {"role": "user", "content": "inspect"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "private", "signature": "sig"},
                            {"type": "text", "text": "before"},
                            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
                            {"type": "text", "text": "after"}
                        ]
                    }
                ],
                "max_tokens": 64
            }),
            &TranslationPolicy::default(),
        )?
        .body;

    let input = output["input"]
        .as_array()
        .ok_or("Responses input is not an array")?;
    assert!(input.iter().any(|item| item["content"] == "before"));
    assert!(input.iter().any(|item| item["content"] == "after"));
    assert!(input.iter().any(|item| item["type"] == "function_call"));
    assert!(!input.iter().any(|item| item["type"] == "reasoning"));
    Ok(())
}

#[test]
fn responses_pairing_does_not_move_tool_output_across_user_text() -> TestResult {
    let output = TranslationEngine::default()
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiResponses,
            &json!({
                "model": "claude-opus-4-20250514",
                "messages": [
                    {"role": "user", "content": "inspect"},
                    {"role": "assistant", "content": [{
                        "type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}
                    }]},
                    {"role": "user", "content": [
                        {"type": "text", "text": "context before result"},
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "ready"}
                    ]}
                ],
                "max_tokens": 64
            }),
            &TranslationPolicy::default(),
        )?
        .body;

    let input = output["input"]
        .as_array()
        .ok_or("Responses input is not an array")?;
    let call = input
        .iter()
        .position(|item| item["type"] == "function_call")
        .ok_or("missing function call")?;
    let text = input
        .iter()
        .position(|item| item["content"] == "context before result")
        .ok_or("missing user text")?;
    let result = input
        .iter()
        .position(|item| item["type"] == "function_call_output")
        .ok_or("missing function output")?;
    assert!(call < text && text < result);
    Ok(())
}

// Verifies unsigned OpenAI-compatible reasoning is not forged as Anthropic thinking.
#[test]
fn openai_reasoning_content_does_not_forge_anthropic_thinking_block() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-reasoning",
        "messages": [
            {"role": "user", "content": "Use private reasoning."},
            {
                "role": "assistant",
                "reasoning_content": "private chain of thought",
                "content": "Visible answer"
            }
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["messages"][1]["role"], "assistant");
    assert_eq!(output["messages"][1]["content"], "Visible answer");
    assert!(!json_contains_content_type(&output, "thinking"));
    Ok(())
}

// Verifies unknown OpenAI content becomes Anthropic text, not raw provider blocks.
#[test]
fn openai_unknown_content_does_not_leak_into_anthropic_request_blocks() -> TestResult {
    let engine = TranslationEngine::default();
    let unknown_item = json!({"type": "future_openai_part", "payload": {"keep": true}});
    let body = json!({
        "model": "gpt-4o",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                unknown_item
            ]
        }]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    let content = output["messages"][0]["content"]
        .as_array()
        .ok_or("Anthropic content should be an array")?;
    assert_eq!(content[1]["type"], "text");
    let recovered: Value = serde_json::from_str(
        content[1]["text"]
            .as_str()
            .ok_or("unknown block fallback should be text")?,
    )?;
    assert_eq!(recovered, unknown_item);
    assert!(!json_contains_content_type(&output, "future_openai_part"));
    Ok(())
}

// Verifies unknown Anthropic content becomes Responses text, not raw provider blocks.
#[test]
fn anthropic_unknown_content_does_not_leak_into_responses_request_blocks() -> TestResult {
    let engine = TranslationEngine::default();
    let unknown_item = json!({"type": "future_anthropic_part", "payload": {"keep": true}});
    let chat_file = json!({"type": "file", "file": {"file_id": "file_123"}});
    let responses_file =
        json!({"type": "input_file", "file_url": "https://example.com/report.pdf"});
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                unknown_item,
                chat_file,
                responses_file
            ]
        }],
        "max_tokens": 1024
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    let content = output["input"][0]["content"]
        .as_array()
        .ok_or("Responses content should be an array")?;
    for (index, item) in [unknown_item, chat_file, responses_file].iter().enumerate() {
        let part = &content[index + 1];
        assert_eq!(part["type"], "input_text");
        let recovered: Value = serde_json::from_str(
            part["text"]
                .as_str()
                .ok_or("unknown block fallback should be text")?,
        )?;
        assert_eq!(&recovered, item);
    }
    assert!(!json_contains_content_type(
        &output,
        "future_anthropic_part"
    ));
    Ok(())
}

// Verifies Anthropic mixed tool-result and text content splits into valid OpenAI messages.
#[test]
fn anthropic_tool_result_followup_text_splits_to_openai_messages() -> TestResult {
    let engine = TranslationEngine::default();
    let raw_id = "functions.list_skills:0";
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": sanitize_anthropic_tool_use_id(raw_id),
                    "content": "72F"
                },
                {"type": "text", "text": "Now summarize it."}
            ]
        }],
        "max_tokens": 1024
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["messages"],
        json!([
            {"role": "tool", "tool_call_id": raw_id, "content": "72F"},
            {"role": "user", "content": "Now summarize it."}
        ])
    );
    Ok(())
}

// Verifies Anthropic multimodal blocks retain provider fields inside tool results.
#[test]
fn anthropic_tool_result_multimodal_blocks_round_trip_complete() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy {
        preservation: switchyard_translation::PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    };
    let document = json!({
        "type": "document",
        "title": "report.pdf",
        "context": "Quarterly results",
        "citations": {"enabled": true},
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": "ZG9jdW1lbnQ="
        }
    });
    let image = json!({
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": "aW1hZ2U="
        }
    });
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "messages": [{
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "toolu_document",
                "content": [
                    {"type": "text", "text": "content ready"},
                    image.clone(),
                    document.clone()
                ]
            }]
        }],
        "max_tokens": 1024
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::AnthropicMessages,
            &body,
            &policy,
        )?
        .body;

    assert_eq!(
        output["messages"][0]["content"][0]["content"],
        json!([
            {"type": "text", "text": "content ready"},
            image,
            document
        ])
    );
    Ok(())
}

// Verifies provider-managed Anthropic file IDs are not reused as OpenAI file IDs.
#[test]
fn anthropic_tool_result_file_id_does_not_become_openai_file_id() -> TestResult {
    let engine = TranslationEngine::default();
    let document = json!({
        "type": "document",
        "source": {
            "type": "file",
            "file_id": "file_anthropic_123"
        }
    });
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "messages": [{
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "toolu_document",
                "content": [document.clone()]
            }]
        }],
        "max_tokens": 1024
    });

    for (target, path, text_type, warning) in [
        (
            WireFormat::OpenAiChat,
            "/messages/1/content/0",
            "text",
            "OpenAI Chat codec could not map file content",
        ),
        (
            WireFormat::OpenAiResponses,
            "/input/0/output/0",
            "input_text",
            "Responses codec could not map file content",
        ),
    ] {
        let translated = engine.translate_request(
            WireFormat::AnthropicMessages,
            target,
            &body,
            &TranslationPolicy::default(),
        )?;
        let part = translated
            .body
            .pointer(path)
            .ok_or("missing file fallback")?;
        assert_eq!(part["type"], text_type);
        let recovered: Value = serde_json::from_str(
            part["text"]
                .as_str()
                .ok_or("file fallback should be text")?,
        )?;
        assert_eq!(recovered, document);
        assert!(translated.diagnostics.iter().any(|d| d.message == warning));
    }
    Ok(())
}

// Verifies parallel tool results preserve ordering and obey strict conversion policy.
#[test]
fn anthropic_parallel_multimodal_tool_results_preserve_order_and_policy() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "tools": [{"name": "fetch", "input_schema": {"type": "object"}}],
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_image",
                    "content": [
                        {"type": "text", "text": "image ready"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "aW1hZ2U="
                            }
                        }
                    ]
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_document",
                    "content": [
                        {"type": "text", "text": "document ready"},
                        {
                            "type": "document",
                            "title": "report.pdf",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": "ZG9jdW1lbnQ="
                            }
                        }
                    ]
                }
            ]
        }],
        "max_tokens": 1024
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["messages"],
        json!([
            {"role": "tool", "tool_call_id": "toolu_image", "content": "image ready"},
            {
                "role": "tool",
                "tool_call_id": "toolu_document",
                "content": "document ready"
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,aW1hZ2U="}
                    },
                    {
                        "type": "file",
                        "file": {"file_data": "data:application/pdf;base64,ZG9jdW1lbnQ=", "filename": "report.pdf"}
                    }
                ]
            }
        ])
    );
    let mut policy = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..TranslationPolicy::default()
    };

    let error = match engine.translate_request(
        WireFormat::AnthropicMessages,
        WireFormat::OpenAiChat,
        &body,
        &policy,
    ) {
        Ok(_) => panic!("multimodal tool result should be rejected by strict policy"),
        Err(error) => error,
    };

    assert_eq!(error.kind(), "LossyConversion");

    let converse = engine.translate_request(
        WireFormat::AnthropicMessages,
        WireFormat::AmazonConverse,
        &body,
        &policy,
    )?;
    assert_eq!(
        converse.body["messages"],
        json!([{"role":"user","content":[
            {"toolResult":{"toolUseId":"toolu_image","content":[{"text":"image ready"},{"image":{"format":"png","source":{"bytes":"aW1hZ2U="}}}]}},
            {"toolResult":{"toolUseId":"toolu_document","content":[{"text":"document ready"},{"document":{"name":"report","format":"pdf","source":{"bytes":"ZG9jdW1lbnQ="}}}]}}
        ]}])
    );
    // Capability checks must reach media nested inside tool results.
    policy.target_capabilities.supports_images = Some(false);
    policy.target_capabilities.supports_files = Some(false);
    for target in [WireFormat::OpenAiResponses, WireFormat::AmazonConverse] {
        policy.lossy_conversion_policy = LossyConversionPolicy::AllowWithDiagnostics;
        let output =
            engine.translate_request(WireFormat::AnthropicMessages, target, &body, &policy)?;
        assert_eq!(output.diagnostics.len(), 2, "{target:?}");
        policy.lossy_conversion_policy = LossyConversionPolicy::Reject;
        let error = engine
            .translate_request(WireFormat::AnthropicMessages, target, &body, &policy)
            .expect_err("nested media should be rejected by the target capability profile");
        assert_eq!(error.kind(), "LossyConversion");
    }
    Ok(())
}

// Verifies structured Anthropic system blocks remain separated in OpenAI system text.
#[test]
fn anthropic_structured_system_blocks_preserve_boundaries_for_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "system": [
            {"type": "text", "text": "You are helpful."},
            {"type": "text", "text": "Be concise."}
        ],
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 100
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["messages"][0]["content"],
        "You are helpful.\n\nBe concise."
    );
    Ok(())
}

// Verifies invalid anonymous Anthropic tools are dropped before OpenAI encoding.
#[test]
fn anthropic_tool_without_name_is_dropped_before_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 100,
        "tools": [{"description": "mystery tool", "input_schema": {}}]
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert!(output.get("tools").is_none());
    Ok(())
}

#[test]
fn anthropic_tool_strictness_survives_translation() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "messages": [{"role": "user", "content": "Use a tool."}],
        "max_tokens": 100,
        "tools": [
            {"name": "strict_tool", "input_schema": {}, "strict": true},
            {"name": "non_strict_tool", "input_schema": {}, "strict": false},
            {"name": "unspecified_tool", "input_schema": {}}
        ]
    });

    let chat = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;
    let responses = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(chat["tools"][0]["function"]["strict"], true);
    assert_eq!(chat["tools"][1]["function"]["strict"], false);
    assert!(chat["tools"][2]["function"].get("strict").is_none());
    assert_eq!(responses["tools"][0]["strict"], true);
    assert_eq!(responses["tools"][1]["strict"], false);
    assert!(responses["tools"][2].get("strict").is_none());
    let converse = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::AmazonConverse,
            &body,
            &normalized_policy(),
        )?
        .body;
    let tools = &converse["toolConfig"]["tools"];
    assert_eq!(tools[0]["toolSpec"]["strict"], true);
    assert_eq!(tools[1]["toolSpec"]["strict"], false);
    assert!(tools[2]["toolSpec"].get("strict").is_none());
    Ok(())
}

// Verifies OpenAI-compatible Anthropic extension fields are preserved.
#[test]
fn anthropic_openai_compatible_extensions_are_preserved_for_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 100,
        "metadata": {"user_id": "u123"},
        "stop_sequences": ["END"],
        "thinking": {"type": "enabled", "budget_tokens": 5000}
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["metadata"], json!({"user_id": "u123"}));
    assert_eq!(output["stop"], json!(["END"]));
    assert!(output.get("thinking").is_none());
    Ok(())
}

// Verifies Codex-style Responses tools translate into OpenAI Chat tool definitions.
#[test]
fn responses_request_translates_codex_tool_shape_to_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "instructions": "Be brief.",
        "input": "List files",
        "max_output_tokens": 1024,
        "reasoning": {"effort": "high"},
        "tools": [
            {
                "type": "function",
                "id": "exec_command",
                "description": "Runs a command in a PTY.",
                "inputSchema": {
                    "jsonSchema": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"]
                    }
                }
            },
            {"id": "", "description": "", "inputSchema": {"jsonSchema": {}}}
        ],
        "tool_choice": "required"
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["messages"][0],
        json!({"role": "system", "content": "Be brief."})
    );
    assert_eq!(
        output["messages"][1],
        json!({"role": "user", "content": "List files"})
    );
    assert_eq!(output["max_completion_tokens"], 1024);
    assert_eq!(output["reasoning_effort"], "high");
    assert_eq!(output["tool_choice"], "required");
    assert_eq!(output["tools"].as_array().unwrap().len(), 1);
    assert_eq!(output["tools"][0]["function"]["name"], "exec_command");
    assert_eq!(
        output["tools"][0]["function"]["parameters"]["required"],
        json!(["cmd"])
    );
    Ok(())
}

#[test]
fn responses_prompt_injection_preserves_namespace_description() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let body = json!({
        "model": "switchyard",
        "input": "Fix the parser",
        "tools": [{
            "type": "namespace",
            "name": "multi_agent_v1",
            "description": "Tools for managing sub-agents.",
            "tools": [{
                "type": "function",
                "name": "spawn_agent",
                "description": "Start one agent.",
                "parameters": {"type": "object"}
            }]
        }]
    });
    let mut request = engine
        .decode_request(WireFormat::OpenAiResponses, &body, &policy)?
        .request;

    prepare_with_prompt(&mut request, "gpt-5.6-sol", "Plan first.");
    let output = engine
        .encode_request(WireFormat::OpenAiResponses, &request, &policy)?
        .body;

    assert_eq!(
        output["tools"][0]["description"],
        "Tools for managing sub-agents."
    );
    Ok(())
}

// Verifies Python-style Responses tool definitions translate into OpenAI Chat tools.
#[test]
fn responses_request_translates_python_compatible_tool_shape_to_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": "Get weather",
        "tools": [{
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"loc": {"type": "string"}}
            }
        }]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["tools"][0]["function"]["name"], "get_weather");
    assert_eq!(
        output["tools"][0]["function"]["parameters"]["properties"]["loc"]["type"],
        "string"
    );
    Ok(())
}

// Verifies unknown Responses input items are preserved as valid OpenAI text content.
#[test]
fn responses_unknown_input_item_is_preserved_for_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let unknown_item = json!({"type": "audio_clip", "data": "base64..."});
    let body = json!({
        "model": "gpt-4",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            unknown_item,
            {"type": "message", "role": "assistant", "content": "hello"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["messages"][1]["role"], "user");
    let content = output["messages"][1]["content"]
        .as_array()
        .ok_or("unknown item should encode as content array")?;
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["type"], "text");
    let text = content[0]["text"]
        .as_str()
        .ok_or("unknown item fallback should be text")?;
    let recovered: Value = serde_json::from_str(text)?;
    assert_eq!(recovered, unknown_item);
    assert_eq!(output["messages"][2]["role"], "assistant");
    Ok(())
}

// Responses accepts message-shaped input items without an explicit discriminator, and inline
// system and developer items keep their roles instead of being demoted to user.
#[test]
fn responses_input_messages_translate_with_instruction_roles_intact() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": [
            {"type": "message", "role": "system", "content": "Be terse."},
            {"type": "message", "role": "developer", "content": "Return JSON only."},
            {"role": "user", "content": "hello"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["messages"],
        json!([
            {"role": "system", "content": "Be terse."},
            {"role": "developer", "content": "Return JSON only."},
            {"role": "user", "content": "hello"}
        ])
    );
    Ok(())
}

#[test]
fn responses_rebuild_preserves_inline_instructions() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let body = json!({
        "model": "gpt-4",
        "instructions": "Top-level guidance.",
        "input": [
            {"type": "message", "role": "system", "content": "Initial system."},
            {"type": "message", "role": "developer", "content": "Initial developer."},
            {"type": "message", "role": "user", "content": "Hello."},
            {"type": "message", "role": "system", "content": "Later system."},
            {"type": "message", "role": "developer", "content": "Later developer."},
            {"type": "message", "role": "developer", "content": "Separate message."},
            {"type": "message", "role": "user", "content": "Original suffix."}
        ]
    });
    let mut request = engine
        .decode_request(WireFormat::OpenAiResponses, &body, &policy)?
        .request;
    request.preservation.requests.clear();
    assert_eq!(
        engine
            .encode_request(WireFormat::OpenAiResponses, &request, &policy)?
            .body,
        body
    );
    let anthropic = engine
        .encode_request(WireFormat::AnthropicMessages, &request, &policy)?
        .body;
    assert_eq!(
        anthropic["system"],
        "Top-level guidance.\n\nInitial system.\n\nInitial developer.\n\nLater system.\n\nLater developer.\n\nSeparate message."
    );
    assert_eq!(anthropic["messages"].as_array().map(Vec::len), Some(2));
    let converse = engine.encode_request(WireFormat::AmazonConverse, &request, &policy)?;
    assert_eq!(
        converse.body["system"],
        json!([
            {"text":"Top-level guidance."}, {"text":"Initial system."},
            {"text":"Initial developer."}, {"text":"Later system."},
            {"text":"Later developer."}, {"text":"Separate message."}
        ])
    );
    assert_eq!(converse.body["messages"].as_array().map(Vec::len), Some(2));
    request.messages.last_mut().ok_or("missing suffix")?.content = vec![ContentBlock::Text {
        text: "Edited suffix.".into(),
    }];
    let expected = json!({
        "model": "gpt-4",
        "instructions": "Top-level guidance.",
        "input": [
            {"type": "message", "role": "system", "content": "Initial system."},
            {"type": "message", "role": "developer", "content": "Initial developer."},
            {"type": "message", "role": "user", "content": "Hello."},
            {"type": "message", "role": "system", "content": "Later system."},
            {"type": "message", "role": "developer", "content": "Later developer."},
            {"type": "message", "role": "developer", "content": "Separate message."},
            {"type": "message", "role": "user", "content": "Edited suffix."}
        ]
    });
    assert_eq!(
        engine
            .encode_request(WireFormat::OpenAiResponses, &request, &policy)?
            .body,
        expected
    );
    Ok(())
}

#[test]
fn chat_rebuild_preserves_inline_instructions() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let body = json!({
        "model": "gpt-4",
        "messages": [
            {"role": "system", "content": "Initial system."},
            {"role": "developer", "content": "Initial developer."},
            {"role": "user", "content": "Hello."},
            {"role": "system", "content": "Later system."},
            {"role": "developer", "content": "Later developer."},
            {"role": "developer", "content": "Separate message."},
            {"role": "user", "content": "Original suffix."}
        ]
    });
    let mut request = engine
        .decode_request(WireFormat::OpenAiChat, &body, &policy)?
        .request;
    request.preservation.requests.clear();

    // Leading instructions stay top-level. Later ones stay in place.
    assert_eq!(request.instructions.len(), 2);
    assert_eq!(request.messages[1].role, Role::System);
    assert_eq!(request.messages[2].role, Role::Developer);

    assert_eq!(
        engine
            .encode_request(WireFormat::OpenAiChat, &request, &policy)?
            .body,
        body
    );

    let responses = engine
        .encode_request(WireFormat::OpenAiResponses, &request, &policy)?
        .body;
    assert_eq!(
        responses,
        json!({
            "model": "gpt-4",
            "instructions": "Initial system.\n\nInitial developer.",
            "input": [
                {"type": "message", "role": "user", "content": "Hello."},
                {"type": "message", "role": "system", "content": "Later system."},
                {"type": "message", "role": "developer", "content": "Later developer."},
                {"type": "message", "role": "developer", "content": "Separate message."},
                {"type": "message", "role": "user", "content": "Original suffix."}
            ]
        })
    );

    let anthropic = engine
        .encode_request(WireFormat::AnthropicMessages, &request, &policy)?
        .body;
    assert_eq!(
        anthropic["system"],
        "Initial system.\n\nInitial developer.\n\nLater system.\n\nLater developer.\n\nSeparate message."
    );
    assert_eq!(anthropic["messages"].as_array().map(Vec::len), Some(2));

    let converse = engine.encode_request(WireFormat::AmazonConverse, &request, &policy)?;
    assert_eq!(
        converse.body["system"],
        json!([
            {"text":"Initial system."},{"text":"Initial developer."},{"text":"Later system."},
            {"text":"Later developer."},{"text":"Separate message."}
        ])
    );
    assert_eq!(
        converse.body["messages"],
        json!([
            {"role":"user","content":[{"text":"Hello."}]},
            {"role":"user","content":[{"text":"Original suffix."}]}
        ])
    );
    assert_eq!(converse.diagnostics.len(), 6);
    assert_eq!(
        converse
            .diagnostics
            .iter()
            .filter(|d| d.message.contains("before earlier turns"))
            .count(),
        3
    );
    // A suffix-only edit leaves earlier messages unchanged.
    request.messages.last_mut().ok_or("missing suffix")?.content = vec![ContentBlock::Text {
        text: "Edited suffix.".into(),
    }];
    let mut expected = body.clone();
    expected["messages"][6]["content"] = json!("Edited suffix.");
    assert_eq!(
        engine
            .encode_request(WireFormat::OpenAiChat, &request, &policy)?
            .body,
        expected
    );
    Ok(())
}

#[test]
fn converse_moves_later_instruction_text_but_keeps_tool_changes_inline() -> TestResult {
    let engine = TranslationEngine::default();
    let format = WireFormat::AmazonConverse;
    let tool_change = json!({"toolRemoval":{"tool":{"toolReference":{"name":"lookup"}}}});
    let user = json!({"role":"user","content":[{"text":"Hello."}]});
    let body = json!({"messages":[user, {
        "role":"system","content":[{"text":"Be brief."}, tool_change]
    }]});
    let request = engine
        .decode_request(format, &body, &TranslationPolicy::default())?
        .request;
    assert_eq!(
        engine
            .encode_request(format, &request, &TranslationPolicy::default())?
            .body,
        body
    );
    let normalized = engine.encode_request(format, &request, &normalized_policy())?;
    assert_eq!(
        normalized.body,
        json!({
            "system":[{"text":"Be brief."}],
            "messages":[user, {"role":"system","content":[tool_change]}]
        })
    );
    let strict = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..normalized_policy()
    };
    assert!(matches!(engine.encode_request(format, &request, &strict),
        Err(TranslationError::LossyConversion(message)) if message.contains("before earlier turns")
    ));
    Ok(())
}

// Anthropic `system` is text only, so non-text instruction content is lossy.
#[test]
fn anthropic_reports_dropped_instruction_content() -> TestResult {
    let engine = TranslationEngine::default();
    let image = ContentBlock::Image {
        source: ImageSource::Url {
            url: "https://example.test/layout.png".into(),
            detail: None,
        },
    };
    let text = ContentBlock::Text {
        text: "Match this layout.".into(),
    };
    let mut top_level = LlmRequest {
        messages: vec![Message::text(Role::User, "Hi")],
        ..LlmRequest::default()
    };
    let mut inline = top_level.clone();
    top_level.instructions.push(InstructionBlock {
        role: Role::System,
        content: vec![text.clone(), image.clone()],
    });
    inline
        .messages
        .push(Message::new(Role::Developer, vec![text, image]));

    let strict = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..TranslationPolicy::default()
    };
    for (request, location) in [
        (top_level, "system instruction 0"),
        (inline, "developer message 1"),
    ] {
        let allowed = engine.encode_request(
            WireFormat::AnthropicMessages,
            &request,
            &TranslationPolicy::default(),
        )?;
        assert_eq!(allowed.body["system"], "Match this layout.");
        assert!(
            allowed.diagnostics.iter().any(|diagnostic| {
                diagnostic.code == "lossy_conversion" && diagnostic.message.contains(location)
            }),
            "{location}: {:?}",
            allowed.diagnostics
        );
        assert!(matches!(
            engine.encode_request(WireFormat::AnthropicMessages, &request, &strict),
            Err(TranslationError::LossyConversion(_))
        ));
    }
    Ok(())
}

// An inline instruction between parallel tool outputs moves after the tool block.
#[test]
fn responses_inline_instruction_inside_tool_block_follows_the_block() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let body = json!({
        "model": "gpt-4",
        "input": [
            {"type": "message", "role": "user", "content": "Hi"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call", "call_id": "c2", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "one"},
            {"type": "message", "role": "developer", "content": "Mid."},
            {"type": "function_call_output", "call_id": "c2", "output": "two"},
            {"type": "message", "role": "user", "content": "Next"}
        ]
    });
    let mut request = engine
        .decode_request(WireFormat::OpenAiResponses, &body, &policy)?
        .request;
    request.preservation.requests.clear();

    let chat = engine
        .encode_request(WireFormat::OpenAiChat, &request, &policy)?
        .body;
    assert_eq!(
        chat["messages"],
        json!([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "one"},
            {"role": "tool", "tool_call_id": "c2", "content": "two"},
            {"role": "developer", "content": "Mid."},
            {"role": "user", "content": "Next"}
        ])
    );

    let responses = engine
        .encode_request(WireFormat::OpenAiResponses, &request, &policy)?
        .body;
    let items = responses["input"].as_array().ok_or("missing input")?;
    let shape: Vec<(&str, &str)> = items
        .iter()
        .map(|item| {
            (
                item["type"].as_str().unwrap_or_default(),
                item["call_id"]
                    .as_str()
                    .or_else(|| item["role"].as_str())
                    .unwrap_or_default(),
            )
        })
        .collect();
    assert_eq!(
        shape,
        [
            ("message", "user"),
            ("function_call", "c1"),
            ("function_call_output", "c1"),
            ("function_call", "c2"),
            ("function_call_output", "c2"),
            ("message", "developer"),
            ("message", "user"),
        ]
    );
    Ok(())
}

// Inline instruction items must not detach pending reasoning from the assistant
// turn that produced it.
#[test]
fn responses_inline_instruction_does_not_detach_reasoning() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "thinking..."}], "summary": []},
            {"type": "message", "role": "system", "content": "Be terse."},
            {"type": "message", "role": "assistant", "content": "hello"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["messages"].as_array().map(Vec::len), Some(2));
    assert_eq!(output["messages"][0]["role"], "system");
    assert_eq!(output["messages"][1]["role"], "assistant");
    assert_eq!(output["messages"][1]["content"], "hello");
    assert_eq!(output["messages"][1]["reasoning"], "thinking...");
    Ok(())
}

// Standalone reasoning keeps its place before a later inline instruction.
#[test]
fn responses_standalone_reasoning_stays_before_inline_instruction() -> TestResult {
    let engine = TranslationEngine::default();
    let reasoning = json!({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "thinking..."}], "summary": []});
    let developer = json!({"type": "message", "role": "developer", "content": "Be terse."});
    let user = json!({"type": "message", "role": "user", "content": "Next"});
    for (input, expected) in [
        (
            json!([reasoning, developer, user]),
            json!([
                {"role": "assistant", "content": "", "reasoning": "thinking..."},
                {"role": "developer", "content": "Be terse."},
                {"role": "user", "content": "Next"}
            ]),
        ),
        (
            json!([reasoning, developer]),
            json!([
                {"role": "assistant", "content": "", "reasoning": "thinking..."},
                {"role": "developer", "content": "Be terse."}
            ]),
        ),
    ] {
        let output = engine
            .translate_request(
                WireFormat::OpenAiResponses,
                WireFormat::OpenAiChat,
                &json!({"model": "gpt-4", "input": input}),
                &TranslationPolicy::default(),
            )?
            .body;
        assert_eq!(output["messages"], expected);
    }
    Ok(())
}

// A discriminator-less object that is not message-shaped must not silently become prompt text.
#[test]
fn responses_input_without_type_or_message_shape_is_rejected() {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": [{"payload": "ambiguous"}]
    });

    let error = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )
        .expect_err("ambiguous input item should be rejected");

    assert!(error.to_string().contains("$.input[0].type"));
}

// Verifies orphan Responses tool outputs degrade to readable user text.
#[test]
fn responses_orphan_function_call_output_degrades_to_user_text_for_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": [{
            "type": "function_call_output",
            "call_id": "call_orphan",
            "output": "result"
        }]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["messages"],
        json!([{"role": "user", "content": "Tool result call_orphan: result"}])
    );
    Ok(())
}

// Verifies adjacent Responses function calls stay adjacent for OpenAI tool-result rules.
#[test]
fn responses_consecutive_function_calls_merge_for_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": [
            {"type": "message", "role": "user", "content": "Do two things"},
            {"type": "function_call", "name": "tool_a", "call_id": "call_a", "arguments": "{}"},
            {"type": "function_call", "name": "tool_b", "call_id": "call_b", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_a", "output": "A done"},
            {"type": "function_call_output", "call_id": "call_b", "output": "B done"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["messages"][1]["role"], "assistant");
    assert_eq!(
        output["messages"][1]["tool_calls"].as_array().map(Vec::len),
        Some(2)
    );
    assert_eq!(output["messages"][2]["role"], "tool");
    assert_eq!(output["messages"][3]["role"], "tool");
    Ok(())
}

// Verifies Responses function-call argument strings become Anthropic tool dictionaries.
#[test]
fn responses_function_call_arguments_parse_for_anthropic_tool_use() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": [
            {"type": "message", "role": "user", "content": "List files"},
            {
                "type": "function_call",
                "name": "exec_command",
                "call_id": "call_1",
                "arguments": "{\"cmd\":\"ls -la\",\"limit\":2}"
            },
            {"type": "function_call_output", "call_id": "call_1", "output": "README.md"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["messages"][1]["content"][0]["type"], "tool_use");
    assert_eq!(
        output["messages"][1]["content"][0]["input"],
        json!({"cmd": "ls -la", "limit": 2})
    );
    assert_eq!(
        output["messages"][2]["content"],
        json!([{"type": "tool_result", "tool_use_id": "call_1", "content": "README.md"}])
    );
    Ok(())
}

// Verifies malformed Responses arguments still produce object-shaped Anthropic input.
#[test]
fn responses_function_call_arguments_wrap_non_object_values_for_anthropic() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": [
            {"type": "message", "role": "user", "content": "Call tools"},
            {
                "type": "function_call",
                "name": "bad_json",
                "call_id": "call_bad",
                "arguments": "not-json"
            },
            {
                "type": "function_call",
                "name": "array_json",
                "call_id": "call_array",
                "arguments": "[1,2]"
            },
            {
                "type": "function_call",
                "name": "object_value",
                "call_id": "call_object",
                "arguments": {"already": "object"}
            }
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    let content = &output["messages"][1]["content"];
    assert_eq!(content[0]["input"], json!({"raw": "not-json"}));
    assert_eq!(content[1]["input"], json!({"value": [1, 2]}));
    assert_eq!(content[2]["input"], json!({"already": "object"}));
    Ok(())
}

// Verifies deferred Responses messages remain after matching tool results.
#[test]
fn responses_deferred_message_stays_after_matching_tool_result_for_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": [
            {"type": "message", "role": "user", "content": "Search for X"},
            {"type": "function_call", "name": "search", "call_id": "call_1", "arguments": "{}"},
            {"type": "message", "role": "assistant", "content": "I will summarize after the tool."},
            {"type": "function_call_output", "call_id": "call_1", "output": "Found X"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["messages"][1]["role"], "assistant");
    assert_eq!(output["messages"][1]["tool_calls"][0]["id"], "call_1");
    assert_eq!(output["messages"][2]["role"], "tool");
    assert_eq!(output["messages"][2]["tool_call_id"], "call_1");
    assert_eq!(output["messages"][3]["role"], "assistant");
    assert_eq!(
        output["messages"][3]["content"],
        "I will summarize after the tool."
    );
    Ok(())
}

#[test]
fn parallel_tool_policy_survives_anthropic_translations() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    for format in [WireFormat::OpenAiChat, WireFormat::OpenAiResponses] {
        for choice in [Some("any"), Some("auto"), Some("tool"), None] {
            for disabled in [Some(true), Some(false), None] {
                let mut body = json!({
                    "model": "test-model",
                    "max_tokens": 256,
                    "messages": [{"role": "user", "content": "Use the marker tool."}],
                    "tools": [{
                        "name": "marker",
                        "input_schema": {"type": "object", "properties": {}}
                    }]
                });
                if let Some(choice) = choice {
                    body["tool_choice"] = json!({"type": choice});
                    if choice == "tool" {
                        body["tool_choice"]["name"] = json!("marker");
                    }
                    if let Some(disabled) = disabled {
                        body["tool_choice"]["disable_parallel_tool_use"] = json!(disabled);
                    }
                }
                let mut openai = engine
                    .translate_request(WireFormat::AnthropicMessages, format, &body, &policy)?
                    .body;
                if choice.is_some() {
                    assert_eq!(
                        openai.get("parallel_tool_calls"),
                        disabled.map(|value| json!(!value)).as_ref(),
                        "{format:?}, {choice:?}, {disabled:?}"
                    );
                } else if let Some(disabled) = disabled {
                    // OpenAI allows this policy without an explicit tool choice.
                    openai["parallel_tool_calls"] = json!(!disabled);
                }
                let anthropic = engine
                    .translate_request(format, WireFormat::AnthropicMessages, &openai, &policy)?
                    .body;
                assert_eq!(
                    anthropic["tool_choice"].get("disable_parallel_tool_use"),
                    disabled.map(|value| json!(value)).as_ref(),
                    "{format:?}, {choice:?}, {disabled:?}"
                );
                if choice.is_some() || disabled.is_some() {
                    assert_eq!(anthropic["tool_choice"]["type"], choice.unwrap_or("auto"));
                    if choice == Some("tool") {
                        assert_eq!(anthropic["tool_choice"]["name"], "marker");
                    }
                } else {
                    assert!(anthropic.get("tool_choice").is_none());
                }
                if choice.is_none() {
                    for tools in [None, Some(json!([]))] {
                        openai.as_object_mut().unwrap().remove("tools");
                        if let Some(tools) = tools {
                            openai["tools"] = tools;
                        }
                        let anthropic = engine
                            .translate_request(
                                format,
                                WireFormat::AnthropicMessages,
                                &openai,
                                &policy,
                            )?
                            .body;
                        assert!(anthropic.get("tools").is_none());
                        assert!(anthropic.get("tool_choice").is_none());
                    }
                }
            }
        }
    }
    let body = json!({
        "messages":[{"role":"user","content":"Use the tool."}],
        "tools":[{"name":"marker","input_schema":{"type":"object"}}],
        "tool_choice":{"type":"any","disable_parallel_tool_use":true}
    });
    let translate = |policy: &TranslationPolicy| {
        engine.translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::AmazonConverse,
            &body,
            policy,
        )
    };
    let output = translate(&policy)?;
    assert_eq!(output.body["toolConfig"]["toolChoice"], json!({"any":{}}));
    assert_eq!(output.diagnostics.len(), 1);
    assert!(output.diagnostics[0].message.contains("parallel"));
    let strict = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..policy
    };
    assert!(matches!(
        translate(&strict),
        Err(TranslationError::LossyConversion(_))
    ));
    Ok(())
}

// Verifies Responses-compatible extension fields survive a Chat-to-Responses
// hop, and that Chat-only fields are excluded rather than passed through.
#[test]
fn chat_compatible_extensions_survive_to_responses() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {"trace": "abc"},
        "parallel_tool_calls": false,
        "prompt_cache_key": "session-1",
        "prompt_cache_retention": "24h",
        "safety_identifier": "safe-1",
        "service_tier": "flex",
        "store": false,
        "stream_options": {"include_usage": true},
        "top_logprobs": 2,
        "user": "u-123"
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["metadata"], json!({"trace": "abc"}));
    assert_eq!(output["parallel_tool_calls"], false);
    assert_eq!(output["prompt_cache_key"], "session-1");
    assert_eq!(output["prompt_cache_retention"], "24h");
    assert_eq!(output["safety_identifier"], "safe-1");
    assert_eq!(output["service_tier"], "flex");
    assert_eq!(output["store"], false);
    assert_eq!(output["user"], "u-123");
    // Chat-only fields are not in the Responses allowlist, so they stay dropped.
    assert!(output.get("stream_options").is_none());
    assert!(output.get("top_logprobs").is_none());
    Ok(())
}

// Verifies a lone user text reaches Responses as an item list, which the Codex backend requires.
#[test]
fn chat_single_user_text_encodes_responses_input_as_a_list() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "What is 17*23?"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["instructions"], "Be terse.");
    assert_eq!(
        output["input"],
        json!([{"type": "message", "role": "user", "content": "What is 17*23?"}])
    );
    Ok(())
}

#[test]
fn responses_chat_compatible_extensions_survive_to_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": "hi",
        "metadata": {"trace": "abc"},
        "parallel_tool_calls": false,
        "prompt_cache_key": "session-1",
        "prompt_cache_retention": "24h",
        "safety_identifier": "safe-1",
        "service_tier": "flex",
        "store": false,
        "stream_options": {"include_usage": true},
        "top_logprobs": 2,
        "user": "u-123"
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["metadata"], json!({"trace": "abc"}));
    assert_eq!(output["parallel_tool_calls"], false);
    assert_eq!(output["prompt_cache_key"], "session-1");
    assert_eq!(output["prompt_cache_retention"], "24h");
    assert_eq!(output["safety_identifier"], "safe-1");
    assert_eq!(output["service_tier"], "flex");
    assert_eq!(output["store"], false);
    assert_eq!(output["stream_options"], json!({"include_usage": true}));
    assert_eq!(output["top_logprobs"], 2);
    assert_eq!(output["user"], "u-123");
    Ok(())
}

// Verifies Codex-style reasoning items attach to the turn's tool-call message
// instead of surfacing as fabricated empty assistant chat messages.
#[test]
fn responses_reasoning_items_attach_to_tool_call_turn_for_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "big-reasoner",
        "input": [
            {"type": "message", "role": "user", "content": "Fix pip"},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "\n\n"}]
            },
            {
                "type": "reasoning",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": "Check the python setup."}]
            },
            {
                "type": "function_call",
                "name": "shell",
                "call_id": "call-1",
                "arguments": "{\"command\":\"pip3 --version\"}"
            },
            {"type": "function_call_output", "call_id": "call-1", "output": "no pip"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    let messages = output["messages"]
        .as_array()
        .ok_or("messages is not an array")?;
    assert!(
        !messages
            .iter()
            .any(|message| message["role"] == "assistant" && message["content"] == ""),
        "reasoning item leaked an empty assistant message: {messages:?}"
    );
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[1], json!({"role": "assistant", "content": "\n\n"}));
    assert_eq!(messages[2]["reasoning"], "Check the python setup.");
    assert_eq!(messages[2]["tool_calls"][0]["id"], "call-1");
    assert_eq!(messages[3]["role"], "tool");
    Ok(())
}

// Verifies a reasoning item merges into the assistant message that follows it.
#[test]
fn responses_reasoning_item_merges_into_next_assistant_message_for_openai_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-5",
        "input": [
            {"type": "message", "role": "user", "content": "Check the file"},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Reading."}]},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Let me check."}]
            }
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["messages"],
        json!([
            {"role": "user", "content": "Check the file"},
            {
                "role": "assistant",
                "content": "Let me check.",
                "reasoning": "Reading."
            }
        ])
    );
    Ok(())
}

#[test]
fn openai_chat_reasoning_details_round_trip_in_assistant_history() -> TestResult {
    let engine = TranslationEngine::default();
    // Exercise the normalized IR path instead of replaying the original JSON.
    let policy = normalized_policy();
    let details = json!([
        {
            "type": "reasoning.summary",
            "summary": "Inspect the environment.",
            "id": "reasoning-1",
            "format": "openai-responses-v1",
            "index": 0
        },
        {
            "type": "reasoning.encrypted",
            "data": "opaque-encrypted-reasoning",
            "id": "reasoning-1",
            "format": "openai-responses-v1",
            "index": 1
        }
    ]);
    let body = json!({
        "model": REASONING_MODEL,
        "messages": [
            {"role": "user", "content": "Inspect the environment"},
            {
                "role": "assistant",
                "content": null,
                "reasoning": "fallback text",
                "reasoning_details": details,
                "tool_calls": [shell_tool_call()]
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "/workspace"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiChat,
            &body,
            &policy,
        )?
        .body;

    assert_eq!(output["messages"][1]["reasoning_details"], details);
    assert!(output["messages"][1].get("reasoning").is_none());
    assert_eq!(output["messages"][1]["tool_calls"][0]["id"], "call-1");
    Ok(())
}

#[test]
fn openai_chat_encrypted_reasoning_details_retain_fallback() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    let details = json!([{
        "type": "reasoning.encrypted",
        "data": "opaque-encrypted-reasoning",
        "id": "reasoning-1",
        "format": "openai-responses-v1",
        "index": 0
    }]);
    let body = json!({
        "model": REASONING_MODEL,
        "messages": [{
            "role": "assistant",
            "content": null,
            "reasoning": "fallback text",
            "reasoning_details": details
        }]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiChat,
            &body,
            &policy,
        )?
        .body;

    assert_eq!(output["messages"][0]["reasoning_details"], details);
    assert_eq!(output["messages"][0]["reasoning"], "fallback text");
    Ok(())
}

// Verifies merged reasoning re-emerges as a Responses reasoning item ahead of
// the turn's function call when encoding back to the Responses format.
#[test]
fn responses_reasoning_items_round_trip_through_decode_and_encode() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy {
        preservation: switchyard_translation::PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    };
    let body = json!({
        "model": "gpt-5",
        "input": [
            {"type": "message", "role": "user", "content": "List files"},
            {
                "type": "reasoning",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": "Simple ls."}]
            },
            {
                "type": "function_call",
                "name": "shell",
                "call_id": "call-ls",
                "arguments": "{\"command\":\"ls\"}"
            },
            {"type": "function_call_output", "call_id": "call-ls", "output": "a.py"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            &body,
            &policy,
        )?
        .body;

    let input = output["input"].as_array().ok_or("input is not an array")?;
    let item_types = input
        .iter()
        .map(|item| item["type"].as_str().unwrap_or_default())
        .collect::<Vec<_>>();
    assert_eq!(
        item_types,
        vec![
            "message",
            "reasoning",
            "function_call",
            "function_call_output"
        ]
    );
    assert_eq!(
        input[1]["summary"],
        json!([{"type": "summary_text", "text": "Simple ls."}])
    );
    assert!(input[1].get("content").is_none());
    assert_eq!(input[2]["call_id"], "call-ls");
    // Outputs carry the paired call's name for upstreams (Kimi K3) that
    // resolve tool results by name rather than by call order.
    assert_eq!(input[3]["name"], "shell");
    Ok(())
}

// Verifies Codex-style encrypted reasoning survives normalized encoding with a target prompt,
// without synthesizing invalid reasoning content.
#[test]
fn responses_encrypted_reasoning_replays_without_input_content() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "switchyard",
        "input": [
            {"type": "message", "role": "user", "content": "Inspect"},
            {
                "type": "reasoning",
                "id": "rs_prior",
                "summary": [],
                "encrypted_content": "opaque-encrypted-reasoning"
            },
            {
                "type": "function_call",
                "name": "exec_command",
                "call_id": "call-1",
                "arguments": "{\"cmd\":\"pwd\"}"
            },
            {"type": "function_call_output", "call_id": "call-1", "output": "/app"}
        ]
    });

    let policy = TranslationPolicy::default();
    let mut request = engine
        .decode_request(WireFormat::OpenAiResponses, &body, &policy)?
        .request;
    prepare_with_prompt(
        &mut request,
        "openai/openai/gpt-5.6-sol",
        "[router-guidance] Continue from the current state.",
    );

    let output = engine
        .encode_request(WireFormat::OpenAiResponses, &request, &policy)?
        .body;

    assert_eq!(output["model"], "openai/openai/gpt-5.6-sol");
    assert_eq!(
        output["instructions"],
        "[router-guidance] Continue from the current state."
    );
    let input = output["input"].as_array().ok_or("input is not an array")?;
    let reasoning = input
        .iter()
        .find(|item| item["type"] == "reasoning")
        .ok_or("reasoning item was not replayed")?;
    assert_eq!(reasoning["id"], "rs_prior");
    assert_eq!(reasoning["summary"], json!([]));
    assert_eq!(reasoning["encrypted_content"], "opaque-encrypted-reasoning");
    assert!(reasoning.get("content").is_none());
    Ok(())
}

// Verifies an empty non-encrypted reasoning item is omitted instead of being
// replayed as an empty assistant message.
#[test]
fn responses_empty_reasoning_without_encrypted_content_is_omitted() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy {
        preservation: switchyard_translation::PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    };
    let body = json!({
        "model": "gpt-5",
        "input": [
            {"type": "message", "role": "user", "content": "Inspect"},
            {"type": "reasoning", "summary": []},
            {"type": "message", "role": "user", "content": "Continue"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            &body,
            &policy,
        )?
        .body;

    let input = output["input"].as_array().ok_or("input is not an array")?;
    let item_types = input
        .iter()
        .map(|item| item["type"].as_str().unwrap_or_default())
        .collect::<Vec<_>>();
    assert_eq!(item_types, vec!["message", "message"]);
    assert_eq!(input[0]["role"], "user");
    assert_eq!(input[1]["role"], "user");
    Ok(())
}

// Verifies Responses JSON schema text format maps to Chat response_format shape.
#[test]
fn responses_json_schema_text_format_maps_to_chat_response_format() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": "Return JSON",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "answer",
                "schema": {"type": "object"},
                "strict": true
            }
        }
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["response_format"],
        json!({
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object"},
                "strict": true
            }
        })
    );
    Ok(())
}

// Verifies Chat response_format JSON schema fields flatten into Responses text.format.
#[test]
fn chat_json_schema_response_format_maps_to_responses_text_format() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-5",
        "messages": [{"role": "user", "content": "Return JSON"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "description": "A structured answer",
                "schema": {"type": "object"},
                "strict": true
            }
        }
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["text"]["format"],
        json!({
            "type": "json_schema",
            "name": "answer",
            "description": "A structured answer",
            "schema": {"type": "object"},
            "strict": true
        })
    );
    Ok(())
}

// Verifies nested fields cannot override the Responses format discriminator.
#[test]
fn chat_json_schema_response_format_ignores_nested_type_override() -> TestResult {
    let output = translate_chat_response_format_to_responses(json!({
        "type": "json_schema",
        "json_schema": {
            "type": "text",
            "name": "answer",
            "description": "A structured answer",
            "schema": {"type": "object"},
            "strict": true
        }
    }))?;

    assert_eq!(
        output,
        json!({
            "type": "json_schema",
            "name": "answer",
            "description": "A structured answer",
            "schema": {"type": "object"},
            "strict": true
        })
    );
    Ok(())
}

// Verifies incomplete JSON schema wrappers remain unchanged instead of being partially flattened.
#[test]
fn chat_empty_json_schema_wrapper_is_preserved() -> TestResult {
    let response_format = json!({"type": "json_schema", "json_schema": {}});

    assert_eq!(
        translate_chat_response_format_to_responses(response_format.clone())?,
        response_format
    );
    Ok(())
}

fn translate_chat_response_format_to_responses(
    response_format: Value,
) -> std::result::Result<Value, Box<dyn std::error::Error + Send + Sync>> {
    let body = json!({
        "model": "gpt-5",
        "messages": [{"role": "user", "content": "Return JSON"}],
        "response_format": response_format
    });
    let output = TranslationEngine::default()
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;
    Ok(output["text"]["format"].clone())
}

// Verifies OpenAI system/developer/reasoning fields map to Anthropic request fields.
#[test]
fn openai_request_translates_system_developer_and_reasoning_to_anthropic() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-5",
        "messages": [
            {"role": "system", "content": "System rules."},
            {"role": "developer", "content": "Developer rules."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe"},
                    {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}}
                ]
            }
        ],
        "max_completion_tokens": 512,
        "reasoning_effort": "high",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                    "additionalProperties": false
                }
            }
        }
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["model"], "gpt-5");
    assert_eq!(output["system"], "System rules.\n\nDeveloper rules.");
    assert_eq!(output["max_tokens"], 512);
    assert_eq!(output["thinking"], json!({"type": "adaptive"}));
    assert_eq!(
        output["output_config"],
        json!({
            "effort": "high",
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                    "additionalProperties": false
                }
            }
        })
    );
    assert_eq!(output["messages"][0]["role"], "user");
    assert_eq!(
        output["messages"][0]["content"][0],
        json!({"type": "text", "text": "Describe"})
    );
    Ok(())
}

// Builds an Anthropic request whose structured output uses the given field shape.
fn anthropic_structured_output_request(output: Value) -> Value {
    let mut body = json!({
        "model": "captured-model",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "ping"}]
    });
    let object = body.as_object_mut().expect("request object");
    for (key, value) in output.as_object().expect("output object") {
        object.insert(key.clone(), value.clone());
    }
    body
}

#[test]
fn structured_output_enforcement_survives_translation_or_is_diagnosed() -> TestResult {
    let engine = TranslationEngine::default();
    let mut optional = city_schema();
    optional["required"] = json!([]);
    let mut choices = city_schema();
    choices["properties"]["city"] = json!({"anyOf": [
        {"type": "string", "enum": ["Paris", "London"]},
        {"type": "null", "const": null},
        {"type": "array", "items": {"type": ["string", "null"]}}
    ]});
    let mut sibling_constraints = city_schema();
    sibling_constraints["properties"]["city"] = json!({
        "anyOf": [city_schema()],
        "properties": {"optional": {"type": "string"}},
        "additionalProperties": false
    });
    let mut nested = city_schema();
    for _ in 1..10 {
        nested = json!({"type": "object", "properties": {"child": nested},
            "required": ["child"], "additionalProperties": false});
    }
    let too_deep = json!({"type": "object", "properties": {"child": nested},
        "required": ["child"], "additionalProperties": false});
    let mut all_of = city_schema();
    all_of["allOf"] = json!([city_schema()]);
    for (schema, is_compatible) in [
        (city_schema(), true),
        (choices, true),
        (sibling_constraints, false),
        (nested, true),
        (optional, false),
        (all_of, false),
        (too_deep, false),
    ] {
        let body = anthropic_structured_output_request(json!({
            "output_config": {"format": {"type": "json_schema", "schema": schema}}
        }));
        let mut decoded =
            engine.decode_request(WireFormat::AnthropicMessages, &body, &normalized_policy())?;
        assert_eq!(decoded.request.output.is_schema_enforced, Some(true));
        for target in [WireFormat::OpenAiChat, WireFormat::OpenAiResponses] {
            let translated =
                engine.encode_request(target, &decoded.request, &normalized_policy())?;
            let format = if target == WireFormat::OpenAiChat {
                &translated.body["response_format"]["json_schema"]
            } else {
                &translated.body["text"]["format"]
            };
            assert_eq!(format["schema"], schema);
            assert_eq!(format["strict"].as_bool(), is_compatible.then_some(true));
            assert_eq!(translated.diagnostics.is_empty(), is_compatible);
            let policy = TranslationPolicy {
                lossy_conversion_policy: LossyConversionPolicy::Reject,
                ..normalized_policy()
            };
            assert_eq!(
                engine
                    .translate_request(WireFormat::AnthropicMessages, target, &body, &policy)
                    .err()
                    .map(|error| error.kind()),
                (!is_compatible).then_some("LossyConversion")
            );
        }
        let strict_policy = TranslationPolicy {
            lossy_conversion_policy: LossyConversionPolicy::Reject,
            ..normalized_policy()
        };
        let converse =
            engine.encode_request(WireFormat::AmazonConverse, &decoded.request, &strict_policy)?;
        let wire_schema =
            &converse.body["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"];
        assert_eq!(
            serde_json::from_str::<Value>(wire_schema.as_str().ok_or("missing Converse schema")?)?,
            schema
        );
        decoded.request.output.is_schema_enforced = Some(false);
        assert!(matches!(
            engine.encode_request(WireFormat::AmazonConverse, &decoded.request, &strict_policy),
            Err(TranslationError::LossyConversion(_))
        ));
        let converse = engine.encode_request(
            WireFormat::AmazonConverse,
            &decoded.request,
            &normalized_policy(),
        )?;
        assert_eq!(converse.diagnostics.len(), 1);
        assert!(converse.diagnostics[0].message.contains("enforces"));
        let encoded = engine.encode_request(
            WireFormat::OpenAiChat,
            &decoded.request,
            &normalized_policy(),
        )?;
        assert_eq!(
            encoded.body["response_format"]["json_schema"]["strict"],
            false
        );
    }
    let mut request = switchyard_translation::LlmRequest::default();
    request.output.is_schema_enforced = Some(true);
    for format in [
        None,
        Some(json!({"type": "json_schema"})),
        Some(json!({"type": "json_object"})),
    ] {
        request.output.response_format = format;
        for target in [
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            WireFormat::AnthropicMessages,
        ] {
            let encoded = engine.encode_request(target, &request, &normalized_policy())?;
            assert_eq!(encoded.diagnostics.len(), 1);
            let policy = TranslationPolicy {
                lossy_conversion_policy: LossyConversionPolicy::Reject,
                ..normalized_policy()
            };
            assert_eq!(
                engine
                    .encode_request(target, &request, &policy)
                    .err()
                    .map(|error| error.kind()),
                Some("LossyConversion")
            );
        }
    }
    for strict in [None, Some(false), Some(true)] {
        let mut body = json!({
            "model": "model", "messages": [{"role": "user", "content": "ping"}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "response", "schema": city_schema()
            }}
        });
        if let Some(strict) = strict {
            body["response_format"]["json_schema"]["strict"] = json!(strict);
        }
        let responses = engine.translate_request(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &normalized_policy(),
        )?;
        for (source, body) in [
            (WireFormat::OpenAiChat, &body),
            (WireFormat::OpenAiResponses, &responses.body),
        ] {
            let mut decoded = engine.decode_request(source, body, &normalized_policy())?;
            assert_eq!(
                decoded.request.output.is_schema_enforced,
                Some(strict == Some(true))
            );
            let translated = engine.encode_request(
                WireFormat::AnthropicMessages,
                &decoded.request,
                &normalized_policy(),
            )?;
            assert_eq!(
                translated.body["output_config"]["format"]["schema"],
                city_schema()
            );
            assert_eq!(translated.diagnostics.is_empty(), strict == Some(true));
            let policy = TranslationPolicy {
                lossy_conversion_policy: LossyConversionPolicy::Reject,
                ..normalized_policy()
            };
            assert_eq!(
                engine
                    .encode_request(WireFormat::AnthropicMessages, &decoded.request, &policy)
                    .err()
                    .map(|error| error.kind()),
                (strict != Some(true)).then_some("LossyConversion")
            );
            // The explicit IR setting overrides an existing provider flag.
            decoded.request.output.is_schema_enforced = Some(strict != Some(true));
            let encoded = engine.encode_request(
                WireFormat::OpenAiChat,
                &decoded.request,
                &normalized_policy(),
            )?;
            assert_eq!(
                encoded.body["response_format"]["json_schema"]["strict"],
                strict != Some(true)
            );
        }
    }
    Ok(())
}

fn city_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
    })
}

// Anthropic carries structured output in `output_config.format`, with the top-level
// `output_format` as the earlier beta spelling it still accepts. The neutral contract
// is OpenAI-shaped, so an ingress schema has to survive into `response_format` or the
// upstream is never asked for structured output. A shape that cannot be mapped is
// reported rather than forwarded unconstrained, and reasoning effort shares
// `output_config`, so reading the schema must leave it alone.
#[test]
fn anthropic_structured_output_maps_to_openai_response_format() -> TestResult {
    let engine = TranslationEngine::default();
    let format = json!({"type": "json_schema", "schema": city_schema()});
    let stale = json!({"type": "json_schema", "schema": {"type": "object"}});
    let cases: Vec<(&str, Value, Option<Value>, Option<&str>)> = vec![
        (
            "current field, alongside effort",
            json!({"output_config": {"effort": "high", "format": format}}),
            Some(city_schema()),
            Some("high"),
        ),
        (
            "legacy beta field",
            json!({"output_format": format}),
            Some(city_schema()),
            None,
        ),
        (
            "current field wins over legacy",
            json!({"output_config": {"format": format}, "output_format": stale}),
            Some(city_schema()),
            None,
        ),
        ("no structured output", json!({}), None, None),
        (
            "unsupported format type",
            json!({"output_config": {"format": {"type": "json_object"}}}),
            None,
            None,
        ),
        (
            "schema is not an object",
            json!({"output_config": {"format": {"type": "json_schema", "schema": "nope"}}}),
            None,
            None,
        ),
    ];

    for (label, output, expected_schema, expected_effort) in cases {
        let translated = engine.translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiChat,
            &anthropic_structured_output_request(output.clone()),
            &TranslationPolicy::default(),
        )?;
        let response_format = translated.body.get("response_format");

        match &expected_schema {
            Some(schema) => {
                let response_format = response_format.ok_or(label)?;
                assert_eq!(response_format["json_schema"]["schema"], *schema, "{label}");
                assert!(
                    response_format["json_schema"]["name"]
                        .as_str()
                        .is_some_and(|name| !name.is_empty()),
                    "{label}"
                );
            }
            None => assert!(response_format.is_none(), "{label}"),
        }
        if let Some(effort) = expected_effort {
            assert_eq!(translated.body["reasoning_effort"], effort, "{label}");
        }

        // A format that was present but unmapped is the only case that must report.
        let unmapped = expected_schema.is_none() && output.get("output_config").is_some();
        assert_eq!(
            translated
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("Anthropic structured output")),
            unmapped,
            "{label}"
        );
    }
    Ok(())
}

// Strict callers get an error instead of an unconstrained upstream request.
#[test]
fn anthropic_unmappable_output_format_is_rejected_under_strict_policy() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..TranslationPolicy::default()
    };
    let body = anthropic_structured_output_request(json!({
        "output_config": {"format": {"type": "json_object"}}
    }));

    match engine.translate_request(
        WireFormat::AnthropicMessages,
        WireFormat::OpenAiChat,
        &body,
        &policy,
    ) {
        Ok(_) => panic!("an unmappable output format should be rejected by strict policy"),
        Err(error) => assert_eq!(error.kind(), "LossyConversion"),
    }
    Ok(())
}

// Verifies inline `data:` images become Anthropic base64 sources, since Anthropic's URL
// source rejects anything that is not an http(s) link. A percent-encoded payload is not raw
// base64, so it keeps the URL source it had before rather than reaching Anthropic mislabelled.
#[test]
fn openai_data_uri_images_translate_to_anthropic_sources() -> TestResult {
    let engine = TranslationEngine::default();
    let cases = [
        (
            "base64 data URI",
            json!({"url": "data:image/png;base64,aW1hZ2U=", "detail": "high"}),
            json!({"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}),
        ),
        (
            "data URI carrying extra parameters",
            json!({"url": "data:image/jpeg;charset=binary;base64,aW1hZ2U="}),
            json!({"type": "base64", "media_type": "image/jpeg", "data": "aW1hZ2U="}),
        ),
        (
            "percent-encoded data URI",
            json!({"url": "data:image/png;base64,YQ%3D%3D"}),
            json!({"type": "url", "url": "data:image/png;base64,YQ%3D%3D"}),
        ),
    ];

    for (case, image_url, expected_source) in cases {
        let body = json!({
            "model": "claude-sonnet-4-20250514",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color is this?"},
                    {"type": "image_url", "image_url": image_url}
                ]
            }]
        });

        let output = engine
            .translate_request(
                WireFormat::OpenAiChat,
                WireFormat::AnthropicMessages,
                &body,
                &TranslationPolicy::default(),
            )?
            .body;

        assert_eq!(
            output["messages"][0]["content"][1],
            json!({"type": "image", "source": expected_source}),
            "{case}"
        );
    }
    Ok(())
}

#[test]
fn anthropic_output_schema_preserves_keyword_names_and_literal_values() -> TestResult {
    let engine = TranslationEngine::default();
    let schema = json!({
        "type": "object",
        "properties": {
            "minimum": {"type": "integer"},
            "maximum": {"type": "integer"},
            "minLength": {"type": "string"},
            "maxLength": {"type": "string"},
            "nested": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"minimum": {"type": "integer"}},
                    "required": ["minimum"],
                    "additionalProperties": false
                }
            },
            "literal": {
                "enum": [{"minimum": 1, "maximum": 2}],
                "const": {"minimum": 1, "maximum": 2},
                "default": {"maxLength": 4}
            }
        },
        "$defs": {"minimum": {"type": "integer"}},
        "required": ["minimum", "maximum", "minLength", "maxLength"],
        "additionalProperties": false
    });
    for source in [
        WireFormat::OpenAiChat,
        WireFormat::OpenAiResponses,
        WireFormat::AmazonConverse,
    ] {
        let body = if source == WireFormat::OpenAiChat {
            json!({
                "model": "route", "messages": [{"role": "user", "content": "Return JSON."}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "result", "strict": true, "schema": schema
                }}
            })
        } else if source == WireFormat::AmazonConverse {
            json!({"messages":[{"role":"user","content":[{"text":"Return JSON."}]}],
            "outputConfig":{"textFormat":{"type":"json_schema","structure":{"jsonSchema":{
                "name":"result","schema":schema.to_string()
            }}}}})
        } else {
            json!({
                "model": "route", "input": "Return JSON.",
                "text": {"format": {
                    "type": "json_schema", "name": "result", "strict": true, "schema": schema
                }}
            })
        };
        for lossy_conversion_policy in [
            LossyConversionPolicy::AllowWithDiagnostics,
            LossyConversionPolicy::Reject,
        ] {
            let policy = TranslationPolicy {
                lossy_conversion_policy,
                ..TranslationPolicy::default()
            };
            let translated =
                engine.translate_request(source, WireFormat::AnthropicMessages, &body, &policy)?;
            assert_eq!(translated.body["output_config"]["format"]["schema"], schema);
            assert!(
                translated.diagnostics.is_empty(),
                "{:?}",
                translated.diagnostics
            );
        }
    }
    Ok(())
}

// Verifies Anthropic receives its supported schema subset without mutating the neutral contract.
#[test]
fn openai_schema_constraints_are_removed_from_anthropic_output_format() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-opus-4-8",
        "messages": [{"role": "user", "content": "Return a probability."}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "probability",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "crux": {"type": "string", "minLength": 1, "maxLength": 80},
                        "p_solve": {"type": "number", "minimum": 0, "maximum": 1},
                        "nested": {
                            "type": "array",
                            "items": {"anyOf": [
                                {"type": "number", "minimum": 0},
                                {"type": "string", "maxLength": 80}
                            ]}
                        }
                    },
                    "$defs": {"maximum": {"type": "number", "maximum": 1}},
                    "allOf": [{"properties": {"crux": {"minLength": 1}}}],
                    "required": ["crux", "p_solve"],
                    "additionalProperties": false
                }
            }
        }
    });

    let translated = engine.translate_request(
        WireFormat::OpenAiChat,
        WireFormat::AnthropicMessages,
        &body,
        &TranslationPolicy::default(),
    )?;

    assert_eq!(
        translated.body["output_config"]["format"]["schema"],
        json!({
            "type": "object",
            "properties": {
                "crux": {"type": "string"},
                "p_solve": {"type": "number"},
                "nested": {
                    "type": "array",
                    "items": {"anyOf": [{"type": "number"}, {"type": "string"}]}
                }
            },
            "$defs": {"maximum": {"type": "number"}},
            "allOf": [{"properties": {"crux": {}}}],
            "required": ["crux", "p_solve"],
            "additionalProperties": false
        })
    );
    assert_eq!(translated.diagnostics.len(), 1);
    assert!(
        translated.diagnostics[0]
            .message
            .contains("unsupported JSON Schema constraints")
    );
    assert_eq!(
        body["response_format"]["json_schema"]["schema"]["properties"]["p_solve"]["minimum"],
        0
    );
    let strict = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..TranslationPolicy::default()
    };
    let error = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &body,
            &strict,
        )
        .err()
        .ok_or("unsupported schema constraints should be rejected")?;
    assert_eq!(error.kind(), "LossyConversion");
    Ok(())
}

// Verifies OpenAI tool strictness survives translation to Anthropic.
#[test]
fn openai_tool_strictness_is_preserved_for_anthropic() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-5",
        "messages": [{"role": "user", "content": "Use a tool."}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "strict", "parameters": {}, "strict": true}
            },
            {
                "type": "function",
                "function": {"name": "non_strict", "parameters": {}, "strict": false}
            },
            {
                "type": "function",
                "function": {"name": "unspecified", "parameters": {}}
            }
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(output["tools"][0]["strict"], true);
    assert_eq!(output["tools"][1]["strict"], false);
    assert!(output["tools"][2].get("strict").is_none());
    Ok(())
}

#[test]
fn openai_request_to_anthropic_parameters() -> TestResult {
    let engine = TranslationEngine::default();
    let cases: &[(_, _, &[&str])] = &[
        (json!({}), None, &[]),
        (json!({"temperature": 1.0}), None, &["temperature"]),
        (json!({"temperature": 0.5}), None, &["temperature"]),
        (json!({"temperature": 2.0}), None, &[]),
        (json!({"top_p": 1.0}), None, &[]),
        (json!({"top_p": 0.99}), None, &["top_p"]),
        (json!({"top_p": 0.0}), None, &["top_p"]),
        (json!({}), Some(0), &["top_k"]),
        (json!({}), Some(40), &["top_k"]),
        (json!({"top_p": 0.9}), Some(40), &["top_p", "top_k"]),
    ];
    for (sampling, top_k, lossy_fields) in cases {
        let mut body = sampling.clone();
        body["model"] = json!("gpt-5");
        body["messages"] = json!([{"role": "user", "content": "hi"}]);
        let mut request = engine
            .decode_request(WireFormat::OpenAiChat, &body, &normalized_policy())?
            .request;
        // OpenAI Chat has no top_k field. Set it directly on the decoded request.
        request.sampling.top_k = *top_k;
        for lossy_conversion_policy in [
            LossyConversionPolicy::AllowWithDiagnostics,
            LossyConversionPolicy::Reject,
        ] {
            let policy = TranslationPolicy {
                lossy_conversion_policy,
                ..normalized_policy()
            };
            let result = engine.encode_request(WireFormat::AnthropicMessages, &request, &policy);
            if !lossy_fields.is_empty() && lossy_conversion_policy == LossyConversionPolicy::Reject
            {
                assert!(
                    matches!(result, Err(TranslationError::LossyConversion(message))
                    if lossy_fields.iter().any(|field| message.contains(field)))
                );
                continue;
            }
            let output = result?;
            assert_eq!(output.body["max_tokens"], 64_000);
            for field in ["temperature", "top_p", "top_k"] {
                assert!(output.body.get(field).is_none(), "unexpected {field}");
            }
            assert_eq!(output.diagnostics.len(), lossy_fields.len());
            for field in *lossy_fields {
                assert!(
                    output
                        .diagnostics
                        .iter()
                        .any(|diagnostic| diagnostic.code == "lossy_conversion"
                            && diagnostic.message.contains(field)),
                    "missing diagnostic for {field}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn openai_stop_values_translate_to_all_supported_targets() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    for (source, body) in [
        (
            WireFormat::OpenAiChat,
            json!({"model":"gpt-5","messages":[{"role":"user","content":"hi"}],"stop":"END"}),
        ),
        (
            WireFormat::OpenAiResponses,
            json!({"model":"test","input":"hi","stop":["END"]}),
        ),
    ] {
        let request = engine.decode_request(source, &body, &policy)?.request;
        for (target, path) in [
            (WireFormat::OpenAiChat, "/stop"),
            (WireFormat::AnthropicMessages, "/stop_sequences"),
            (WireFormat::AmazonConverse, "/inferenceConfig/stopSequences"),
        ] {
            let output = engine.encode_request(target, &request, &policy)?;
            assert_eq!(
                output.body.pointer(path),
                Some(&json!(["END"])),
                "{source} to {target}"
            );
        }
        assert!(!request.extensions.fields.contains_key("stop"));
    }
    Ok(())
}

#[test]
fn openai_tool_result_error_flag_survives_decoding() -> TestResult {
    let engine = TranslationEngine::default();
    for (flag, expected) in [
        (Some(json!(true)), Some(true)),
        (Some(json!(false)), Some(false)),
        (None, None),
        (Some(Value::Null), None),
        (Some(json!("true")), None),
    ] {
        let mut message = json!({"role": "tool", "tool_call_id": "call_1", "content": "result"});
        if let Some(flag) = flag {
            message["is_error"] = flag;
        }
        let body = json!({"model": "route", "messages": [message]});
        let decoded = engine.decode_request(WireFormat::OpenAiChat, &body, &normalized_policy())?;
        let ContentBlock::ToolResult(result) = &decoded.request.messages[0].content[0] else {
            panic!("expected tool result");
        };
        assert_eq!(result.is_error, expected);
    }
    Ok(())
}

// Verifies OpenAI tool results merge into Anthropic user tool-result content.
#[test]
fn openai_tool_results_are_merged_when_translating_to_anthropic() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "messages": [
            {"role": "user", "content": "call tools"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "id": "call.bad:id/with space",
                        "type": "function",
                        "function": {"name": "a", "arguments": "{}"}
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "b", "arguments": "{}"}
                    }
                ]
            },
            {"role": "tool", "tool_call_id": "call.bad:id/with space", "content": "one"},
            {"role": "tool", "tool_call_id": "call_2", "content": "two"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["messages"][1]["content"][0]["id"],
        sanitize_anthropic_tool_use_id("call.bad:id/with space")
    );
    assert_eq!(
        output["messages"][2]["content"],
        json!([
            {
                "type": "tool_result",
                "tool_use_id": sanitize_anthropic_tool_use_id("call.bad:id/with space"),
                "content": "one"
            },
            {"type": "tool_result", "tool_use_id": "call_2", "content": "two"}
        ])
    );
    let policy = TranslationPolicy::default();
    let mut request = engine
        .decode_request(WireFormat::OpenAiChat, &body, &policy)?
        .request;
    for role in [Role::System, Role::Developer] {
        request
            .messages
            .insert(3, Message::text(role, "Keep results together."));
    }
    let with_instructions = engine
        .encode_request(WireFormat::AnthropicMessages, &request, &policy)?
        .body;
    assert_eq!(with_instructions["messages"], output["messages"]);
    assert_eq!(
        with_instructions["system"],
        "Keep results together.\n\nKeep results together."
    );
    Ok(())
}

// Recursively checks whether a JSON tree contains a content block with the requested type.
fn json_contains_content_type(value: &Value, expected: &str) -> bool {
    match value {
        Value::Object(object) => {
            if object.get("type").and_then(Value::as_str) == Some(expected) {
                return true;
            }
            object
                .values()
                .any(|child| json_contains_content_type(child, expected))
        }
        Value::Array(items) => items
            .iter()
            .any(|child| json_contains_content_type(child, expected)),
        _ => false,
    }
}

#[test]
fn openai_chat_request_rejects_multi_choice() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy::default();
    let mut body = json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hello"}],
    });
    engine.decode_request(WireFormat::OpenAiChat, &body, &policy)?;
    body["n"] = json!(1);
    engine.decode_request(WireFormat::OpenAiChat, &body, &policy)?;

    for n in [json!(2), json!("1")] {
        body["n"] = n;
        assert!(
            matches!(
                engine.decode_request(WireFormat::OpenAiChat, &body, &policy),
                Err(TranslationError::InvalidValue { path, .. }) if path == "$.n"
            ),
            "expected InvalidValue for n={}",
            body["n"]
        );
    }
    Ok(())
}

// Malformed provider fields must fail before normalization can change their meaning.
#[test]
fn malformed_request_fields_are_rejected() {
    let engine = TranslationEngine::default();
    let cases = [
        (
            "Anthropic object system",
            WireFormat::AnthropicMessages,
            json!({"model": "claude", "max_tokens": 8, "system": {}, "messages": []}),
            "expected string or array of text blocks at $.system",
        ),
        (
            "Anthropic boolean system",
            WireFormat::AnthropicMessages,
            json!({"model": "claude", "max_tokens": 8, "system": true, "messages": []}),
            "expected string or array of text blocks at $.system",
        ),
        (
            "Anthropic negative max_tokens",
            WireFormat::AnthropicMessages,
            json!({"model": "claude", "max_tokens": -1, "messages": []}),
            "invalid value at $.max_tokens: expected a non-negative integer",
        ),
        (
            "Anthropic string max_tokens",
            WireFormat::AnthropicMessages,
            json!({"model": "claude", "max_tokens": "8", "messages": []}),
            "invalid value at $.max_tokens: expected a non-negative integer",
        ),
        (
            "OpenAI Chat string messages",
            WireFormat::OpenAiChat,
            json!({"model": "gpt", "messages": "invalid"}),
            "expected array at $.messages",
        ),
        (
            "Anthropic string messages",
            WireFormat::AnthropicMessages,
            json!({"model": "claude", "max_tokens": 8, "messages": "invalid"}),
            "expected array at $.messages",
        ),
        (
            "Responses boolean input",
            WireFormat::OpenAiResponses,
            json!({"model": "gpt", "input": true}),
            "expected string or array at $.input",
        ),
        (
            "Responses null input",
            WireFormat::OpenAiResponses,
            json!({"model": "gpt", "input": null}),
            "expected string or array at $.input",
        ),
    ];

    for (case, format, body, expected) in cases {
        match engine.decode_request(format, &body, &TranslationPolicy::default()) {
            Ok(_) => panic!("{case} should be rejected"),
            Err(error) => assert_eq!(error.to_string(), expected, "{case}"),
        }
    }

    for (body, expected) in [
        (
            json!({"messages":[{"role":"user","content":[]},{"role":"tool","content":[]}]}),
            "$.messages[1].role",
        ),
        (
            json!({"system":[{"text":"first"},{"text":"second"},{"citationsContent":{"content":[{"text":"ok"},{"text":3}]}}]}),
            "$.system[2].citationsContent.content[1].text",
        ),
        (
            json!({"messages":[
                {"role":"user","content":[{"text":"Check."}]},
                {"role":"assistant","content":[{"toolUse":{"toolUseId":"t","name":"check","input":{}}}]},
                {"role":"user","content":[{"toolResult":{"toolUseId":"t","content":[{"document":{"name":null}}]}}]}
            ]}),
            "$.messages[2].content[0].toolResult.content[0].document.name",
        ),
        (
            json!({"toolConfig":{"tools":[{},{"toolSpec":{"name":null}}]}}),
            "$.toolConfig.tools[1].toolSpec.name",
        ),
        (
            json!({"outputConfig":{"textFormat":{"structure":{"jsonSchema":{"schema":"{"}}}}}),
            "$.outputConfig.textFormat.structure.jsonSchema.schema",
        ),
    ] {
        let error = engine
            .decode_request(WireFormat::AmazonConverse, &body, &normalized_policy())
            .expect_err("expected a decode error");
        match error {
            TranslationError::InvalidType { path, .. }
            | TranslationError::InvalidValue { path, .. } => assert_eq!(path, expected),
            other => panic!("expected a field error at {expected}, got {other}"),
        }
    }

    let valid_empty_output = json!({
        "model": "claude",
        "max_tokens": 0,
        "system": null,
        "messages": []
    });
    if let Err(error) = engine.decode_request(
        WireFormat::AnthropicMessages,
        &valid_empty_output,
        &TranslationPolicy::default(),
    ) {
        panic!("Anthropic null system and zero max_tokens should be accepted: {error}");
    }
}

// --- Invalid-role rejection ----------------------------------
// A transparent router must reject the same payloads the upstream provider
// would, rather than silently coercing an unknown role (e.g. "api") to `user`
// and returning a success. Only genuinely-unknown role strings are rejected;
// missing and known-but-unmapped roles keep their historical mapping.

// Builds a single-message request body for `format` carrying `role`.
fn single_message_request(format: WireFormat, role: &str) -> Value {
    if format == WireFormat::OpenAiResponses {
        json!({
            "model": "gpt-4o",
            "input": [{"type": "message", "role": role, "content": "hi"}],
        })
    } else {
        json!({
            "model": "gpt-4o",
            "max_tokens": 16,
            "messages": [{"role": role, "content": "hi"}],
        })
    }
}

#[test]
fn openai_chat_request_rejects_unknown_role() {
    let engine = TranslationEngine::default();
    let body = single_message_request(WireFormat::OpenAiChat, "api");
    match engine.translate_request(
        WireFormat::OpenAiChat,
        WireFormat::OpenAiChat,
        &body,
        &TranslationPolicy::default(),
    ) {
        Ok(output) => panic!("unknown role must be rejected, got Ok: {output:?}"),
        Err(err) => {
            assert_eq!(err.kind(), "InvalidValue");
            assert!(
                err.to_string().contains("api"),
                "error should name the offending value: {err}"
            );
        }
    }
}

#[test]
fn openai_responses_request_rejects_unknown_role() {
    let engine = TranslationEngine::default();
    let body = single_message_request(WireFormat::OpenAiResponses, "api");
    match engine.translate_request(
        WireFormat::OpenAiResponses,
        WireFormat::OpenAiChat,
        &body,
        &TranslationPolicy::default(),
    ) {
        Ok(output) => panic!("unknown role must be rejected, got Ok: {output:?}"),
        Err(err) => assert_eq!(err.kind(), "InvalidValue"),
    }
}

#[test]
fn anthropic_request_rejects_unknown_role() {
    let engine = TranslationEngine::default();
    let body = single_message_request(WireFormat::AnthropicMessages, "api");
    match engine.translate_request(
        WireFormat::AnthropicMessages,
        WireFormat::OpenAiChat,
        &body,
        &TranslationPolicy::default(),
    ) {
        Ok(output) => panic!("unknown role must be rejected, got Ok: {output:?}"),
        Err(err) => assert_eq!(err.kind(), "InvalidValue"),
    }
}

// Codex/cross-format safety: a known (if legacy) role such as OpenAI's
// `function` must NOT be rejected — it keeps its historical coercion to
// `user`. Only genuinely-unknown strings are rejected.
#[test]
fn openai_chat_request_accepts_legacy_function_role() {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4o",
        "messages": [{"role": "function", "name": "lookup", "content": "ok"}],
    });
    match engine.translate_request(
        WireFormat::OpenAiChat,
        WireFormat::OpenAiChat,
        &body,
        &TranslationPolicy::default(),
    ) {
        Ok(_) => {}
        Err(err) => panic!("known legacy role must be accepted, got error: {err}"),
    }
}

// When all tools are dropped during Responses→Chat translation, tool_choice must
// also be omitted — emitting tool_choice without tools causes upstream 400s.
#[test]
fn responses_to_chat_drops_tool_choice_when_all_tools_unsupported() -> TestResult {
    let engine = TranslationEngine::default();
    // Only anonymous Anthropic-style tools, which Chat Completions cannot represent.
    let body = json!({
        "model": "gpt-4",
        "input": "do something",
        "tools": [{"description": "mystery", "input_schema": {}}],
        "tool_choice": "required"
    });
    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;
    assert!(
        output.get("tools").is_none(),
        "tools must be absent when all tools are dropped"
    );
    assert!(
        output.get("tool_choice").is_none(),
        "tool_choice must be absent when tools are dropped"
    );
    Ok(())
}

// When supported tools survive translation, tool_choice must be preserved alongside them.
#[test]
fn responses_to_chat_preserves_tool_choice_when_tools_survive() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4",
        "input": "run it",
        "tools": [{
            "type": "function",
            "id": "exec",
            "description": "Run a command.",
            "inputSchema": {
                "jsonSchema": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"]
                }
            }
        }],
        "tool_choice": "required"
    });
    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;
    assert!(output.get("tools").is_some(), "tools must be present");
    assert_eq!(
        output["tool_choice"], "required",
        "tool_choice must be preserved with tools"
    );
    Ok(())
}

// Responses requires function-call arguments to be a JSON-encoded string.
#[test]
fn anthropic_tool_use_encodes_responses_arguments_as_json_string() -> TestResult {
    let engine = TranslationEngine::default();
    let raw_id = "functions.list_skills:0";
    let body = json!({
        "model": "claude-sonnet",
        "messages": [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": [{
                    "type": "tool_use",
                    "id": sanitize_anthropic_tool_use_id(raw_id),
                    "name": "get_weather",
                    "input": {"city": "SF"}
                }]
            }
        ],
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        "max_tokens": 64
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    let call = output["input"]
        .as_array()
        .and_then(|items| items.iter().find(|item| item["type"] == "function_call"))
        .ok_or("expected a function_call input item")?;
    let arguments = call["arguments"]
        .as_str()
        .ok_or("function_call arguments must be a JSON string")?;
    assert_eq!(call["call_id"], raw_id);
    assert_eq!(
        serde_json::from_str::<Value>(arguments)?,
        json!({"city": "SF"})
    );
    Ok(())
}

// Anthropic private thinking has no valid representation in Responses input.
#[test]
fn anthropic_thinking_is_dropped_from_responses_input() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-sonnet",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "read foo.py"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "private chain of thought", "signature": "sig"},
                {"type": "text", "text": "Reading it."},
                {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "foo.py"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "print(1)"}
            ]}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    let input = output["input"]
        .as_array()
        .ok_or("Responses input should be an array")?;
    assert!(input.iter().all(|item| item["type"] != "reasoning"));
    assert!(!json_contains_content_type(&output, "reasoning_text"));
    assert!(!output.to_string().contains("private chain of thought"));
    assert!(input.iter().any(|item| item["type"] == "function_call"));
    assert!(
        input
            .iter()
            .any(|item| item["type"] == "function_call_output")
    );
    Ok(())
}

// Verifies a flat Responses `input_file` decodes instead of being dropped.
//
// The Responses wire carries `file_data`/`filename` directly on the block, while
// `decode_file_source` read a direct `file_id` but not a direct `file_data`, so a
// Responses file fell through to `FileSource::Raw`. Chat's raw file encoder maps
// only Anthropic `document` blocks and returns `None` otherwise -- so the file did
// not merely lose its filename, it vanished from the request entirely.
#[test]
fn responses_flat_file_data_survives_into_chat() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-5.4-mini",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "read this"},
                {
                    "type": "input_file",
                    "file_data": "JVBERi0xLjQK",
                    "filename": "report.pdf"
                }
            ]
        }]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    let content = output["messages"][0]["content"]
        .as_array()
        .ok_or("Chat content should be an array")?;
    let file = content
        .iter()
        .find(|block| block["type"] == "file")
        .ok_or("the file must survive into Chat, not be dropped as unmappable raw")?;
    assert_eq!(file["file"]["file_data"], "JVBERi0xLjQK");
    assert_eq!(file["file"]["filename"], "report.pdf");
    Ok(())
}

#[test]
fn openai_invalid_text_file_data_is_rejected_by_anthropic() {
    let engine = TranslationEngine::default();
    for (file_data, expected_message) in [
        ("%%%", "invalid base64 text document"),
        ("/w==", "text document must be UTF-8"),
    ] {
        let cases = [
            (
                WireFormat::OpenAiChat,
                json!({
                    "model": "route",
                    "messages": [{
                        "role": "user",
                        "content": [{
                            "type": "file",
                            "file": {"file_data": file_data, "filename": "notes.txt"}
                        }]
                    }]
                }),
            ),
            (
                WireFormat::OpenAiResponses,
                json!({
                    "model": "route",
                    "input": [{
                        "type": "message",
                        "role": "user",
                        "content": [{
                            "type": "input_file",
                            "file_data": file_data,
                            "filename": "notes.txt"
                        }]
                    }]
                }),
            ),
        ];

        for (source, body) in cases {
            let error = engine
                .translate_request(
                    source,
                    WireFormat::AnthropicMessages,
                    &body,
                    &TranslationPolicy::default(),
                )
                .expect_err("invalid text file data must be rejected");
            match error {
                TranslationError::InvalidValue { path, message } => {
                    assert_eq!(path, "file_data", "{source:?}");
                    assert_eq!(message, expected_message, "{source:?}");
                }
                other => {
                    panic!("expected InvalidValue for {source:?} {file_data:?}, got {other:?}")
                }
            }
        }
    }
}

#[test]
fn openai_unsupported_file_media_type_is_rejected_by_anthropic() {
    let engine = TranslationEngine::default();
    let file_data = "data:image/png;base64,aGVsbG8=";
    let cases = [
        (
            WireFormat::OpenAiChat,
            json!({
                "model": "route",
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "file",
                        "file": {"file_data": file_data, "filename": "image.png"}
                    }]
                }]
            }),
        ),
        (
            WireFormat::OpenAiResponses,
            json!({
                "model": "route",
                "input": [{
                    "type": "message",
                    "role": "user",
                    "content": [{
                        "type": "input_file",
                        "file_data": file_data,
                        "filename": "image.png"
                    }]
                }]
            }),
        ),
    ];

    for (source, body) in cases {
        let error = engine
            .translate_request(
                source,
                WireFormat::AnthropicMessages,
                &body,
                &TranslationPolicy::default(),
            )
            .expect_err("unsupported document media type must be rejected");
        match error {
            TranslationError::LossyConversion(message) => {
                assert_eq!(
                    message, "Anthropic requires PDF or plain-text documents",
                    "{source:?}"
                );
            }
            other => panic!("expected LossyConversion for {source:?}, got {other:?}"),
        }
    }
}

#[test]
fn responses_file_without_source_is_rejected_by_anthropic() {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "route",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_file", "filename": "notes.txt"}]
        }]
    });

    let error = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )
        .expect_err("file without data, ID, or URL must be rejected");
    match error {
        TranslationError::LossyConversion(message) => {
            assert_eq!(message, "unsupported Anthropic document source");
        }
        other => panic!("expected LossyConversion, got {other:?}"),
    }
}

// Verifies parallel tool calls serialize as adjacent call/output pairs so
// upstreams that resolve tool outputs by adjacency match the right call.
#[test]
fn responses_parallel_tool_calls_pair_with_their_outputs() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy {
        preservation: switchyard_translation::PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    };
    let body = json!({
        "model": "gpt-5",
        "input": [
            {"type": "message", "role": "user", "content": "Inspect"},
            {"type": "function_call", "name": "shell", "call_id": "call-a", "arguments": "{}"},
            {"type": "function_call", "name": "shell", "call_id": "call-b", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call-a", "output": "a"},
            {"type": "function_call_output", "call_id": "call-b", "output": "b"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            &body,
            &policy,
        )?
        .body;

    let input = output["input"].as_array().ok_or("input is not an array")?;
    let pairs = input
        .iter()
        .filter_map(|item| Some((item["type"].as_str()?, item["call_id"].as_str()?)))
        .collect::<Vec<_>>();
    assert_eq!(
        pairs,
        vec![
            ("function_call", "call-a"),
            ("function_call_output", "call-a"),
            ("function_call", "call-b"),
            ("function_call_output", "call-b"),
        ]
    );
    Ok(())
}

#[test]
fn responses_tool_images_follow_all_parallel_chat_results() -> TestResult {
    let image = "https://example.com/chart.png";
    let body = json!({"model": "route", "input": [
        {"type": "function_call", "name": "chart", "call_id": "a", "arguments": "{}"},
        {"type": "function_call", "name": "summary", "call_id": "b", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "a", "output": [
            {"type": "input_text", "text": "Chart ready"},
            {"type": "input_image", "image_url": image}
        ]},
        {"type": "function_call_output", "call_id": "b", "output": "Sales rose"},
        {"type": "message", "role": "user", "content": "Explain the trend"}
    ]});

    let chat = TranslationEngine::default()
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;
    let messages = chat["messages"].as_array().unwrap();
    assert_eq!(messages[0]["tool_calls"][0]["id"], "a");
    assert_eq!(messages[0]["tool_calls"][1]["id"], "b");
    assert_eq!(
        &messages[1..],
        &[
            json!({"role": "tool", "tool_call_id": "a", "content": "Chart ready"}),
            json!({"role": "tool", "tool_call_id": "b", "content": "Sales rose"}),
            json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}}]}),
            json!({"role": "user", "content": "Explain the trend"}),
        ]
    );
    Ok(())
}

#[test]
fn responses_codex_compaction_trigger_survives_round_trip() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-5",
        "input": [
            {"type": "message", "role": "user", "content": "Continue"},
            {"type": "compaction_trigger"}
        ],
        "stream": true
    });
    for policy in [TranslationPolicy::default(), normalized_policy()] {
        let request = engine
            .decode_request(WireFormat::OpenAiResponses, &body, &policy)?
            .request;
        assert!(request.is_compaction);
        assert!(!request.has_compaction);
        let output = engine.encode_request(WireFormat::OpenAiResponses, &request, &policy)?;
        assert_eq!(output.body["input"][1], body["input"][1]);
        for target in [
            WireFormat::OpenAiChat,
            WireFormat::AnthropicMessages,
            WireFormat::AmazonConverse,
        ] {
            assert!(matches!(
                engine.encode_request(target, &request, &policy),
                Err(TranslationError::UnsupportedTranslation { .. })
            ));
        }
    }
    Ok(())
}

// Codex drives GPT-5 models with freeform ("custom") tools. Through a Responses upstream the
// definition must go out verbatim and the replayed history must keep `custom_tool_call` items
// with their raw `input`; through a chat upstream the tool degrades to a single-argument function.
#[test]
fn responses_request_round_trips_custom_tools_and_custom_tool_calls() -> TestResult {
    let engine = TranslationEngine::default();
    let custom_tool = json!({
        "type": "custom",
        "name": "exec",
        "description": "Runs a shell command.",
        "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.*/"}
    });
    let body = json!({
        "model": "gpt-5.6-luna",
        "input": [
            {"type": "message", "role": "user", "content": "List files"},
            {"type": "custom_tool_call", "call_id": "call_1", "name": "exec", "input": "ls -la"},
            {"type": "custom_tool_call_output", "call_id": "call_1", "output": "README.md"}
        ],
        "tools": [
            custom_tool,
            {"type": "function", "name": "update_plan", "description": "Plan", "parameters": {"type": "object"}}
        ]
    });
    let policy = TranslationPolicy {
        preservation: switchyard_translation::PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    };

    let same = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            &body,
            &policy,
        )?
        .body;
    let tools = same["tools"].as_array().ok_or("tools should be an array")?;
    assert!(
        tools.iter().any(|tool| tool == &custom_tool),
        "custom tool must be re-emitted verbatim: {tools:?}"
    );
    let input = same["input"].as_array().ok_or("input should be an array")?;
    let call = input
        .iter()
        .find(|item| item["type"] == "custom_tool_call")
        .ok_or("history must keep the custom_tool_call")?;
    assert_eq!(call["name"], "exec");
    assert_eq!(call["call_id"], "call_1");
    assert_eq!(call["input"], "ls -la");
    assert!(call.get("arguments").is_none(), "{call}");
    let output = input
        .iter()
        .find(|item| item["type"] == "custom_tool_call_output")
        .ok_or("history must keep the custom_tool_call_output")?;
    assert_eq!(output["call_id"], "call_1");

    let chat = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;
    let exec = chat["tools"]
        .as_array()
        .ok_or("chat tools should be an array")?
        .iter()
        .find(|tool| tool["function"]["name"] == "exec")
        .ok_or("chat upstream should still see the tool")?;
    assert_eq!(
        exec["function"]["parameters"]["required"],
        json!(["input"]),
        "{exec}"
    );
    Ok(())
}

#[test]
fn forced_custom_tool_choice_translates_to_named_tool() -> TestResult {
    let engine = TranslationEngine::default();
    for stream in [false, true] {
        let body = json!({
            "model": "route",
            "input": "Use optional_lookup.",
            "tools": [
                {"type": "custom", "name": "required_lookup", "format": {"type": "text"}},
                {"type": "function", "name": "optional_lookup", "parameters": {"type": "object"}}
            ],
            "tool_choice": {"type": "custom", "name": "required_lookup"},
            "stream": stream
        });
        for (target, expected) in [
            (
                WireFormat::AmazonConverse,
                json!({"tool":{"name":"required_lookup"}}),
            ),
            (
                WireFormat::OpenAiChat,
                json!({"type": "function", "function": {"name": "required_lookup"}}),
            ),
            (
                WireFormat::AnthropicMessages,
                json!({"type": "tool", "name": "required_lookup"}),
            ),
        ] {
            let output = engine.translate_request(
                WireFormat::OpenAiResponses,
                target,
                &body,
                &TranslationPolicy::default(),
            )?;
            if target == WireFormat::AmazonConverse {
                assert_eq!(output.body["toolConfig"]["toolChoice"], expected);
                assert!(output.body.get("stream").is_none());
            } else {
                assert_eq!(output.body["tool_choice"], expected, "{target:?}");
                assert_eq!(output.body["stream"].as_bool().unwrap_or(false), stream);
            }
        }
    }
    Ok(())
}

#[test]
fn forced_custom_tool_choice_survives_responses_rebuild() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    let body = json!({
        "model": "route",
        "input": "Use optional_lookup.",
        "tools": [
            {"type": "custom", "name": "required_lookup", "format": {"type": "text"}},
            {"type": "function", "name": "optional_lookup", "parameters": {"type": "object"}}
        ],
        "tool_choice": {"type": "custom", "name": "required_lookup"}
    });
    let mut request = engine
        .decode_request(WireFormat::OpenAiResponses, &body, &policy)?
        .request;
    request
        .messages
        .push(Message::text(Role::User, "Check the result."));
    let output = engine.encode_request(WireFormat::OpenAiResponses, &request, &policy)?;
    assert_eq!(output.body["tool_choice"], body["tool_choice"]);
    assert_eq!(output.body["tools"][0], body["tools"][0]);

    request.tool_choice = Some(switchyard_protocol::ToolChoice::Tool {
        name: "optional_lookup".into(),
    });
    let output = engine.encode_request(WireFormat::OpenAiResponses, &request, &policy)?;
    assert_eq!(
        output.body["tool_choice"],
        json!({"type": "function", "name": "optional_lookup"})
    );
    Ok(())
}

// Codex sends GPT-5 requests in the Responses-lite shape: no top-level `tools`, empty
// `instructions`, the tool definitions inside `input[0]` as an `additional_tools` developer
// item, and the base instructions as a developer message. Those definitions are the request's
// tools, the item must not leak into the conversation, and a Responses upstream must receive
// the request in the same shape.
#[test]
fn responses_lite_additional_tools_item_is_the_tool_list() -> TestResult {
    let engine = TranslationEngine::default();
    let tools = json!([
        {"type": "custom", "name": "exec", "description": "Run JS.",
         "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.*/"}},
        {"type": "function", "name": "update_plan", "description": "Plan",
         "parameters": {"type": "object", "properties": {}}}
    ]);
    let body = json!({
        "model": "gpt-5.6-luna-switchyard",
        "instructions": "",
        "input": [
            {"type": "additional_tools", "role": "developer", "tools": tools},
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "You are Codex."}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "List files"}]},
            {"type": "custom_tool_call", "call_id": "call_1", "name": "exec", "input": "ls"},
            {"type": "custom_tool_call_output", "call_id": "call_1", "output": "README.md"}
        ],
        "stream": true
    });
    let policy = TranslationPolicy {
        preservation: switchyard_translation::PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    };

    let decoded = engine.decode_request(WireFormat::OpenAiResponses, &body, &policy)?;
    let names = decoded
        .request
        .tools
        .iter()
        .filter_map(|tool| tool.function().map(|tool| tool.name.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(names, vec!["exec", "update_plan"]);
    assert!(
        !decoded.request.messages.iter().any(|message| {
            message
                .content
                .iter()
                .any(|block| matches!(block, switchyard_protocol::ContentBlock::Unknown { .. }))
        }),
        "the additional_tools item must not become a conversation message"
    );

    let same = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            &body,
            &policy,
        )?
        .body;
    assert!(same.get("tools").is_none(), "{same}");
    let input = same["input"].as_array().ok_or("input should be an array")?;
    assert_eq!(input[0]["type"], "additional_tools");
    assert_eq!(input[0]["role"], "developer");
    assert_eq!(input[0]["tools"], tools);
    assert!(
        input
            .iter()
            .skip(1)
            .all(|item| item["type"] != "additional_tools"),
        "{same}"
    );
    assert!(
        input
            .iter()
            .any(|item| item["type"] == "custom_tool_call" && item["input"] == "ls"),
        "{same}"
    );

    let chat = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;
    let chat_tools = chat["tools"]
        .as_array()
        .ok_or("chat tools should be an array")?;
    let chat_names = chat_tools
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap_or_default())
        .collect::<Vec<_>>();
    assert_eq!(chat_names, vec!["exec", "update_plan"]);
    let messages = chat["messages"]
        .as_array()
        .ok_or("messages should be an array")?;
    assert!(
        !messages
            .iter()
            .any(|message| message["content"].to_string().contains("additional_tools")),
        "{chat}"
    );
    Ok(())
}

/// A lite request whose whole conversation is one user text still carries its tools: the
/// encoder widens the string `input` to an array so the `additional_tools` item has a place.
#[test]
fn responses_lite_additional_tools_survive_a_single_text_input() -> TestResult {
    let engine = TranslationEngine::default();
    let tools = json!([
        {"type": "custom", "name": "exec", "description": "Run a shell command.",
         "format": {"type": "text"}}
    ]);
    let body = json!({
        "model": "gpt-5.6-luna-switchyard",
        "instructions": "",
        "input": [
            {"type": "additional_tools", "role": "developer", "tools": tools},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "List files"}]}
        ]
    });
    let policy = TranslationPolicy {
        preservation: switchyard_translation::PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    };

    let same = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            &body,
            &policy,
        )?
        .body;
    assert!(same.get("tools").is_none(), "{same}");
    let input = same["input"]
        .as_array()
        .ok_or("input must be an array when tools ride inside it")?;
    assert_eq!(input[0]["type"], "additional_tools");
    assert_eq!(input[0]["tools"], tools);
    assert_eq!(input.len(), 2, "{same}");
    assert_eq!(input[1]["role"], "user");
    assert_eq!(input[1]["content"], "List files");
    Ok(())
}

// Parallel freeform calls must pair with their `custom_tool_call_output` items the same way
// function calls do (#664), so upstreams that resolve outputs by adjacency see call, output,
// call, output.
#[test]
fn responses_parallel_custom_tool_calls_pair_with_their_outputs() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = TranslationPolicy {
        preservation: switchyard_translation::PreservationPolicy::Disabled,
        ..TranslationPolicy::default()
    };
    let body = json!({
        "model": "gpt-5.6-luna",
        "tools": [{"type": "custom", "name": "exec", "description": "Run.", "format": {"type": "text"}}],
        "input": [
            {"type": "message", "role": "user", "content": "Inspect"},
            {"type": "custom_tool_call", "name": "exec", "call_id": "call-a", "input": "ls"},
            {"type": "custom_tool_call", "name": "exec", "call_id": "call-b", "input": "pwd"},
            {"type": "custom_tool_call_output", "call_id": "call-a", "output": "a"},
            {"type": "custom_tool_call_output", "call_id": "call-b", "output": "b"}
        ]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            &body,
            &policy,
        )?
        .body;

    let input = output["input"].as_array().ok_or("input is not an array")?;
    let pairs = input
        .iter()
        .filter_map(|item| Some((item["type"].as_str()?, item["call_id"].as_str()?)))
        .collect::<Vec<_>>();
    assert_eq!(
        pairs,
        vec![
            ("custom_tool_call", "call-a"),
            ("custom_tool_call_output", "call-a"),
            ("custom_tool_call", "call-b"),
            ("custom_tool_call_output", "call-b"),
        ]
    );
    Ok(())
}

// Verifies Chat image and file parts encode as wire-valid Responses input parts,
// not serialized IR enums (image_url must be a string and file fields must be flat).
#[test]
fn openai_chat_image_and_file_parts_translate_to_valid_responses_input() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "gpt-4o",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe these."},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,YQ==", "detail": "high"}
                },
                {"type": "file", "file": {"file_id": "file_123"}},
                {
                    "type": "file",
                    "file": {"file_data": "ZG9jdW1lbnQ=", "filename": "report.pdf"}
                }
            ]
        }]
    });

    let output = engine
        .translate_request(
            WireFormat::OpenAiChat,
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;

    assert_eq!(
        output["input"][0]["content"],
        json!([
            {"type": "input_text", "text": "Describe these."},
            {
                "type": "input_image",
                "image_url": "data:image/png;base64,YQ==",
                "detail": "high"
            },
            {"type": "input_file", "file_id": "file_123"},
            {
                "type": "input_file",
                "file_data": "ZG9jdW1lbnQ=",
                "filename": "report.pdf"
            }
        ])
    );
    Ok(())
}

// Verifies Anthropic base64 media becomes valid OpenAI image and file parts.
#[test]
fn inline_image_and_pdf_survive_translation_between_formats() -> TestResult {
    let engine = TranslationEngine::default();
    let body = json!({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 64,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "aW1hZ2U="
                    }
                },
                {
                    "type": "document",
                    "title": "report.pdf",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "ZG9jdW1lbnQ="
                    }
                }
            ]
        }]
    });

    let converse = json!({"messages":[{"role":"user","content":[
        {"text":"What is this?"},
        {"image":{"format":"png","source":{"bytes":"aW1hZ2U="}}},
        {"document":{"format":"pdf","name":"report","source":{"bytes":"ZG9jdW1lbnQ="}}}
    ]}]});
    for target in [
        WireFormat::OpenAiChat,
        WireFormat::OpenAiResponses,
        WireFormat::AnthropicMessages,
    ] {
        let wire = engine.translate_request(
            WireFormat::AmazonConverse,
            target,
            &converse,
            &normalized_policy(),
        )?;
        if target == WireFormat::AnthropicMessages {
            assert_eq!(wire.body["messages"], body["messages"]);
        }
        let rebuilt = engine.translate_request(
            target,
            WireFormat::AmazonConverse,
            &wire.body,
            &normalized_policy(),
        )?;
        assert_eq!(rebuilt.body["messages"], converse["messages"], "{target:?}");
    }
    for policy in [TranslationPolicy::default(), normalized_policy()] {
        let mut files = Vec::new();
        for target in [WireFormat::OpenAiChat, WireFormat::OpenAiResponses] {
            let output = engine
                .translate_request(WireFormat::AnthropicMessages, target, &body, &policy)?
                .body;
            let content = if target == WireFormat::OpenAiChat {
                &output["messages"][0]["content"]
            } else {
                &output["input"][0]["content"]
            };
            if target == WireFormat::OpenAiChat {
                assert_eq!(content[0], json!({"type": "text", "text": "What is this?"}));
                assert_eq!(
                    content[1]["image_url"]["url"],
                    "data:image/png;base64,aW1hZ2U="
                );
                assert_eq!(content[2]["type"], "file");
                files.push(content[2]["file"].clone());
            } else {
                assert_eq!(
                    content[0],
                    json!({"type": "input_text", "text": "What is this?"})
                );
                assert_eq!(content[1]["image_url"], "data:image/png;base64,aW1hZ2U=");
                assert_eq!(content[2]["type"], "input_file");
                let mut file = content[2].clone();
                file.as_object_mut()
                    .ok_or("file must be an object")?
                    .remove("type");
                files.push(file);
            }
            let restored = engine
                .translate_request(
                    target,
                    WireFormat::AnthropicMessages,
                    &output,
                    &normalized_policy(),
                )?
                .body;
            assert_eq!(
                restored["messages"][0]["content"],
                body["messages"][0]["content"]
            );
        }
        let expected_file = json!({
            "file_data": "data:application/pdf;base64,ZG9jdW1lbnQ=",
            "filename": "report.pdf"
        });
        assert_eq!(files, vec![expected_file.clone(), expected_file]);
    }
    Ok(())
}

// Verifies tool-result image and file content survives translation in both directions between
// Anthropic Messages and OpenAI Responses.
#[test]
fn tool_result_media_survives_anthropic_and_responses_translation() -> TestResult {
    let engine = TranslationEngine::default();
    let image = json!({
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}
    });
    let document = json!({
        "type": "document",
        "title": "report.pdf",
        "source": {"type": "base64", "media_type": "application/pdf", "data": "ZG9jdW1lbnQ="}
    });
    let anthropic_request = |content: Value| {
        json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 32,
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "capture", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": content}
                ]}
            ]
        })
    };
    let to_responses = |body: &Value| -> TestResult<Value> {
        let output = engine
            .translate_request(
                WireFormat::AnthropicMessages,
                WireFormat::OpenAiResponses,
                body,
                &TranslationPolicy::default(),
            )?
            .body;
        Ok(output["input"][1]["output"].clone())
    };

    // Anthropic -> Responses: typed parts, an image-only result, and unchanged plain text.
    assert_eq!(
        to_responses(&anthropic_request(json!([
            {"type": "text", "text": "media attached"},
            image,
            document,
            {"type":"document","source":{"type":"url","url":"https://example.com/report.pdf"}}
        ])))?,
        json!([
            {"type": "input_text", "text": "media attached"},
            {"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="},
            {"type": "input_file", "file_data": "data:application/pdf;base64,ZG9jdW1lbnQ=", "filename": "report.pdf"},
            {"type":"input_file","file_url":"https://example.com/report.pdf"}
        ])
    );
    assert_eq!(
        to_responses(&anthropic_request(json!([image])))?,
        json!([{"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="}])
    );
    assert_eq!(
        to_responses(&anthropic_request(json!("plain")))?,
        json!("plain")
    );

    // Responses -> Anthropic: typed blocks instead of one JSON string.
    let body = json!({
        "model": "gpt-5.2",
        "input": [
            {"type": "function_call", "call_id": "call_1", "name": "capture", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": [
                {"type": "input_text", "text": "media attached"},
                {"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U=", "detail": "low"},
                {"type": "input_file", "file_url": "https://example.com/notes.txt"},
                {
                    "type": "input_file",
                    "file_data": "data:application/pdf;base64,ZG9jdW1lbnQ=",
                    "filename": "report.pdf"
                }
            ]}
        ]
    });
    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::AnthropicMessages,
            &body,
            &TranslationPolicy::default(),
        )?
        .body;
    let result = &output["messages"][1]["content"][0];
    assert_eq!(result["type"], "tool_result");
    assert_eq!(result["tool_use_id"], "call_1");
    assert_eq!(
        result["content"],
        json!([
            {"type": "text", "text": "media attached"},
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}
            },
            {"type": "text", "text": "Filename: notes.txt\nURL: https://example.com/notes.txt"},
            {
                "type": "document",
                "title": "report.pdf",
                "source": {"type": "base64", "media_type": "application/pdf", "data": "ZG9jdW1lbnQ="}
            }
        ])
    );
    Ok(())
}

// Verifies Responses tool outputs answering calls held behind `previous_response_id` stay
// tool results, so a user-turn classifier does not treat them as a new user message, and
// re-encode with their original item types.
#[test]
fn responses_stored_tool_outputs_stay_tool_results() -> TestResult {
    let engine = TranslationEngine::default();
    let outputs = json!([
        {"type": "function_call_output", "call_id": "call_weather", "output": "sunny"},
        {"type": "custom_tool_call_output", "call_id": "call_shell", "output": "README.md"}
    ]);
    let body = json!({
        "model": "gpt-5.2",
        "previous_response_id": "resp_1",
        "input": outputs
    });

    let request = engine
        .decode_request(
            WireFormat::OpenAiResponses,
            &body,
            &TranslationPolicy::default(),
        )?
        .request;
    let tool_call_ids = request
        .messages
        .iter()
        .flat_map(|message| &message.content)
        .map(|block| match block {
            ContentBlock::ToolResult(result) => Ok(result.tool_call_id.as_str()),
            other => Err(format!("expected a tool result, got {other:?}")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(tool_call_ids, ["call_weather", "call_shell"]);

    let output = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            &body,
            &normalized_policy(),
        )?
        .body;
    assert_eq!(output["input"], outputs);
    Ok(())
}

#[test]
fn chat_tool_images_survive_normalization_and_responses_translation() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    let image_url = "data:image/png;base64,aGVsbG8=";
    let body = json!({"model": "route", "messages": [
        {"role": "user", "content": "Read the screenshot."},
        {"role": "assistant", "tool_calls": [{"id": "shot", "type": "function",
         "function": {"name": "screenshot", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "shot", "content": [
            {"type": "text", "text": "Screenshot follows"},
            {"type": "image_url", "image_url": {"url": image_url}}
        ]}
    ]});
    let request = engine
        .decode_request(WireFormat::OpenAiChat, &body, &policy)?
        .request;
    let ContentBlock::ToolResult(result) = &request.messages[2].content[0] else {
        panic!("expected a normalized tool result");
    };
    assert!(matches!(result.content[1], ContentBlock::Image { .. }));
    let encoded = engine.encode_request(WireFormat::OpenAiResponses, &request, &policy)?;
    let output = encoded.body["input"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "function_call_output")
        .unwrap();
    assert_eq!(output["call_id"], "shot");
    assert_eq!(output["output"][0]["text"], "Screenshot follows");
    assert_eq!(output["output"][1]["image_url"], image_url);
    assert_eq!(output["output"][1]["type"], "input_image");
    Ok(())
}

#[test]
fn anthropic_pdf_titles_produce_openai_filenames_and_converse_names() -> TestResult {
    let engine = TranslationEngine::default();
    for (title, filename, name) in [
        (None, "document.pdf", "document"),
        (Some(""), "document.pdf", "document"),
        (Some("   "), "document.pdf", "document"),
        (Some("Invoice"), "Invoice.pdf", "Invoice"),
        (Some("invoice.v2"), "invoice.v2.pdf", "invoice v2"),
        (Some("invoice.pdf"), "invoice.pdf", "invoice"),
        (Some("invoice.PDF"), "invoice.PDF", "invoice"),
    ] {
        let mut document = json!({"type": "document", "source": {
            "type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"
        }});
        if let Some(title) = title {
            document["title"] = json!(title);
        }
        let body = json!({"model": "route", "max_tokens": 64, "messages": [{
            "role": "user", "content": [{"type": "text", "text": "Read this invoice"}, document]
        }]});
        let converse = engine.translate_request(
            WireFormat::AnthropicMessages,
            WireFormat::AmazonConverse,
            &body,
            &normalized_policy(),
        )?;
        assert_eq!(
            converse.body["messages"][0]["content"][1]["document"]["name"],
            name
        );
        for policy in [TranslationPolicy::default(), normalized_policy()] {
            for target in [WireFormat::OpenAiChat, WireFormat::OpenAiResponses] {
                let output = engine
                    .translate_request(WireFormat::AnthropicMessages, target, &body, &policy)?
                    .body;
                let file = if target == WireFormat::OpenAiChat {
                    &output["messages"][0]["content"][1]["file"]
                } else {
                    &output["input"][0]["content"][1]
                };
                assert_eq!(file["filename"], filename, "{title:?}, {target:?}");
                assert_eq!(
                    file["file_data"],
                    "data:application/pdf;base64,JVBERi0xLjQK"
                );
            }
            let native = engine
                .translate_request(
                    WireFormat::AnthropicMessages,
                    WireFormat::AnthropicMessages,
                    &body,
                    &policy,
                )?
                .body;
            assert_eq!(native["messages"], body["messages"]);
        }
    }
    Ok(())
}

#[test]
fn video_survives_judge_rebuild_and_cross_format_translation() -> TestResult {
    for (format, part, source) in [
        (
            WireFormat::OpenAiChat,
            json!({"type":"video_url","video_url":{"url":"https://example.com/clip.mp4"}}),
            MediaSource::Url {
                url: "https://example.com/clip.mp4".into(),
                media_type: None,
            },
        ),
        (
            WireFormat::OpenAiChat,
            json!({"type":"file","file":{"file_data":"https://example.com/opaque","format":"video/webm"}}),
            MediaSource::Url {
                url: "https://example.com/opaque".into(),
                media_type: Some("video/webm".into()),
            },
        ),
        (
            WireFormat::OpenAiChat,
            json!({"type":"file","file":{"file_data":"AQID","format":"video/mp4"}}),
            MediaSource::Base64 {
                data: "AQID".into(),
                media_type: Some("video/mp4".into()),
            },
        ),
        (
            WireFormat::OpenAiChat,
            json!({"type":"file","file":{"file_data":"data:video/webm;base64,AQID","format":"video/webm"}}),
            MediaSource::Base64 {
                data: "AQID".into(),
                media_type: Some("video/webm".into()),
            },
        ),
        (
            WireFormat::OpenAiResponses,
            json!({"type":"input_video","video_url":"https://example.com/opaque","media_type":"video/webm"}),
            MediaSource::Url {
                url: "https://example.com/opaque".into(),
                media_type: Some("video/webm".into()),
            },
        ),
        (
            WireFormat::AnthropicMessages,
            json!({"type":"video","source":{"type":"base64","media_type":"video/mp4","data":"AQID"}}),
            MediaSource::Base64 {
                data: "AQID".into(),
                media_type: Some("video/mp4".into()),
            },
        ),
    ] {
        let key = if format == WireFormat::OpenAiResponses {
            "input"
        } else {
            "messages"
        };
        let body =
            json!({"model":"video", "max_tokens":100, key:[{"role":"user","content":[part]}]});
        let mut request = decode_request(format, &body)?;
        assert_eq!(
            request.messages[0].content[0],
            ContentBlock::Video { source }
        );
        // Judges rebuild requests from normalized content without the original wire body.
        request.preservation = Default::default();
        let chat = encode_request(&request, WireFormat::OpenAiChat)?;
        assert_eq!(chat["messages"][0]["content"][0]["type"], "video_url");
        let rebuilt = decode_request(WireFormat::OpenAiChat, &chat)?;
        assert_eq!(rebuilt.messages, request.messages);
        for target in [WireFormat::OpenAiResponses, WireFormat::AnthropicMessages] {
            let output = encode_request(&rebuilt, target)?;
            assert_eq!(decode_request(target, &output)?.messages, request.messages);
        }
    }
    for id in ["file-123", "https://example.com/opaque"] {
        let body = json!({"model":"video", "messages":[{"role":"user","content":[
            {"type":"file","file":{"file_id":id,"format":"video/mp4"}}
        ]}]});
        let mut request = decode_request(WireFormat::OpenAiChat, &body)?;
        assert_eq!(
            request.messages[0].content[0],
            ContentBlock::File {
                source: FileSource::FileId(id.into())
            }
        );
        request.preservation = Default::default();
        for target in [WireFormat::OpenAiChat, WireFormat::OpenAiResponses] {
            let output = encode_request(&request, target)?;
            assert_eq!(decode_request(target, &output)?.messages, request.messages);
        }
        assert!(matches!(
            encode_request(&request, WireFormat::AnthropicMessages),
            Err(TranslationError::LossyConversion(_))
        ));
    }
    Ok(())
}

#[test]
fn openai_chat_decodes_nested_reasoning_effort_fallback() -> TestResult {
    let nested = json!({
        "model": "route",
        "messages": [{"role": "user", "content": "hello"}],
        "reasoning": {"effort": "high"}
    });
    let request = decode_request(WireFormat::OpenAiChat, &nested)?;
    assert_eq!(request.reasoning.effort.as_deref(), Some("high"));

    let responses = encode_request(&request, WireFormat::OpenAiResponses)?;
    assert_eq!(responses["reasoning"]["effort"], "high");

    let anthropic = encode_request(&request, WireFormat::AnthropicMessages)?;
    assert_eq!(anthropic["output_config"]["effort"], "high");

    // Top-level `reasoning_effort` takes precedence when both are present.
    let both = json!({
        "model": "route",
        "messages": [{"role": "user", "content": "hello"}],
        "reasoning_effort": "low",
        "reasoning": {"effort": "high"}
    });
    let request = decode_request(WireFormat::OpenAiChat, &both)?;
    assert_eq!(request.reasoning.effort.as_deref(), Some("low"));
    Ok(())
}

#[test]
fn openai_prompt_caching_translates_to_anthropic_unless_explicitly_disabled() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = normalized_policy();

    let cases = [
        (
            WireFormat::OpenAiResponses,
            json!({"model": "claude", "prompt_cache_key": "sess-1", "input": "hello"}),
            Some(json!({"type": "ephemeral"})),
        ),
        (
            WireFormat::OpenAiResponses,
            json!({
                "model": "claude",
                "prompt_cache_options": {"ttl": "12h"},
                "input": "hello"
            }),
            Some(json!({"type": "ephemeral", "ttl": "1h"})),
        ),
        (
            WireFormat::OpenAiResponses,
            json!({
                "model": "claude",
                "prompt_cache_key": "sess-1",
                "prompt_cache_options": {"mode": "explicit", "ttl": "12h"},
                "input": "hello"
            }),
            None,
        ),
        (
            WireFormat::OpenAiChat,
            json!({
                "model": "claude",
                "prompt_cache_retention": "24h",
                "messages": [{"role": "user", "content": "hello"}]
            }),
            Some(json!({"type": "ephemeral"})),
        ),
        (
            WireFormat::AnthropicMessages,
            json!({"model": "claude", "max_tokens": 64, "messages": [{"role": "user", "content": "hello"}]}),
            None,
        ),
        (
            WireFormat::AmazonConverse,
            json!({"messages": [{"role": "user", "content": [{"text": "hello"}]}]}),
            None,
        ),
    ];

    for (source, body, expected) in cases {
        let output = engine
            .translate_request(source, WireFormat::AnthropicMessages, &body, &policy)?
            .body;
        assert_eq!(output.get("cache_control"), expected.as_ref());
        assert!(output.get("prompt_cache_key").is_none());
    }
    Ok(())
}

#[test]
fn anthropic_messages_gates_injected_cache_control_on_anthropic_model() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = normalized_policy();

    for (source, body, expected) in [
        (
            WireFormat::OpenAiResponses,
            json!({"model": "nvidia/nvidia/nemotron-3.5-super-vl", "input": "hello"}),
            None,
        ),
        (
            WireFormat::OpenAiChat,
            json!({"model": "nvidia/nvidia/nemotron-3.5-super-vl", "messages": [{"role": "user", "content": "hello"}]}),
            None,
        ),
        (
            WireFormat::AnthropicMessages,
            json!({
                "model": "nvidia/nvidia/nemotron-3.5-super-vl",
                "max_tokens": 64,
                "cache_control": {"type": "ephemeral"},
                "messages": [{"role": "user", "content": "hello"}]
            }),
            Some(json!({"type": "ephemeral"})),
        ),
    ] {
        let output = engine
            .translate_request(source, WireFormat::AnthropicMessages, &body, &policy)?
            .body;
        assert_eq!(output.get("cache_control"), expected.as_ref());
    }
    Ok(())
}

#[test]
fn non_anthropic_formats_add_cache_control_for_anthropic_models_unless_disabled() -> TestResult {
    let engine = TranslationEngine::default();
    let default_policy = TranslationPolicy::default();

    for (source, target, body, expected) in [
        (
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            json!({"model": "anthropic/claude-sonnet-4.5", "input": "hello"}),
            Some(json!({"type": "ephemeral"})),
        ),
        (
            WireFormat::OpenAiChat,
            WireFormat::OpenAiChat,
            json!({"model": "claude-sonnet-4-5", "prompt_cache_options": {"ttl": "12h"}, "messages": [{"role": "user", "content": "hello"}]}),
            Some(json!({"type": "ephemeral", "ttl": "1h"})),
        ),
        (
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiChat,
            json!({"model": "anthropic/claude-sonnet-4.5", "input": "hello"}),
            Some(json!({"type": "ephemeral"})),
        ),
        (
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            json!({"model": "anthropic/claude-sonnet-4.5", "prompt_cache_options": {"mode": "explicit"}, "input": "hello"}),
            None,
        ),
        (
            WireFormat::OpenAiResponses,
            WireFormat::OpenAiResponses,
            json!({"model": "openai/gpt-5.4", "input": "hello"}),
            None,
        ),
        (
            WireFormat::OpenAiChat,
            WireFormat::OpenAiChat,
            json!({"model": "anthropic/claude-sonnet-4.5", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}]}),
            None,
        ),
        (
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiResponses,
            json!({"model": "anthropic/claude-sonnet-4.5", "max_tokens": 64, "cache_control": {"type": "ephemeral", "ttl": "1h"}, "messages": [{"role": "user", "content": "hello"}]}),
            Some(json!({"type": "ephemeral", "ttl": "1h"})),
        ),
        (
            WireFormat::AnthropicMessages,
            WireFormat::OpenAiResponses,
            json!({"model": "gpt-5.4", "max_tokens": 64, "cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": "hello"}]}),
            None,
        ),
    ] {
        let output = engine
            .translate_request(source, target, &body, &default_policy)?
            .body;
        assert_eq!(output.get("cache_control"), expected.as_ref());
    }

    let explicit_with_marker = json!({
        "model": "anthropic/claude-sonnet-4.5",
        "prompt_cache_options": {"mode": "explicit"},
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
        "messages": [{"role": "user", "content": "hello"}]
    });
    for target in [WireFormat::OpenAiChat, WireFormat::OpenAiResponses] {
        let output = engine
            .translate_request(
                WireFormat::OpenAiChat,
                target,
                &explicit_with_marker,
                &normalized_policy(),
            )?
            .body;
        assert_eq!(
            output["cache_control"],
            json!({"type": "ephemeral", "ttl": "1h"})
        );
    }

    let converse_claude = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::AmazonConverse,
            &json!({"model": "us.anthropic.claude-sonnet-4-6", "input": "hello"}),
            &normalized_policy(),
        )?
        .body;
    assert_eq!(
        converse_claude["additionalModelRequestFields"]["cache_control"],
        json!({"type": "ephemeral"})
    );
    let converse_other = engine
        .translate_request(
            WireFormat::OpenAiResponses,
            WireFormat::AmazonConverse,
            &json!({"model": "amazon.nova-pro-v1:0", "input": "hello"}),
            &normalized_policy(),
        )?
        .body;
    assert!(converse_other.get("additionalModelRequestFields").is_none());
    Ok(())
}

#[test]
fn inline_text_documents_preserve_citation_settings() -> TestResult {
    use WireFormat::{AmazonConverse as Converse, AnthropicMessages as Anthropic};

    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    let mut body = json!({
        "model": "route", "max_tokens": 32,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Summarize the report with citations."},
            {"type": "document", "title": "report.txt", "citations": {"enabled": true},
             "source": {"type": "text", "media_type": "text/plain",
                        "data": "The report lists 42 completed checks."}}
        ]}]
    });
    let mut converse = json!({"messages": [{"role": "user", "content": [
        {"text": "Summarize the report with citations."},
        {"document": {
            "name": "report", "format": "txt", "citations": {"enabled": true},
            "source": {"text": "The report lists 42 completed checks."}
        }}
    ]}]});
    let mut cached = body.clone();
    cached["messages"][0]["content"][1]["cache_control"] = json!({"type": "ephemeral"});
    let replay =
        engine.translate_request(Anthropic, Anthropic, &cached, &TranslationPolicy::default())?;
    assert_eq!(replay.body, cached);

    let mut request = engine.decode_request(Anthropic, &cached, &policy)?.request;
    assert_eq!(
        request,
        engine.decode_request(Anthropic, &body, &policy)?.request
    );
    let translated = engine.encode_request(Converse, &request, &policy)?;
    assert_eq!(translated.body["messages"], converse["messages"]);
    assert!(translated.diagnostics.is_empty());

    request.messages[0].content[0] = ContentBlock::Text {
        text: "Edited prompt".into(),
    };
    let rebuilt = engine.encode_request(Anthropic, &request, &policy)?;
    assert_eq!(
        rebuilt.body["messages"][0]["content"][1],
        body["messages"][0]["content"][1]
    );

    body["messages"][0]["content"][1]["citations"] = json!({});
    converse["messages"][0]["content"][1]["document"]["citations"] = json!({});
    for (source, input) in [(Anthropic, body), (Converse, converse)] {
        let decoded = engine.decode_request(source, &input, &policy)?;
        assert!(matches!(
            decoded.request.messages[0].content[1],
            ContentBlock::File {
                source: FileSource::FileData {
                    citations: None,
                    ..
                }
            }
        ));
    }
    Ok(())
}

#[test]
fn stop_sequences_follow_target_limits_and_loss_policy() -> TestResult {
    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    let strict = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..normalized_policy()
    };
    let chat = engine.translate_request(
        WireFormat::AmazonConverse,
        WireFormat::OpenAiChat,
        &json!({
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
            "inferenceConfig": {"stopSequences": []}
        }),
        &strict,
    )?;
    assert!(chat.body.get("stop").is_none());
    assert!(chat.diagnostics.is_empty());

    for (target, path, limit) in [
        (WireFormat::OpenAiChat, "/stop", 4),
        (
            WireFormat::AmazonConverse,
            "/inferenceConfig/stopSequences",
            2500,
        ),
        (WireFormat::OpenAiResponses, "/stop", 0),
    ] {
        let stops: Vec<_> = (0..=limit).map(|i| format!("END{i}")).collect();
        let body = json!({
            "model": "test", "max_tokens": 100, "stop_sequences": stops,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let mut request = engine
            .decode_request(WireFormat::AnthropicMessages, &body, &policy)?
            .request;
        assert_eq!(request.output.stop_sequences.as_ref(), Some(&stops));
        let encoded = engine.encode_request(target, &request, &policy)?;
        assert_eq!(encoded.diagnostics.len(), 1);
        assert_eq!(encoded.diagnostics[0].code, "lossy_conversion");
        if limit == 0 {
            assert!(encoded.body.pointer(path).is_none());
            assert!(encoded.body.get("stop_sequences").is_none());
        } else {
            assert_eq!(encoded.body.pointer(path), Some(&json!(&stops[..limit])));
        }
        assert!(matches!(
            engine.encode_request(target, &request, &strict),
            Err(TranslationError::LossyConversion(_))
        ));
        request.output.stop_sequences = Some(stops[..limit].to_vec());
        let exact = engine.encode_request(target, &request, &strict)?;
        assert!(exact.diagnostics.is_empty());
        if limit > 0 {
            assert_eq!(exact.body.pointer(path), encoded.body.pointer(path));
        }
    }
    Ok(())
}

#[test]
fn file_urls_use_the_path_for_inference_and_keep_the_original_url() -> TestResult {
    use WireFormat::{AnthropicMessages as Anthropic, OpenAiResponses as Responses};

    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    let strict = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..normalized_policy()
    };
    for (path, name) in [
        ("Q3%20Report.PDF?sig=xyz#page=2", Some("Q3 Report.PDF")),
        ("report.txt", Some("report.txt")),
        ("documents/12345?file=report.pdf", None),
        ("slides.pptx", Some("slides.pptx")),
        ("download.php", Some("download.php")),
        ("download.", None),
        ("report.pdf/", None),
    ] {
        let url = format!("https://example.com/{path}");
        let file = json!({"type":"input_file","file_url":url});
        let body = json!({"input":[{"role":"user","content":[file]}]});
        let request = engine.decode_request(Responses, &body, &policy)?.request;
        let ContentBlock::File {
            source:
                FileSource::FileUrl {
                    filename,
                    extensions,
                    ..
                },
        } = &request.messages[0].content[0]
        else {
            return Err("expected a file URL".into());
        };
        assert_eq!(filename.as_deref(), name);
        assert!(extensions.is_none());
        let rebuilt = engine.encode_request(Responses, &request, &strict)?;
        assert_eq!(rebuilt.body["input"][0]["content"][0], file);
        let translated = engine.encode_request(Anthropic, &request, &policy)?;
        let part = &translated.body["messages"][0]["content"][0];
        if name == Some("Q3 Report.PDF") {
            assert_eq!(part["source"], json!({"type":"url","url":url}));
            assert!(part.get("title").is_none());
            assert!(translated.diagnostics.is_empty());
        } else {
            let text = name.map_or_else(|| url.clone(), |n| format!("Filename: {n}\nURL: {url}"));
            assert_eq!(part, &json!({"type":"text","text":text}));
            assert_eq!(translated.diagnostics.len(), 1);
            assert!(matches!(
                engine.encode_request(Anthropic, &request, &strict),
                Err(TranslationError::LossyConversion(_))
            ));
        }
    }
    Ok(())
}

#[test]
fn anthropic_url_documents_preserve_options_and_report_losses() -> TestResult {
    use WireFormat::{
        AmazonConverse as Converse, AnthropicMessages as Anthropic, OpenAiChat as Chat,
        OpenAiResponses as Responses,
    };
    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    let strict = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..normalized_policy()
    };
    let opaque = "https://example.com/download/123?token=xyz";
    let pdf = "https://example.com/report.pdf";
    for (url, title, citations, context, filename, losses) in [
        (opaque, None, None, None, "file.pdf", 0),
        (pdf, Some("Budget.pdf"), Some(false), None, "Budget.pdf", 0),
        (pdf, Some("Some file"), None, None, "report.pdf", 0),
        (pdf, None, Some(true), None, "report.pdf", 1),
        (opaque, None, None, Some("Q3"), "file.pdf", 1),
        (
            opaque,
            Some("Budget"),
            Some(true),
            Some("Q3"),
            "Budget.pdf",
            2,
        ),
    ] {
        let mut doc = json!({"type":"document","source":{"type":"url","url":url}});
        if let Some(title) = title {
            doc["title"] = title.into();
        }
        if let Some(enabled) = citations {
            doc["citations"] = json!({"enabled":enabled});
        }
        if let Some(context) = context {
            doc["context"] = context.into();
        }
        let body =
            json!({"model":"route","max_tokens":32,"messages":[{"role":"user","content":[doc]}]});
        let request = engine.decode_request(Anthropic, &body, &policy)?.request;
        let rebuilt = engine.encode_request(Anthropic, &request, &strict)?;
        assert_eq!(rebuilt.body["messages"], body["messages"]);
        let output = engine.encode_request(Responses, &request, &policy)?;
        assert_eq!(
            output.body["input"][0]["content"][0],
            json!({"type":"input_file","file_url":url})
        );
        assert_eq!(output.diagnostics.len(), losses);
        assert_eq!(
            engine.encode_request(Responses, &request, &strict).is_err(),
            losses > 0
        );
        for target in [Chat, Converse] {
            let output = engine.encode_request(target, &request, &policy)?;
            let extra = context.map_or(String::new(), |c| format!("Context: {c}\n"));
            assert_eq!(
                output.body["messages"][0]["content"][0]["text"],
                format!("Filename: {filename}\n{extra}URL: {url}")
            );
            assert_eq!(output.diagnostics.len(), 1);
            assert!(!output.diagnostics[0].message.contains("xyz"));
            assert!(matches!(
                engine.encode_request(target, &request, &strict),
                Err(TranslationError::LossyConversion(_))
            ));
        }
    }
    Ok(())
}

#[test]
fn responses_file_detail_survives_rebuilding_and_reports_losses() -> TestResult {
    use WireFormat::{AmazonConverse, AnthropicMessages, OpenAiChat, OpenAiResponses};

    let engine = TranslationEngine::default();
    let policy = normalized_policy();
    let strict = TranslationPolicy {
        lossy_conversion_policy: LossyConversionPolicy::Reject,
        ..normalized_policy()
    };
    for file in [
        json!({"type":"input_file","detail":"high","filename":"report.pdf",
               "file_data":"data:application/pdf;base64,JVBERg=="}),
        json!({"type":"input_file","detail":"low","file_url":"https://example.com/report.pdf"}),
    ] {
        let body = json!({"input":[{"role":"user","content":[
            {"type":"input_text","text":"Read this."}, file
        ]}]});
        let request = engine
            .decode_request(OpenAiResponses, &body, &policy)?
            .request;
        let block = serde_json::to_value(&request.messages[0].content[1])?;
        assert_eq!(
            block["source"]["data"]["extensions"]["fields"],
            json!({"openai_responses":{"detail":file["detail"]}})
        );
        let rebuilt = engine.encode_request(OpenAiResponses, &request, &strict)?;
        assert_eq!(rebuilt.body["input"][0]["content"][1], file);
        for target in [OpenAiChat, AnthropicMessages, AmazonConverse] {
            let output = engine.encode_request(target, &request, &policy)?;
            let part = &output.body["messages"][0]["content"][1];
            assert!(part.get("detail").is_none() && part["file"].get("detail").is_none());
            assert!(
                output
                    .diagnostics
                    .iter()
                    .any(|d| d.message.contains("detail"))
            );
            assert!(matches!(
                engine.encode_request(target, &request, &strict),
                Err(TranslationError::LossyConversion(_))
            ));
        }
    }
    Ok(())
}
