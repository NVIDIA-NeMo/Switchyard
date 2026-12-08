// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::codecs::{media, openai_chat};
use base64::{Engine, engine::general_purpose::STANDARD};

fn plain(text: impl Into<String>) -> ContentBlock {
    ContentBlock::Text { text: text.into() }
}

fn wire_text(text: &str) -> Value {
    json!({"type":"text","text":text})
}

pub(super) fn ensure_content(parts: &mut Vec<ContentBlock>) {
    if parts.is_empty() {
        parts.push(plain(""));
    }
}

pub(super) fn read_system(system: &Value) -> Result<Vec<ContentBlock>> {
    match system {
        Value::Array(parts) => Ok(parts
            .iter()
            .filter(|v| v["type"] == "text")
            .map(|v| plain(v["text"].as_str().unwrap_or("")))
            .collect()),
        Value::String(s) => Ok((!s.is_empty())
            .then(|| plain(s.as_str()))
            .into_iter()
            .collect()),
        Value::Null => Ok(vec![]),
        _ => Err(TranslationError::InvalidType {
            path: "$.system".into(),
            expected: "string or array of text blocks",
        }),
    }
}

fn literal_block(part: &Value) -> ContentBlock {
    match part["type"].as_str() {
        Some("text") => plain(part["text"].as_str().unwrap_or("")),
        Some("document") => ContentBlock::File {
            source: FileSource::Raw(part.clone()),
        },
        Some("image") => ContentBlock::Image {
            source: ImageSource::Raw(part.clone()),
        },
        _ => ContentBlock::Unknown {
            raw: part.clone(),
            provider: FORMAT.into(),
        },
    }
}

fn result_parts(value: &Value) -> Vec<ContentBlock> {
    match value {
        Value::Array(items) => items
            .iter()
            .filter(|p| p.is_object())
            .map(literal_block)
            .collect(),
        Value::String(s) => vec![plain(s.as_str())],
        Value::Null => vec![plain("")],
        v => vec![plain(util::json_string(v))],
    }
}

pub(super) fn read(
    part: &Value,
    serial: usize,
    policy: &TranslationPolicy,
) -> Option<ContentBlock> {
    let fields = part.as_object()?;
    let word = |key: &str| fields.get(key).and_then(Value::as_str);
    Some(match word("type") {
        Some("tool_result") => ContentBlock::ToolResult(ToolResult {
            is_error: part["is_error"].as_bool(),
            tool_call_id: word("tool_use_id")
                .map(util::desanitize_anthropic_tool_use_id)
                .unwrap_or_default(),
            content: result_parts(&part["content"]),
        }),
        Some("tool_use") => {
            let id = match word("id").filter(|s| !s.is_empty()) {
                Some(id) => util::desanitize_anthropic_tool_use_id(id),
                None => match &policy.deterministic_ids {
                    DeterministicIdPolicy::Preserve => String::new(),
                    DeterministicIdPolicy::GenerateStable { prefix } => {
                        util::stable_id(prefix, serial)
                    }
                },
            };
            ContentBlock::ToolCall(ToolCall {
                id,
                name: word("name").unwrap_or("").into(),
                arguments: fields.get("input").cloned().unwrap_or_else(|| json!({})),
            })
        }
        Some("thinking") => ContentBlock::Reasoning {
            signature: word("signature")
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            details: vec![],
            text: word("thinking").unwrap_or("").into(),
        },
        Some("input_file" | "file") => ContentBlock::File {
            source: openai_chat::decode_file_source(fields),
        },
        Some("input_image" | "image_url") => ContentBlock::Image {
            source: openai_chat::decode_image_source(fields)?,
        },
        Some("video") => ContentBlock::Video {
            source: media::decode_video_source(fields),
        },
        _ => literal_block(part),
    })
}

impl Conversion<'_> {
    pub(super) fn read_message(
        &mut self,
        value: &Value,
        serial: usize,
    ) -> Result<Vec<ContentBlock>> {
        let mut parts = Vec::new();
        if let Some(items) = value.as_array() {
            for (i, item) in items.iter().enumerate() {
                if !item.is_object() {
                    self.loss(format!("Anthropic content block {i} is not an object"))?;
                } else {
                    parts.extend(read(item, serial + i, self.policy));
                }
            }
        } else if !value.is_null() {
            parts.push(plain(util::string_value(value).unwrap_or_default()));
        }
        ensure_content(&mut parts);
        Ok(parts)
    }

    fn request_parts(&mut self, parts: &[ContentBlock]) -> Result<Vec<Value>> {
        let mut out = Vec::with_capacity(parts.len());
        for part in parts {
            media::validate_media(part, FORMAT)?;
            if let ContentBlock::Unknown { provider, raw } = part {
                util::reject_responses_native_input_item(provider, raw, FORMAT)?;
                self.loss("unknown content block encoded as text for Anthropic")?;
                out.push(wire_text(&util::json_string(raw)));
            } else {
                out.extend(write(part, false)?);
            }
        }
        if out.is_empty() {
            out.push(wire_text(""));
        }
        Ok(out)
    }

    pub(super) fn write_history(&mut self, request: &LlmRequest, body: &mut Value) -> Result<()> {
        let inline = |r| matches!(r, Role::System | Role::Developer);
        let mut system = Vec::new();
        for (role, parts, kind, index) in request
            .instructions
            .iter()
            .enumerate()
            .map(|(i, s)| (s.role, &s.content, "instruction", i))
            .chain(
                request
                    .messages
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| inline(m.role))
                    .map(|(i, m)| (m.role, &m.content, "message", i)),
            )
        {
            for part in parts {
                match part {
                    ContentBlock::Text { text } | ContentBlock::Refusal { text } => system.push(text.as_str()),
                    _ => self.loss(format!("Anthropic system prompt accepts only text; dropped non-text content from {role} {kind} {index}"))?,
                }
            }
        }
        let prompt = system.join("\n\n");
        if !prompt.is_empty() {
            body["system"] = Value::String(prompt);
        }
        let mut history = Vec::new();
        let mut results = Vec::new();
        for message in request.messages.iter().filter(|m| !inline(m.role)) {
            let mut parts = self.request_parts(&message.content)?;
            if matches!(message.role, Role::User | Role::Tool)
                && !message.content.is_empty()
                && message
                    .content
                    .iter()
                    .all(|p| matches!(p, ContentBlock::ToolResult(_)))
            {
                results.append(&mut parts);
                continue;
            }
            flush_results(&mut history, &mut results);
            let content = if parts.len() == 1 && parts[0]["type"] == "text" {
                parts[0]
                    .get_mut("text")
                    .map(Value::take)
                    .unwrap_or_else(|| json!(""))
            } else {
                Value::Array(parts)
            };
            let role = if message.role == Role::Assistant {
                "assistant"
            } else {
                "user"
            };
            history.push(json!({"content":content, "role":role}));
        }
        flush_results(&mut history, &mut results);
        body["messages"] = Value::Array(history);
        Ok(())
    }
}

fn flush_results(history: &mut Vec<Value>, results: &mut Vec<Value>) {
    if !results.is_empty() {
        let mut message = json!({"role":"user"});
        message["content"] = Value::Array(std::mem::take(results));
        history.push(message);
    }
}

pub(super) fn write_response(
    parts: &[ContentBlock],
    refusal: &mut Option<String>,
) -> Result<Vec<Value>> {
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        media::validate_media(part, FORMAT)?;
        if let ContentBlock::Refusal { text } = part {
            refusal.get_or_insert_with(String::new).push_str(text);
        } else {
            out.extend(write(part, true)?);
        }
    }
    if out.is_empty() && refusal.is_none() {
        out.push(wire_text(""));
    }
    Ok(out)
}

fn write(part: &ContentBlock, response: bool) -> Result<Option<Value>> {
    use ContentBlock::*;
    Ok(Some(match part {
        Refusal { text } | Text { text } => wire_text(text),
        Reasoning {
            signature, text, ..
        } => {
            let sig = match signature.as_deref() {
                None if response => "",
                Some(s) if !s.is_empty() => s,
                _ => return Ok(None),
            };
            json!({"signature":sig,"type":"thinking","thinking":text})
        }
        ToolCall(c) => json!({
            "id":util::sanitize_anthropic_tool_use_id(&c.id), "type":"tool_use",
            "input":object_input(&c.arguments), "name":c.name,
        }),
        ToolResult(r) => {
            let content = if r
                .content
                .iter()
                .all(|p| matches!(p, Text { .. } | Refusal { .. }))
            {
                Value::String(common::text_from_blocks(&r.content, " "))
            } else {
                let mut parts = Vec::new();
                for item in &r.content {
                    match item {
                        Unknown { provider, raw } if provider.as_str() != FORMAT.as_str() => {
                            parts.push(wire_text(&util::json_string(raw)))
                        }
                        Text { .. }
                        | Refusal { .. }
                        | File { .. }
                        | Image { .. }
                        | Unknown { .. }
                        | Mcp(_) => parts.extend(write(item, false)?),
                        _ => {}
                    }
                }
                Value::Array(parts)
            };
            let mut block = json!({"type":"tool_result","tool_use_id":util::sanitize_anthropic_tool_use_id(&r.tool_call_id)});
            block["content"] = content;
            if let Some(error) = r.is_error {
                block["is_error"] = json!(error);
            }
            block
        }
        Image { source } => match source {
            ImageSource::Raw(v) => v.clone(),
            ImageSource::Url { url, .. } => media::image_part(FORMAT, url, None),
            ImageSource::Base64 { media_type, data } => {
                base64_part("image", media_type.as_deref().unwrap_or("image/png"), data)
            }
        },
        File { source } => file_part(source)?,
        Audio { source } => media_part("audio", "audio/mpeg", source),
        Video { source } => media_part("video", "video/mp4", source),
        Unknown { raw, .. } => raw.clone(),
        Mcp(_) => {
            return Err(TranslationError::LossyConversion(
                "MCP history encoding is not implemented".into(),
            ));
        }
    }))
}

fn object_input(value: &Value) -> Value {
    let input = match value.as_str() {
        Some(s) => match serde_json::from_str(s) {
            Ok(parsed) => parsed,
            Err(_) => return json!({"raw":s}),
        },
        None => value.clone(),
    };
    match input {
        Value::Null => json!({}),
        Value::Object(_) => input,
        _ => json!({"value":input}),
    }
}

fn base64_part(kind: &str, mime: &str, data: &str) -> Value {
    json!({"type":kind,"source":{"data":data,"type":"base64","media_type":mime}})
}

fn media_part(kind: &str, fallback: &str, source: &MediaSource) -> Value {
    match source {
        MediaSource::Raw(v) => v.clone(),
        MediaSource::Url { url, media_type } => {
            json!({"type":kind,"source":{"url":url,"media_type":media_type,"type":"url"}})
        }
        MediaSource::Base64 { media_type, data } => {
            base64_part(kind, media_type.as_deref().unwrap_or(fallback), data)
        }
    }
}

fn file_part(source: &FileSource) -> Result<Value> {
    let mut doc = json!({"type":"document"});
    doc["source"] = match source {
        FileSource::FileId(id) => json!({"file_id":id,"type":"file"}),
        FileSource::Raw(v) if v["type"] == "input_file" => {
            let url = v["file_url"].as_str().ok_or_else(|| {
                TranslationError::LossyConversion("unsupported Anthropic document source".into())
            })?;
            if let Some(name) = v.get("filename") {
                doc["title"] = name.clone();
            }
            json!({"url":url,"type":"url"})
        }
        FileSource::Raw(v) => return Ok(v.clone()),
        FileSource::FileData { filename, data } => {
            if let Some(name) = filename {
                doc["title"] = json!(name);
            }
            let (mime, encoded) = media::split_base64_data_uri(data).unwrap_or_else(|| {
                let text = filename
                    .as_deref()
                    .and_then(|s| s.rsplit_once('.'))
                    .is_some_and(|(_, ext)| {
                        ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("txt")
                    });
                (
                    if text {
                        "text/plain"
                    } else {
                        "application/pdf"
                    },
                    data.as_str(),
                )
            });
            match mime {
                "application/pdf" => json!({"media_type":mime,"type":"base64","data":encoded}),
                "text/plain" => {
                    let bytes = STANDARD
                        .decode(encoded)
                        .map_err(|_| invalid("file_data", "invalid base64 text document"))?;
                    let s = String::from_utf8(bytes)
                        .map_err(|_| invalid("file_data", "text document must be UTF-8"))?;
                    json!({"media_type":mime,"type":"text","data":s})
                }
                _ => {
                    return Err(TranslationError::LossyConversion(
                        "Anthropic requires PDF or plain-text documents".into(),
                    ));
                }
            }
        }
    };
    Ok(doc)
}
