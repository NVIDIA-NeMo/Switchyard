// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Media source parsing and content blocks shared by codecs and outgoing request preparation.

use serde_json::{Map, Value, json};

use crate::codecs::openai_chat::decode_image_source;
use crate::error::{Result, TranslationError};
use crate::format::WireFormat;
use crate::llm::{ContentBlock, FileSource, ImageSource, MediaSource};
use crate::util::{json_string, push_lossy};
use crate::{TranslationDiagnostic, TranslationPolicy};

pub(super) struct ImagePayload {
    pub(super) url: String,
    pub(super) detail: Option<String>,
}

pub(super) fn image_payload(source: &ImageSource) -> Option<ImagePayload> {
    match source {
        ImageSource::Url { url, detail } => Some(ImagePayload {
            url: url.clone(),
            detail: detail.clone(),
        }),
        ImageSource::Base64 { media_type, data } => {
            media_type.as_ref().map(|media_type| ImagePayload {
                url: format!("data:{media_type};base64,{data}"),
                detail: None,
            })
        }
        ImageSource::Raw(raw) => raw_image_payload(raw, "application/octet-stream"),
    }
}

/// Read a fetchable URL or data URI from a provider image block. File IDs stay opaque.
pub fn image_url(block: &Value) -> Option<String> {
    if !matches!(
        block["type"].as_str(),
        Some("image_url" | "input_image" | "image")
    ) {
        return None;
    }
    let source = decode_image_source(block.as_object()?)?;
    let payload = match &source {
        ImageSource::Raw(raw) => raw_image_payload(raw, "image/png"),
        _ => image_payload(&source),
    }?;
    Some(payload.url)
}

/// Encode a URL or data URI as an image block. Converse requires inline image data.
pub fn image_part(format: WireFormat, url: &str, detail: Option<&str>) -> Result<Value> {
    Ok(match format {
        WireFormat::OpenAiChat => {
            let mut source = json!({"url": url});
            if let Some(detail) = detail {
                source["detail"] = detail.into();
            }
            json!({"type":"image_url", "image_url":source})
        }
        WireFormat::OpenAiResponses => {
            let mut part = json!({"type":"input_image", "image_url":url});
            if let Some(detail) = detail {
                part["detail"] = detail.into();
            }
            part
        }
        WireFormat::AnthropicMessages => match split_base64_data_uri(url) {
            Some((mime, data)) => json!({"type":"image", "source":{
                "type":"base64", "media_type":mime, "data":data
            }}),
            None => json!({"type":"image", "source":{"type":"url", "url":url}}),
        },
        WireFormat::AmazonConverse => return super::converse::inline_image_part(url),
    })
}

// Recognizes common raw image shapes emitted by Anthropic and Responses.
fn raw_image_payload(raw: &Value, default_mime: &str) -> Option<ImagePayload> {
    let object = raw.as_object()?;
    let object = if object.get("type").and_then(Value::as_str) == Some("image") {
        let source = object.get("source").and_then(Value::as_object)?;
        if !matches!(
            source.get("type").and_then(Value::as_str),
            Some("base64" | "url")
        ) {
            return None;
        }
        source
    } else {
        object
    };
    if let Some(url) = object.get("url").and_then(Value::as_str) {
        return Some(ImagePayload {
            url: url.to_string(),
            detail: None,
        });
    }
    if let Some(url) = object.get("image_url").and_then(Value::as_str) {
        return Some(ImagePayload {
            url: url.to_string(),
            detail: None,
        });
    }
    let data = object.get("data").and_then(Value::as_str)?;
    let media_type = object
        .get("media_type")
        .and_then(Value::as_str)
        .unwrap_or(default_mime);
    Some(ImagePayload {
        url: format!("data:{media_type};base64,{data}"),
        detail: None,
    })
}

pub(super) fn image_source_text(source: &ImageSource) -> String {
    match source {
        ImageSource::Url { url, detail } => json_string(&json!({
            "url": url,
            "detail": detail,
        })),
        ImageSource::Base64 { media_type, data } => json_string(&json!({
            "media_type": media_type,
            "data": data,
        })),
        ImageSource::Raw(raw) => json_string(raw),
    }
}

// Anthropic and Converse use the same JSON representation for document citations and context.
pub(super) fn encode_document_options(
    document: &mut Value,
    citations: Option<bool>,
    context: Option<&str>,
) {
    if let Some(enabled) = citations {
        document["citations"] = json!({"enabled": enabled});
    }
    if let Some(context) = context {
        document["context"] = context.into();
    }
}

pub(super) fn openai_file_part(
    source: &FileSource,
    target: WireFormat,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Value> {
    let is_chat = match target {
        WireFormat::OpenAiChat => true,
        WireFormat::OpenAiResponses => false,
        _ => unreachable!("expected an OpenAI file target"),
    };
    let mut payload = Map::new();
    match source {
        FileSource::FileId(file_id) => {
            payload.insert("file_id".into(), file_id.clone().into());
        }
        FileSource::FileData {
            data,
            filename,
            citations,
            context,
        } => {
            if *citations == Some(true) {
                push_lossy(
                    diagnostics,
                    policy,
                    "OpenAI file inputs do not support document citations",
                )?;
            }
            if context.is_some() {
                push_lossy(
                    diagnostics,
                    policy,
                    "OpenAI file inputs do not support document context",
                )?;
            }
            payload.insert("file_data".into(), data.clone().into());
            // OpenAI uses the filename extension to identify inline PDFs.
            if data.starts_with("data:application/pdf;base64,") {
                let name = match filename.as_deref().filter(|name| !name.trim().is_empty()) {
                    Some(name) if name.to_ascii_lowercase().ends_with(".pdf") => name.to_owned(),
                    Some(name) => format!("{name}.pdf"),
                    None => "document.pdf".to_owned(),
                };
                payload.insert("filename".into(), name.into());
            } else if let Some(name) = filename {
                payload.insert("filename".into(), name.clone().into());
            }
        }
        FileSource::Raw(Value::Object(block))
            if block.get("type").and_then(Value::as_str) == Some("input_file") =>
        {
            payload = block.clone();
            payload.remove("type");
            if payload.contains_key("file_url") {
                payload.remove("filename");
            }
        }
        FileSource::Raw(raw) if raw["type"] == "document" && raw["source"]["type"] == "url" => {
            payload.insert("file_url".into(), raw["source"]["url"].clone());
        }
        FileSource::Raw(raw) => {
            let (text_type, warning) = if is_chat {
                ("text", "OpenAI Chat codec could not map file content")
            } else {
                ("input_text", "Responses codec could not map file content")
            };
            push_lossy(diagnostics, policy, warning)?;
            return Ok(json!({"type": text_type, "text": json_string(raw)}));
        }
    }
    if is_chat {
        let mut part = json!({"type": "file"});
        part["file"] = Value::Object(payload);
        Ok(part)
    } else {
        payload.insert("type".into(), "input_file".into());
        Ok(Value::Object(payload))
    }
}

pub(super) fn audio_part(source: &MediaSource) -> Result<Value> {
    match source {
        MediaSource::Raw(raw)
            if raw.get("type").and_then(Value::as_str) == Some("input_audio")
                && raw["input_audio"]["data"].is_string()
                && matches!(raw["input_audio"]["format"].as_str(), Some("wav" | "mp3")) =>
        {
            Ok(raw.clone())
        }
        MediaSource::Base64 {
            media_type: Some(media_type),
            data,
        } => {
            let format = match media_type.as_str() {
                "audio/wav" => "wav",
                "audio/mpeg" => "mp3",
                _ => {
                    return Err(TranslationError::LossyConversion(
                        "unsupported input audio media type".into(),
                    ));
                }
            };
            Ok(json!({"type": "input_audio", "input_audio": {"data": data, "format": format}}))
        }
        MediaSource::Url { .. } => Err(TranslationError::LossyConversion(
            "OpenAI input audio requires base64 data, not a URL; provide MediaSource::Base64 instead".into(),
        )),
        _ => Err(TranslationError::LossyConversion(
            "unsupported input audio source".into(),
        )),
    }
}

// File IDs belong to their provider; a target cannot resolve another provider's image ID.
pub(super) fn validate_media(block: &ContentBlock, target: WireFormat) -> Result<()> {
    let is_unsupported = match block {
        ContentBlock::Image {
            source: ImageSource::Raw(raw),
        } => raw.get("file_id").is_some() && target != WireFormat::OpenAiResponses,
        ContentBlock::Audio { .. } => target == WireFormat::AnthropicMessages,
        ContentBlock::File {
            source: FileSource::FileId(_),
        } => target == WireFormat::AnthropicMessages,
        ContentBlock::File {
            source: FileSource::Raw(raw),
        } if target == WireFormat::OpenAiChat => {
            raw.get("file_url").is_some()
                || (raw.get("type").and_then(Value::as_str) == Some("document")
                    && raw["source"]["type"].as_str() == Some("url"))
        }
        ContentBlock::ToolResult(result) => {
            for block in &result.content {
                validate_media(block, target)?;
            }
            false
        }
        _ => false,
    };
    if is_unsupported {
        return Err(TranslationError::LossyConversion(format!(
            "input media cannot be represented in {target}"
        )));
    }
    Ok(())
}

/// Normalize a video block into a URL, inline data, or an unrecognized raw source.
pub fn decode_video_source(block: &Map<String, Value>) -> MediaSource {
    if let Some(source) = block.get("source") {
        let media_type = source
            .get("media_type")
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(url) = source.get("url").and_then(Value::as_str) {
            return MediaSource::Url {
                url: url.to_owned(),
                media_type,
            };
        }
        if let Some(data) = source.get("data").and_then(Value::as_str) {
            return MediaSource::Base64 {
                data: data.to_owned(),
                media_type,
            };
        }
    }
    let payload = block
        .get("file")
        .and_then(Value::as_object)
        .unwrap_or(block);
    let media_type = payload
        .get("format")
        .or_else(|| block.get("media_type"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let file_data = payload.get("file_data").and_then(Value::as_str);
    if let Some(data) = file_data
        && !data.starts_with("https://")
        && !data.starts_with("http://")
        && !data.starts_with("data:")
    {
        return MediaSource::Base64 {
            data: data.to_owned(),
            media_type,
        };
    }
    let url = block
        .get("video_url")
        .and_then(|value| {
            value
                .as_str()
                .or_else(|| value.get("url").and_then(Value::as_str))
        })
        .or(file_data);
    if let Some(url) = url {
        if let Some((mime, data)) = split_base64_data_uri(url) {
            return MediaSource::Base64 {
                data: data.to_owned(),
                media_type: Some(mime.to_owned()),
            };
        }
        return MediaSource::Url {
            url: url.to_owned(),
            media_type,
        };
    }
    if let Some(video) = block.get("video")
        && let Some(data) = video.get("data").and_then(Value::as_str)
    {
        return MediaSource::Base64 {
            data: data.to_owned(),
            media_type: video
                .get("media_type")
                .and_then(Value::as_str)
                .map(str::to_owned),
        };
    }
    MediaSource::Raw(Value::Object(block.clone()))
}

pub(super) fn video_part(source: &MediaSource) -> Value {
    match source {
        MediaSource::Url { url, media_type } => {
            let mut part = json!({"type":"video_url", "video_url":{"url":url}});
            if let Some(media_type) = media_type {
                part["media_type"] = json!(media_type);
            }
            part
        }
        MediaSource::Base64 { media_type, data } => {
            json!({"type":"video_url", "video_url":{"url":format!("data:{};base64,{data}", media_type.as_deref().unwrap_or("video/mp4"))}})
        }
        MediaSource::Raw(raw) => raw.clone(),
    }
}

// Splits `data:<media type>[;<parameter>...];base64,<payload>`, the form OpenAI-compatible
// clients use for inline images. A percent-encoded payload has to be decoded before it is
// base64, and a data URI with no media type leaves Anthropic's `media_type` with nothing to
// carry, so both keep the handling they had before and are relayed as-is.
pub(super) fn split_base64_data_uri(url: &str) -> Option<(&str, &str)> {
    let (metadata, data) = url.strip_prefix("data:")?.split_once(',')?;
    let parameters = metadata.strip_suffix(";base64")?;
    let media_type = parameters
        .split_once(';')
        .map_or(parameters, |(media_type, _)| media_type);
    if media_type.is_empty() || data.contains('%') {
        return None;
    }
    Some((media_type, data))
}
