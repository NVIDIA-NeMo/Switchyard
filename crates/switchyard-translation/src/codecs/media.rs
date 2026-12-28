// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Media source parsing and content blocks shared by codecs and outgoing request preparation.

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Map, Value, json};

use crate::codecs::converse::{s3_document, supported_document_extension};
use crate::codecs::openai_chat::decode_image_source;
use crate::error::{Result, TranslationError};
use crate::format::WireFormat;
use crate::llm::{ContentBlock, FileSource, ImageSource, MediaSource, ProviderExtensions};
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

pub(super) fn decode_base64_text_document(data: &str) -> Result<String> {
    let bytes = STANDARD
        .decode(data)
        .map_err(|_| TranslationError::InvalidValue {
            path: "file_data".into(),
            message: "invalid base64 text document".into(),
        })?;
    String::from_utf8(bytes).map_err(|_| TranslationError::InvalidValue {
        path: "file_data".into(),
        message: "text document must be UTF-8".into(),
    })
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

// Use only the last path component. In particular, never copy query arguments into the filename.
pub(super) fn url_filename(url: &str) -> Option<String> {
    let uri = url.parse::<http::Uri>().ok()?;
    let segment = uri.path().rsplit('/').next()?;
    let name = percent_encoding::percent_decode_str(segment)
        .decode_utf8()
        .ok()?;
    if name.starts_with('.') || name.contains(['/', '\\']) || name.chars().any(char::is_control) {
        return None;
    }
    let (_, extension) = name.rsplit_once('.')?;
    if extension.is_empty() {
        return None;
    }
    Some(name.into_owned())
}

fn openai_document_losses(
    citations: Option<bool>,
    context: Option<&str>,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<()> {
    if citations == Some(true) {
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
    Ok(())
}

pub(super) fn file_extensions(format: WireFormat, fields: Value) -> ProviderExtensions {
    ProviderExtensions {
        fields: Map::from_iter([(format.as_str().into(), fields)]),
    }
}

fn file_extension_str<'a>(
    extensions: Option<&'a ProviderExtensions>,
    format: WireFormat,
    key: &str,
) -> Option<&'a str> {
    extensions?.fields.get(format.as_str())?.get(key)?.as_str()
}

pub(super) fn openai_file_detail_for_target<'a>(
    extensions: Option<&'a ProviderExtensions>,
    target: WireFormat,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Option<&'a str>> {
    let detail = file_extension_str(extensions, WireFormat::OpenAiResponses, "detail");
    if detail.is_some() && target != WireFormat::OpenAiResponses {
        push_lossy(
            diagnostics,
            policy,
            "Only OpenAI Responses supports file detail levels",
        )?;
        return Ok(None);
    }
    Ok(detail)
}

pub(super) fn encode_file_url(
    source: &FileSource,
    target: WireFormat,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Value> {
    let FileSource::FileUrl {
        url,
        filename,
        citations,
        context,
        extensions,
    } = source
    else {
        unreachable!("expected a file URL")
    };
    let extensions = extensions.as_ref();
    let detail = openai_file_detail_for_target(extensions, target, diagnostics, policy)?;
    let s3_bucket_owner =
        file_extension_str(extensions, WireFormat::AmazonConverse, "bucket_owner");
    if s3_bucket_owner.is_some() && target != WireFormat::AmazonConverse {
        push_lossy(
            diagnostics,
            policy,
            "Only Converse can represent the S3 bucket owner",
        )?;
    }
    let inferred = filename.is_none().then(|| url_filename(url)).flatten();
    let name = filename.as_deref().or(inferred.as_deref());
    let scheme = url.split_once("://").map_or("", |(scheme, _)| scheme);
    let is_https = scheme.eq_ignore_ascii_case("https");
    match target {
        WireFormat::OpenAiChat => {
            push_lossy(
                diagnostics,
                policy,
                "OpenAI Chat does not support file URLs",
            )?;
        }
        WireFormat::OpenAiResponses => {
            if is_https {
                openai_document_losses(*citations, context.as_deref(), diagnostics, policy)?;
                let mut block = json!({"type": "input_file", "file_url": url});
                if let Some(detail) = detail {
                    block["detail"] = detail.into();
                }
                return Ok(block);
            }
            push_lossy(diagnostics, policy, "Responses requires an HTTPS file URL")?;
        }
        WireFormat::AnthropicMessages => {
            let is_pdf = name
                .and_then(|name| name.rsplit_once('.'))
                .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("pdf"));
            if is_https && is_pdf {
                let mut block = json!({"type":"document","source":{"type":"url","url":url}});
                if let Some(title) = file_extension_str(extensions, target, "title") {
                    block["title"] = title.into();
                }
                encode_document_options(&mut block, *citations, context.as_deref());
                return Ok(block);
            }
            push_lossy(
                diagnostics,
                policy,
                "Anthropic requires an HTTPS URL for a PDF document",
            )?;
        }
        WireFormat::AmazonConverse => {
            if scheme.eq_ignore_ascii_case("s3")
                && let Some(name) = name
                && let Some(format) = supported_document_extension(name)
            {
                let mut block = s3_document(url, name, format, s3_bucket_owner);
                let mut enabled = *citations;
                if enabled == Some(true) {
                    push_lossy(
                        diagnostics,
                        policy,
                        "Converse does not support citations for S3 documents",
                    )?;
                    enabled = None;
                }
                encode_document_options(&mut block["document"], enabled, context.as_deref());
                return Ok(block);
            }
            push_lossy(
                diagnostics,
                policy,
                "Converse requires an S3 URI and a supported document format",
            )?;
        }
    }
    let mut text = String::new();
    if let Some(name) = name {
        text.push_str(&format!("Filename: {name}\n"));
    }
    if let Some(context) = context {
        text.push_str(&format!("Context: {context}\n"));
    }
    if !text.is_empty() {
        text.push_str("URL: ");
    }
    text.push_str(url);
    Ok(match target {
        WireFormat::OpenAiResponses => json!({"type":"input_text","text":text}),
        WireFormat::AmazonConverse => json!({"text":text}),
        _ => json!({"type":"text","text":text}),
    })
}

/// Decodes OpenAI file block shapes into normalized file sources.
///
/// Accepts both the Chat shape, which nests the payload under a `file` object,
/// and the Responses shape, which carries `file_id`/`file_data`/`file_url`
/// directly on the block. Returns `FileSource::Raw` when neither shape carries a
/// field this can normalize.
pub(super) fn decode_file_source(block: &Map<String, Value>) -> FileSource {
    let block = block
        .get("file")
        .and_then(Value::as_object)
        .unwrap_or(block);
    if let Some(file_id) = block.get("file_id").and_then(Value::as_str) {
        return FileSource::FileId(file_id.to_string());
    }
    let filename = block
        .get("filename")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let extensions = block
        .get("detail")
        .and_then(Value::as_str)
        .map(|detail| file_extensions(WireFormat::OpenAiResponses, json!({"detail": detail})));
    if let Some(file_data) = block.get("file_data").and_then(Value::as_str) {
        return FileSource::FileData {
            data: file_data.to_string(),
            filename,
            citations: None,
            context: None,
            extensions,
        };
    }
    if let Some(url) = block.get("file_url").and_then(Value::as_str) {
        return FileSource::FileUrl {
            url: url.to_owned(),
            filename: filename.or_else(|| url_filename(url)),
            citations: None,
            context: None,
            extensions,
        };
    }
    FileSource::Raw(Value::Object(block.clone()))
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
            extensions,
        } => {
            openai_document_losses(*citations, context.as_deref(), diagnostics, policy)?;
            if let Some(detail) =
                openai_file_detail_for_target(extensions.as_ref(), target, diagnostics, policy)?
            {
                payload.insert("detail".into(), detail.into());
            }
            payload.insert("file_data".into(), data.clone().into());
            // OpenAI uses the filename extension to identify inline PDFs.
            if matches!(split_base64_data_uri(data), Some(("application/pdf", _))) {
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
        FileSource::FileUrl { .. } => return encode_file_url(source, target, diagnostics, policy),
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
