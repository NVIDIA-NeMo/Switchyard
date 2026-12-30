// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Media source parsing and content blocks shared by codecs and outgoing request preparation.

use std::fmt::Display;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Map, Value, json};

use crate::diagnostic::TranslationDiagnostic;
use crate::error::{Result, TranslationError};
use crate::format::WireFormat;
use crate::llm::{ContentBlock, FileSource, ImageSource, MediaSource, ProviderExtensions};
use crate::policy::TranslationPolicy;
use crate::util::{json_string, push_lossy};

pub(super) fn image_extensions(provider: &str, fields: Value) -> ProviderExtensions {
    let mut extensions = ProviderExtensions::default();
    extensions.fields.insert(provider.into(), fields);
    extensions
}

pub(super) fn image_provider_extension<'a>(
    source: &'a ImageSource,
    provider: &str,
    key: &str,
) -> Option<&'a Value> {
    match source {
        ImageSource::Url { extensions, .. } | ImageSource::Base64 { extensions, .. } => {
            extensions.as_ref()?.fields.get(provider)?.get(key)
        }
        ImageSource::Raw(_) => None,
    }
}

pub(super) fn image_bucket_owner(source: &ImageSource) -> Option<&str> {
    let ImageSource::Url { .. } = source else {
        return None;
    };
    image_provider_extension(source, "amazon_converse", "bucket_owner")?.as_str()
}

pub(super) fn openai_image_encode(format: WireFormat, source: &ImageSource) -> Option<Value> {
    let (url, detail) = match source {
        ImageSource::Url { url, detail, .. } => (url.clone(), detail.as_deref()),
        ImageSource::Base64 {
            media_type,
            data,
            detail,
            ..
        } => (
            format!("data:{media_type};base64,{data}"),
            detail.as_deref(),
        ),
        ImageSource::Raw(raw)
            if format == WireFormat::OpenAiResponses
                && raw["type"] == "input_image"
                && raw["file_id"].is_string() =>
        {
            return Some(raw.clone());
        }
        ImageSource::Raw(_) => return None,
    };
    let mut part = openai_image(format, url, detail);
    if let Some(marker) = image_provider_extension(source, "openai", "prompt_cache_breakpoint") {
        part["prompt_cache_breakpoint"] = marker.clone();
    }
    Some(part)
}

// Move the data URI into the output so large inline images are copied only once.
fn openai_image(format: WireFormat, url: String, detail: Option<&str>) -> Value {
    let mut part = json!({});
    let image = match format {
        WireFormat::OpenAiChat => {
            part["type"] = "image_url".into();
            part["image_url"]["url"] = url.into();
            &mut part["image_url"]
        }
        WireFormat::OpenAiResponses => {
            part["type"] = "input_image".into();
            part["image_url"] = url.into();
            &mut part
        }
        _ => unreachable!("expected an OpenAI format"),
    };
    if let Some(detail) = detail {
        image["detail"] = detail.into();
    }
    part
}

/// Read a fetchable URL or data URI from a provider image block. File IDs stay opaque.
pub fn image_url(block: &Value) -> Option<String> {
    let url = match block["type"].as_str()? {
        "image_url" | "input_image" => {
            let image = &block["image_url"];
            image.as_str().or_else(|| image["url"].as_str())?
        }
        "image" => {
            let source = &block["source"];
            match source["type"].as_str()? {
                "url" => source["url"].as_str()?,
                "base64" => {
                    let mime = source["media_type"].as_str()?;
                    let data = source["data"].as_str()?;
                    return Some(format!("data:{mime};base64,{data}"));
                }
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(url.to_owned())
}

/// Encode a URL or data URI as an image block. Converse accepts inline data or an S3 URI with a supported image extension.
pub fn image_part(format: WireFormat, url: &str, detail: Option<&str>) -> Result<Value> {
    Ok(match format {
        WireFormat::OpenAiChat | WireFormat::OpenAiResponses => {
            openai_image(format, url.to_owned(), detail)
        }
        WireFormat::AnthropicMessages => match split_base64_data_uri(url) {
            Some((mime, data)) => json!({"type":"image", "source":{
                "type":"base64", "media_type":mime, "data":data
            }}),
            None => json!({"type":"image", "source":{"type":"url", "url":url}}),
        },
        WireFormat::AmazonConverse => return super::converse::image_part(url, None, None),
    })
}

pub(super) fn image_source_text(source: &ImageSource) -> String {
    match source {
        ImageSource::Url { url, detail, .. } => json_string(&json!({
            "url": url,
            "detail": detail,
        })),
        ImageSource::Base64 {
            media_type, data, ..
        } => json_string(&json!({
            "media_type": media_type,
            "data": data,
        })),
        ImageSource::Raw(raw) => json_string(raw),
    }
}

pub(super) fn file_payload(source: &FileSource) -> Option<Map<String, Value>> {
    match source {
        FileSource::FileId(file_id) => {
            let mut payload = Map::new();
            payload.insert("file_id".to_string(), Value::String(file_id.to_string()));
            Some(payload)
        }
        FileSource::FileData { data, filename } => {
            Some(file_data_payload(data, filename.as_deref()))
        }
        FileSource::Raw(raw) => raw_file_payload(raw),
    }
}

fn file_data_payload(data: &str, filename: Option<&str>) -> Map<String, Value> {
    let mut payload = Map::new();
    payload.insert("file_data".to_string(), Value::String(data.to_string()));
    if let Some(filename) = filename {
        payload.insert("filename".to_string(), Value::String(filename.to_string()));
    }
    payload
}

// Maps portable fields from raw Anthropic documents without forwarding provider-managed IDs.
fn raw_file_payload(raw: &Value) -> Option<Map<String, Value>> {
    let block = raw.as_object()?;
    if block.get("type").and_then(Value::as_str) == Some("input_file") {
        let mut payload = block.clone();
        payload.remove("type");
        if payload.contains_key("file_url") {
            payload.remove("filename");
        }
        return Some(payload);
    }
    if block.get("type").and_then(Value::as_str) != Some("document") {
        return None;
    }
    let source = block.get("source").and_then(Value::as_object)?;
    let filename = block.get("title").and_then(Value::as_str);
    match source.get("type").and_then(Value::as_str)? {
        "url" => {
            let mut payload = Map::new();
            payload.insert("file_url".into(), source.get("url")?.clone());
            Some(payload)
        }
        "text" => Some(file_data_payload(
            &format!(
                "data:text/plain;base64,{}",
                STANDARD.encode(source.get("data")?.as_str()?)
            ),
            filename,
        )),
        "base64" => {
            let media_type = source.get("media_type")?.as_str()?;
            // Anthropic titles are optional display labels; OpenAI uses the filename
            // extension to identify inline PDFs.
            let pdf_filename = (media_type == "application/pdf").then(|| {
                match filename.filter(|name| !name.trim().is_empty()) {
                    Some(name) if name.to_ascii_lowercase().ends_with(".pdf") => name.to_owned(),
                    Some(name) => format!("{name}.pdf"),
                    None => "document.pdf".to_owned(),
                }
            });
            Some(file_data_payload(
                &format!("data:{media_type};base64,{}", source.get("data")?.as_str()?),
                pdf_filename.as_deref().or(filename),
            ))
        }
        _ => None,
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

pub(super) fn check_image_loss(
    source: &ImageSource,
    target: WireFormat,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<()> {
    if target != WireFormat::AmazonConverse && image_bucket_owner(source).is_some() {
        push_lossy(
            diagnostics,
            policy,
            format!("{target} cannot represent the S3 bucket owner"),
        )?;
    }
    if matches!(
        source,
        ImageSource::Url {
            detail: Some(_),
            ..
        } | ImageSource::Base64 {
            detail: Some(_),
            ..
        }
    ) && !matches!(target, WireFormat::OpenAiChat | WireFormat::OpenAiResponses)
    {
        push_lossy(
            diagnostics,
            policy,
            format!("{target} does not support image detail levels"),
        )?;
    }
    if target != WireFormat::AnthropicMessages
        && image_provider_extension(source, "anthropic", "transformations")
            .and_then(|transformations| transformations.get("oversized_image"))
            .is_some_and(|mode| mode != "downsize")
    {
        push_lossy(
            diagnostics,
            policy,
            format!("{target} cannot preserve oversized_image behavior"),
        )?;
    }
    if target != WireFormat::AmazonConverse
        && image_provider_extension(source, "amazon_converse", "error").is_some()
    {
        push_lossy(
            diagnostics,
            policy,
            format!("{target} cannot preserve the Converse image error"),
        )?;
    }
    Ok(())
}

// File IDs belong to their provider; a target cannot resolve another provider's image ID.
pub(super) fn validate_media(
    block: &ContentBlock,
    target: WireFormat,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<()> {
    let is_unsupported = match block {
        ContentBlock::Image {
            source: ImageSource::Raw(raw),
        } => raw.get("file_id").is_some() && target != WireFormat::OpenAiResponses,
        ContentBlock::Image { source } => {
            return check_image_loss(source, target, diagnostics, policy);
        }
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
                validate_media(block, target, diagnostics, policy)?;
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

pub(super) fn file_source_text(source: &FileSource) -> String {
    match source {
        FileSource::FileId(file_id) => json_string(&json!({"file_id": file_id})),
        FileSource::FileData { data, filename } => json_string(&json!({
            "file_data": data,
            "filename": filename,
        })),
        FileSource::Raw(raw) => json_string(raw),
    }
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

pub(super) fn required_image_type(value: Option<&str>, path: impl Display) -> Result<&str> {
    value
        .filter(|ty| !ty.trim().is_empty())
        .ok_or_else(|| TranslationError::InvalidValue {
            path: path.to_string(),
            message: "Base64 images require an image type".into(),
        })
}

// Keep an empty MIME type distinct from an external URL so image decoders can report it.
pub(super) fn base64_data_uri_parts(url: &str) -> Option<(&str, &str)> {
    let (metadata, data) = url.strip_prefix("data:")?.split_once(',')?;
    let parameters = metadata.strip_suffix(";base64")?;
    let media_type = parameters.split(';').next()?;
    Some((media_type, data))
}

// Percent-encoded payloads need decoding before they can be used as Base64.
pub(super) fn split_base64_data_uri(url: &str) -> Option<(&str, &str)> {
    base64_data_uri_parts(url).filter(|(mime, data)| !mime.is_empty() && !data.contains('%'))
}
