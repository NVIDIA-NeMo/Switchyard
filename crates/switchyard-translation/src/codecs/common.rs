// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider-agnostic helpers shared by wire-format codecs.

use std::borrow::Cow;

use serde_json::{Map, Value, json};

use crate::codecs::converse::CONVERSE_NATIVE_FIELDS_KEY;
use crate::error::{Result, TranslationError};
use crate::llm::{ANTHROPIC_REQUEST_KEY, ContentBlock, LlmRequest, Tool, ToolChoice};
use crate::util::push_lossy;
use crate::{TranslationDiagnostic, TranslationPolicy, WireFormat};

pub(crate) fn decode_stop_sequences(value: &Value) -> Option<Vec<String>> {
    match value {
        Value::String(stop) => Some(vec![stop.clone()]),
        Value::Array(stops) => stops
            .iter()
            .map(|s| s.as_str().map(str::to_owned))
            .collect(),
        _ => None,
    }
}

pub(crate) fn limited_stop_sequences(
    stops: &[String],
    target: WireFormat,
    limit: usize,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<Value> {
    if stops.len() > limit {
        crate::util::push_lossy(
            diagnostics,
            policy,
            format!(
                "{target:?} supports at most {limit} stop sequences. Keeping the first {limit} of {}.",
                stops.len()
            ),
        )?;
    }
    Ok(json!(&stops[..stops.len().min(limit)]))
}

/// Scales temperature between ranges with a minimum of zero.
pub(crate) fn scale_temperature(temperature: f64, source_max: f64, target_max: f64) -> f64 {
    if source_max == target_max {
        return temperature;
    }
    (temperature / source_max) * target_max
}

/// Request extension key that marks a request decoded from an OpenAI wire body.
pub(crate) const OPENAI_REQUEST_KEY: &str = "switchyard_openai_request";

/// Returns true when the request was decoded from an Anthropic Messages body.
pub(crate) fn is_anthropic_request(request: &LlmRequest) -> bool {
    request.extensions.fields.get(ANTHROPIC_REQUEST_KEY) == Some(&Value::Bool(true))
}

/// Returns true when the request was decoded from an OpenAI Chat or Responses body.
pub(crate) fn is_openai_request(request: &LlmRequest) -> bool {
    request.extensions.fields.get(OPENAI_REQUEST_KEY) == Some(&Value::Bool(true))
}

/// Returns true when `prompt_cache_options.mode` is `"explicit"` on the request.
pub fn is_prompt_caching_explicit(request: &LlmRequest) -> bool {
    request
        .extensions
        .fields
        .get("prompt_cache_options")
        .and_then(|options| options.get("mode"))
        .and_then(Value::as_str)
        == Some("explicit")
}

/// Handles direct names (`claude-*`), slash-prefixed gateway IDs, and
/// Bedrock dot-prefixed IDs or ARNs.
pub(crate) fn is_anthropic_model(model: Option<&str>) -> bool {
    let Some(model) = model else {
        return false;
    };
    let tail = model
        .rsplit_once('/')
        .map_or(model, |(_, tail)| tail)
        .to_ascii_lowercase();
    let name = tail
        .strip_prefix("anthropic.")
        .or_else(|| tail.split_once(".anthropic.").map(|(_, rest)| rest))
        .unwrap_or(&tail);
    name == "claude" || name.starts_with("claude-")
}

/// OpenAI enables prompt caching by default while Anthropic requires opt-in.
pub(crate) fn anthropic_cache_control(request: &LlmRequest) -> Option<Value> {
    if is_anthropic_request(request) {
        return request.extensions.fields.get("cache_control").cloned();
    }
    if !is_openai_request(request) {
        return None;
    }
    if let Some(cache_control) = request.extensions.fields.get("cache_control") {
        return Some(cache_control.clone());
    }
    if is_prompt_caching_explicit(request) {
        return None;
    }
    let ttl = request
        .extensions
        .fields
        .get("prompt_cache_options")
        .and_then(|options| options.get("ttl"))
        .and_then(Value::as_str);
    // Map OpenAI's 12h TTL to Anthropic's 1h TTL: 1h is Anthropic's maximum
    // and carries a similar write cost multiple (2x vs OpenAI's 2.5x).
    // OpenAI's 30m default maps to Anthropic's 5m default, the closest available option.
    if ttl == Some("12h") {
        Some(json!({"type": "ephemeral", "ttl": "1h"}))
    } else {
        Some(json!({"type": "ephemeral"}))
    }
}

/// Gateways like OpenRouter accept top-level `cache_control` on OpenAI Chat and
/// Responses requests to enable Anthropic caching. Existing markers are left alone
/// so callers managing their own breakpoints stay within Anthropic's 4-block limit.
pub(crate) fn apply_anthropic_cache_control_if_target(
    body: &mut Map<String, Value>,
    request: &LlmRequest,
) {
    if !is_anthropic_model(request.model.as_deref()) || map_has_cache_control(body) {
        return;
    }
    if let Some(cache_control) = anthropic_cache_control(request) {
        body.insert("cache_control".to_string(), cache_control);
    }
}

fn map_has_cache_control(map: &Map<String, Value>) -> bool {
    if map.contains_key("cache_control") {
        return true;
    }
    map.iter().any(|(key, value)| {
        // Ignore embedded preservation envelopes from earlier hops.
        key != crate::util::SWITCHYARD_METADATA_KEY && value_has_cache_control(value)
    })
}

fn value_has_cache_control(value: &Value) -> bool {
    match value {
        Value::Object(map) => map_has_cache_control(map),
        Value::Array(items) => items.iter().any(value_has_cache_control),
        _ => false,
    }
}

/// Leaves Anthropic server tools out of a request encoded for another format.
///
/// Server tools (a `type` other than `custom`, such as `advisor_20260301` or
/// `web_search_20250305`) are run by the Anthropic provider, not the model's client, and
/// decode as [`Tool::Provider`] so an Anthropic re-encode keeps them. A translated request
/// must not offer the model a tool nobody runs, so the other formats drop them: a lossy
/// conversion that is reported, and rejected under `LossyConversionPolicy::Reject`.
///
/// A `tool_choice` that forces a dropped tool is dropped with it, and so is a required
/// choice when no tool is left, so the encoded request never forces a call it cannot make.
pub(crate) fn without_anthropic_server_tools<'a>(
    tools: &'a [Tool],
    tool_choice: Option<&'a ToolChoice>,
    diagnostics: &mut Vec<TranslationDiagnostic>,
    policy: &TranslationPolicy,
) -> Result<(Cow<'a, [Tool]>, Option<&'a ToolChoice>)> {
    let is_server_tool = |tool: &Tool| {
        matches!(tool, Tool::Provider { provider, .. }
            if provider.as_str() == WireFormat::AnthropicMessages.as_str())
    };
    if !tools.iter().any(is_server_tool) {
        return Ok((Cow::Borrowed(tools), tool_choice));
    }
    let mut kept = Vec::with_capacity(tools.len());
    let mut tool_choice = tool_choice;
    for tool in tools {
        if let Tool::Provider { raw, .. } = tool
            && is_server_tool(tool)
        {
            let kind = raw.get("type").and_then(Value::as_str).unwrap_or("unknown");
            push_lossy(
                diagnostics,
                policy,
                format!("dropped Anthropic server tool {kind}; only Anthropic targets run it"),
            )?;
            if let Some(ToolChoice::Tool { name }) = tool_choice
                && raw.get("name").and_then(Value::as_str) == Some(name.as_str())
            {
                tool_choice = None;
            }
        } else {
            kept.push(tool.clone());
        }
    }
    // With every tool dropped there is nothing left to require.
    if kept.is_empty() && matches!(tool_choice, Some(ToolChoice::Required)) {
        tool_choice = None;
    }
    Ok((Cow::Owned(kept), tool_choice))
}

/// Converts an OpenAI allowed-tools policy to a restricted function list and mode.
pub(crate) fn allowed_function_tools(
    request: &LlmRequest,
) -> Result<Option<(Vec<Tool>, ToolChoice)>> {
    let Some(ToolChoice::Raw(choice)) = &request.tool_choice else {
        return Ok(None);
    };
    if choice.get("type").and_then(Value::as_str) != Some("allowed_tools") {
        return Ok(None);
    }
    let policy = choice.get("allowed_tools").unwrap_or(choice);
    let (mode, names) = allowed_function_policy(policy, &request.tools)?;
    // Filter the catalog, rather than rebuilding it from selectors, to retain definitions
    // and avoid duplicating tools when the allowed list repeats a name.
    let tools = request
        .tools
        .iter()
        .filter(|tool| {
            tool.function()
                .is_some_and(|tool| names.contains(&tool.name))
        })
        .cloned()
        .collect();
    Ok(Some((tools, mode)))
}

/// Reads the mode and selected function names from a Chat or Responses allowed-tools policy.
pub(crate) fn allowed_function_policy(
    policy: &Value,
    tools: &[Tool],
) -> Result<(ToolChoice, Vec<String>)> {
    let error = || {
        TranslationError::LossyConversion(
            "allowed_tools translation requires auto or required mode \
             and a nonempty subset of known function tools"
                .to_string(),
        )
    };
    let mode = match policy.get("mode").and_then(Value::as_str) {
        Some("auto") => ToolChoice::Auto,
        Some("required") => ToolChoice::Required,
        _ => return Err(error()),
    };
    let allowed = policy
        .get("tools")
        .and_then(Value::as_array)
        .ok_or_else(error)?;
    if allowed.is_empty() {
        return Err(error());
    }
    let mut names = Vec::with_capacity(allowed.len());
    for tool in allowed {
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            return Err(error());
        }
        let function = tool.get("function").unwrap_or(tool);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(error)?;
        let name = match function.get("namespace").and_then(Value::as_str) {
            Some(namespace) if !namespace.is_empty() => {
                crate::codex_namespaces::qualified_tool_name(namespace, name)
            }
            _ => name.to_string(),
        };
        if !tools
            .iter()
            .filter_map(Tool::function)
            .any(|tool| tool.name == name)
        {
            return Err(error());
        }
        names.push(name);
    }
    Ok((mode, names))
}

/// Returns whether a role name is recognized by a supported provider API.
pub(crate) fn is_known_role_name(name: &str) -> bool {
    matches!(
        name,
        "system" | "developer" | "user" | "assistant" | "tool" | "function"
    )
}

/// Extracts text-like blocks and joins them for text-only provider fields.
pub(crate) fn text_from_blocks(content: &[ContentBlock], separator: &str) -> String {
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            ContentBlock::Refusal { text } => Some(text.as_str()),
            ContentBlock::Unknown { raw, .. } => raw.as_str(),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(separator)
}

/// Extracts private reasoning blocks without mixing them into visible text.
pub(crate) fn reasoning_text_from_blocks(content: &[ContentBlock], separator: &str) -> String {
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Reasoning { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(separator)
}

/// Extracts displayable text from structured reasoning details.
pub(crate) fn reasoning_text_from_details(details: &[Value]) -> Option<String> {
    let parts = details
        .iter()
        .filter_map(Value::as_object)
        .filter_map(|detail| {
            detail
                .get("text")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .or_else(|| {
                    detail
                        .get("summary")
                        .and_then(Value::as_str)
                        .filter(|summary| !summary.is_empty())
                })
        })
        .collect::<Vec<_>>();
    (!parts.is_empty()).then(|| parts.join("\n"))
}

/// Collects reasoning text from a Responses reasoning item's `content` or `summary`
/// array, or from a bare string, into `out`. Empty strings are skipped.
pub(crate) fn collect_responses_reasoning_text(value: Option<&Value>, out: &mut Vec<String>) {
    match value {
        Some(Value::String(text)) if !text.is_empty() => out.push(text.clone()),
        Some(Value::Array(items)) => {
            for item in items {
                match item {
                    Value::String(text) if !text.is_empty() => out.push(text.clone()),
                    Value::Object(object) => {
                        if matches!(
                            object.get("type").and_then(Value::as_str),
                            Some("reasoning_text" | "summary_text" | "text")
                        ) && let Some(text) = object.get("text").and_then(Value::as_str)
                            && !text.is_empty()
                        {
                            out.push(text.to_string());
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// Returns the opaque payload of the first encrypted reasoning detail, if any.
///
/// Two detail shapes are accepted: the documented `{"type": "reasoning.encrypted", "data"}`
/// object, and a verbatim Responses `reasoning` item carrying `encrypted_content` (the shape
/// the buffered request decoder stores when it keeps the provider item whole).
pub(crate) fn encrypted_reasoning_data(details: &[Value]) -> Option<String> {
    details
        .iter()
        .filter_map(Value::as_object)
        .find_map(|detail| match detail.get("type").and_then(Value::as_str) {
            Some("reasoning.encrypted") => detail.get("data").and_then(Value::as_str),
            Some("reasoning") => detail.get("encrypted_content").and_then(Value::as_str),
            _ => None,
        })
        .filter(|data| !data.is_empty())
        .map(ToOwned::to_owned)
}

/// Returns the provider item id recorded on the first `reasoning.encrypted` detail, if any.
/// Encrypted reasoning is bound to the item id it was issued under, so a replay must reuse it.
pub(crate) fn encrypted_reasoning_item_id(details: &[Value]) -> Option<String> {
    details
        .iter()
        .filter_map(Value::as_object)
        .find(|detail| {
            matches!(
                detail.get("type").and_then(Value::as_str),
                Some("reasoning.encrypted" | "reasoning")
            )
        })
        .and_then(|detail| detail.get("id").and_then(Value::as_str))
        .filter(|id| !id.is_empty())
        .map(ToOwned::to_owned)
}

/// Returns the first non-empty string stored under the requested keys.
pub(crate) fn first_nonempty_string<'a>(
    object: &'a Map<String, Value>,
    keys: &[&str],
) -> Option<&'a str> {
    keys.iter().find_map(|key| {
        object
            .get(*key)
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
    })
}

/// Copies unknown provider fields into the IR extension map.
pub(crate) fn provider_extensions(
    object: &Map<String, Value>,
    known: &[&str],
) -> Map<String, Value> {
    let mut extensions = Map::new();
    for (key, value) in object {
        if key != ANTHROPIC_REQUEST_KEY
            && key != CONVERSE_NATIVE_FIELDS_KEY
            && key != OPENAI_REQUEST_KEY
            && !known.contains(&key.as_str())
        {
            extensions.insert(key.clone(), value.clone());
        }
    }
    extensions
}

/// Invalid charges remain unknown so accounting can use configured token rates.
pub(crate) fn provider_cost(value: &Map<String, Value>) -> Option<f64> {
    value
        .get("cost")
        .and_then(Value::as_f64)
        .filter(|cost| cost.is_finite() && *cost >= 0.0)
}

/// Reads `cost_details.upstream_inference_cost` when reported as a finite nonnegative USD amount.
pub(crate) fn cost_details(value: &Map<String, Value>) -> Option<crate::llm::CostDetails> {
    let upstream_inference_cost = value
        .get("cost_details")
        .and_then(|details| details.get("upstream_inference_cost"))
        .and_then(Value::as_f64)
        .filter(|cost| cost.is_finite() && *cost >= 0.0)?;
    Some(crate::llm::CostDetails {
        upstream_inference_cost: Some(upstream_inference_cost),
    })
}

/// Cache duration must survive decoding because one-hour writes can have a different rate.
pub(crate) fn cache_usage_details(
    value: &Map<String, Value>,
    cached: Option<u64>,
    created: Option<u64>,
) -> Option<Box<crate::llm::InputCacheUsage>> {
    let one_hour = value
        .get("cache_creation")
        .and_then(|details| details.get("ephemeral_1h_input_tokens"))
        .and_then(Value::as_u64);
    let mut cache = crate::llm::Usage::cache_details(cached, created);
    if let Some(tokens) = one_hour {
        cache
            .get_or_insert_with(Default::default)
            .cache_creation_1h_input_tokens = Some(tokens);
    }
    cache
}

/// Uses the reported total or sums the available counts. Returns `None` on overflow.
pub(crate) fn total_tokens(usage: &crate::llm::Usage) -> Option<u64> {
    usage.total_tokens.or_else(|| {
        usage
            .input_tokens
            .unwrap_or(0)
            .checked_add(usage.cached_input_tokens().unwrap_or(0))?
            .checked_add(usage.cache_creation_input_tokens().unwrap_or(0))?
            .checked_add(usage.output_tokens.unwrap_or(0))
    })
}

/// These fields preserve provider charges and cache duration across response formats.
pub(crate) fn encode_usage_metadata(mut value: Value, usage: &crate::llm::Usage) -> Value {
    if let Some(cost) = usage
        .provider_cost
        .filter(|cost| cost.is_finite() && *cost >= 0.0)
    {
        value["cost"] = serde_json::json!(cost);
    }
    if let Some(cost) = usage
        .upstream_inference_cost()
        .filter(|cost| cost.is_finite() && *cost >= 0.0)
    {
        if let Some(details) = value.get_mut("cost_details").and_then(Value::as_object_mut) {
            details.insert(
                "upstream_inference_cost".to_string(),
                serde_json::json!(cost),
            );
        } else {
            value["cost_details"] = serde_json::json!({"upstream_inference_cost": cost});
        }
    }
    if let Some(tokens) = usage
        .cache
        .as_ref()
        .and_then(|cache| cache.cache_creation_1h_input_tokens)
    {
        value["cache_creation"] = serde_json::json!({"ephemeral_1h_input_tokens": tokens});
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn encrypted_reasoning_helpers_accept_both_detail_shapes() {
        let documented = vec![json!({"type": "reasoning.encrypted", "data": "blob", "id": "rs_1"})];
        assert_eq!(
            encrypted_reasoning_data(&documented).as_deref(),
            Some("blob")
        );
        assert_eq!(
            encrypted_reasoning_item_id(&documented).as_deref(),
            Some("rs_1")
        );
        let verbatim_item = vec![json!({
            "type": "reasoning", "id": "rs_2", "summary": [], "encrypted_content": "blob2"
        })];
        assert_eq!(
            encrypted_reasoning_data(&verbatim_item).as_deref(),
            Some("blob2")
        );
        assert_eq!(
            encrypted_reasoning_item_id(&verbatim_item).as_deref(),
            Some("rs_2")
        );
        assert_eq!(encrypted_reasoning_data(&[json!({"type": "other"})]), None);
    }

    #[test]
    fn cost_details_preserves_zero_ignores_malformed_and_emits_independently() {
        let decode = |value: Value| cost_details(value.as_object().unwrap());

        assert_eq!(
            decode(json!({"cost_details": {"upstream_inference_cost": 0}}))
                .and_then(|d| d.upstream_inference_cost),
            Some(0.0)
        );
        for invalid in [
            json!({}),
            json!({"cost_details": null}),
            json!({"cost_details": {"upstream_inference_cost": -0.01}}),
            json!({"cost_details": {"upstream_inference_cost": "0.01"}}),
        ] {
            assert_eq!(decode(invalid), None);
        }

        let mut usage = crate::llm::Usage::default();
        usage.set_upstream_inference_cost(0.0);
        let encoded = encode_usage_metadata(json!({"prompt_tokens": 9}), &usage);
        assert_eq!(encoded.get("cost"), None);
        assert_eq!(
            encoded["cost_details"],
            json!({"upstream_inference_cost": 0.0})
        );
    }

    #[test]
    fn anthropic_model_detection_matches_direct_gateway_and_bedrock_ids() {
        for (model, expected) in [
            (Some("claude-sonnet-4-5"), true),
            (Some("anthropic/claude-opus-4.6:beta"), true),
            (Some("us.anthropic.claude-sonnet-5-5"), true),
            (
                Some("arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-6"),
                true,
            ),
            (Some("openai/gpt-5.6-sol"), false),
            (Some("claudette"), false),
            (None, false),
        ] {
            assert_eq!(is_anthropic_model(model), expected, "{model:?}");
        }
    }
}
