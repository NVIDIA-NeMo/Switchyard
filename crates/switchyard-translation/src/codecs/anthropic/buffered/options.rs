// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::codecs::structured_output::decode_openai_schema_enforcement;
use std::collections::HashSet;

impl Conversion<'_> {
    pub(super) fn read_format(&mut self, body: &Value) -> Result<Option<Value>> {
        let format = body["output_config"]
            .get("format")
            .or_else(|| body.get("output_format"));
        let Some(f) = format else { return Ok(None) };
        let problem = if !f.is_object() {
            "Anthropic structured output format is not an object; the requested format was dropped"
        } else if f["type"] != "json_schema" {
            "Anthropic structured output maps only a json_schema format; the requested format was dropped"
        } else if !f["schema"].is_object() {
            "Anthropic structured output requires format.schema to be an object; the requested format was dropped"
        } else {
            return Ok(Some(
                json!({"json_schema":{"name":"response","schema":f["schema"]},"type":"json_schema"}),
            ));
        };
        self.loss(problem)?;
        Ok(None)
    }

    fn write_format(&mut self, params: &OutputParams, out: &mut Value) -> Result<()> {
        let Some(f) = &params.response_format else {
            if params.is_schema_enforced == Some(true) {
                self.loss(
                    "Structured-output schema enforcement requires a response format with a schema",
                )?;
            }
            return Ok(());
        };
        if f["type"] != "json_schema" || !f["json_schema"].is_object() {
            return self.loss(
                "Anthropic structured output requires an OpenAI JSON schema response format",
            );
        }
        let Some(mut schema) = f["json_schema"].get("schema").cloned() else {
            return self.loss("Anthropic structured output requires json_schema.schema");
        };
        if !params
            .is_schema_enforced
            .or_else(|| decode_openai_schema_enforcement(Some(f)))
            .unwrap_or(true)
        {
            self.loss("Anthropic structured output enforces the schema; advisory schema enforcement was strengthened")?;
        }
        if prune(&mut schema) {
            self.loss("Anthropic structured output dropped unsupported JSON Schema constraints")?;
        }
        out["output_config"]["format"] = json!({"schema":schema,"type":"json_schema"});
        Ok(())
    }

    pub(super) fn write_settings(&mut self, req: &LlmRequest, out: &mut Value) -> Result<()> {
        let native = common::is_anthropic_request(req);
        let extras = &req.extensions.fields;
        if native {
            for key in [
                "inference_geo",
                "service_tier",
                "stop_sequences",
                "metadata",
                "cache_control",
                "container",
                "speed",
                "diagnostics",
                "fallback_credit_token",
            ] {
                if let Some(v) = extras.get(key) {
                    out[key] = v.clone();
                }
            }
        }
        if out.get("stop_sequences").is_none() {
            match extras.get("stop") {
                Some(v @ Value::String(_)) => out["stop_sequences"] = json!([v]),
                Some(v @ Value::Array(_)) => out["stop_sequences"] = v.clone(),
                _ => {}
            }
        }
        out["max_tokens"] = json!(req.output.max_output_tokens.unwrap_or(64_000));
        let temp = req
            .sampling
            .temperature
            .map(|n| common::scale_temperature(n, MAX_IR_TEMPERATURE, MAX_TEMPERATURE));
        for (name, n, default) in [
            ("temperature", temp, DEFAULT_TEMPERATURE),
            ("top_p", req.sampling.top_p, DEFAULT_TOP_P),
        ] {
            if let Some(v) = n.filter(|v| *v != default) {
                self.loss(format!("deprecated {name} parameter with non-default value {v} is omitted from Anthropic Messages requests"))?;
            }
        }
        if let Some(v) = req.sampling.top_k {
            self.loss(format!("deprecated top_k parameter with value {v} is omitted from Anthropic Messages requests"))?;
        }
        if req.stream {
            out["stream"] = json!(true);
        }
        if native && let Some(raw) = &req.reasoning.raw {
            out["thinking"] = raw.clone();
        }
        if let Some(effort) = &req.reasoning.effort {
            if out.get("thinking").is_none() {
                out["thinking"] = json!({"type":"adaptive"});
            }
            out["output_config"] = json!({"effort":effort});
        }
        self.write_format(&req.output, out)
    }
}

fn prune(node: &mut Value) -> bool {
    let mut changed = false;
    match node {
        Value::Array(nodes) => {
            for child in nodes {
                changed |= prune(child);
            }
        }
        Value::Object(fields) => {
            fields.retain(|k, v| {
                match k.as_str() {
                    "minimum" | "maximum" | "maxLength" | "minLength" => {
                        changed = true;
                        return false;
                    }
                    "$defs" | "definitions" | "properties" | "patternProperties"
                    | "dependencies" | "dependentSchemas" => {
                        if let Some(schemas) = v.as_object_mut() {
                            for child in schemas.values_mut() {
                                changed |= prune(child);
                            }
                        }
                    }
                    "additionalProperties"
                    | "unevaluatedProperties"
                    | "propertyNames"
                    | "contentSchema"
                    | "items"
                    | "prefixItems"
                    | "additionalItems"
                    | "unevaluatedItems"
                    | "contains"
                    | "if"
                    | "else"
                    | "then"
                    | "not"
                    | "oneOf"
                    | "allOf"
                    | "anyOf" => changed |= prune(v),
                    _ => {}
                }
                true
            });
        }
        _ => {}
    }
    changed
}

pub(super) fn read_tools(value: &Value) -> Vec<Tool> {
    let Some(items) = value.as_array() else {
        return vec![];
    };
    let mut tools = Vec::new();
    for item in items.iter().filter(|v| v.is_object()) {
        if item["type"].as_str().is_some_and(|k| k != "custom") {
            tools.push(Tool::Provider {
                raw: item.clone(),
                provider: FORMAT.into(),
            });
        } else if let Some(name) = item["name"].as_str().filter(|s| !s.is_empty()) {
            tools.push(Tool::Function(ToolDefinition {
                description: string(&item["description"]),
                name: name.into(),
                strict: item["strict"].as_bool(),
                parameters: item
                    .get("input_schema")
                    .cloned()
                    .unwrap_or_else(|| json!({})),
            }));
        }
    }
    tools
}

pub(super) fn read_choice(v: &Value) -> ToolChoice {
    match v.as_str().or_else(|| v["type"].as_str()) {
        Some("none") => ToolChoice::None,
        Some("any") => ToolChoice::Required,
        Some("auto") => ToolChoice::Auto,
        Some("tool") => string(&v["name"])
            .map(|name| ToolChoice::Tool { name })
            .unwrap_or_else(|| ToolChoice::Raw(v.clone())),
        _ => ToolChoice::Raw(v.clone()),
    }
}

pub(super) fn write_tools(
    out: &mut Value,
    tools: &[Tool],
    choice: Option<&ToolChoice>,
    parallel: Option<bool>,
) -> Result<()> {
    if !tools.is_empty() {
        let mut seen = HashSet::new();
        let mut list = Vec::with_capacity(tools.len());
        for tool in tools {
            if let Tool::Provider { raw, provider } = tool
                && provider.as_str() == FORMAT.as_str()
            {
                list.push(raw.clone());
                continue;
            }
            let f = tool.function().ok_or_else(|| {
                TranslationError::LossyConversion(
                    "MCP and provider tool encoding is not implemented".into(),
                )
            })?;
            if !seen.insert(&f.name) {
                return Err(invalid(
                    "$.tools",
                    format!("duplicate tool name: {:?}", f.name),
                ));
            }
            let mut item = json!({"description":f.description.as_deref().unwrap_or(""), "name":f.name, "input_schema":f.parameters});
            if let Some(strict) = f.strict {
                item["strict"] = json!(strict);
            }
            list.push(item);
        }
        out["tools"] = Value::Array(list);
    }
    if choice.is_some() || (!tools.is_empty() && parallel.is_some()) {
        let mut mode = match choice {
            Some(ToolChoice::Raw(raw)) => raw.clone(),
            Some(ToolChoice::Tool { name }) => json!({"type":"tool","name":name}),
            Some(ToolChoice::None) => json!({"type":"none"}),
            Some(ToolChoice::Required) => json!({"type":"any"}),
            Some(ToolChoice::Auto) | None => json!({"type":"auto"}),
        };
        if let Some(enabled) = parallel
            && mode.is_object()
            && mode["type"] != "none"
        {
            mode["disable_parallel_tool_use"] = json!(!enabled);
        }
        out["tool_choice"] = mode;
    }
    Ok(())
}

pub(super) fn read_usage(v: &Value) -> Usage {
    let Some(fields) = v.as_object() else {
        return Usage::default();
    };
    let tokens = |name: &str| v[name].as_u64();
    let input = tokens("input_tokens");
    let output = tokens("output_tokens");
    let read = tokens("cache_read_input_tokens");
    let write = tokens("cache_creation_input_tokens");
    let details = &v["output_tokens_details"];
    Usage {
        cache: common::cache_usage_details(fields, read, write),
        input_tokens: input,
        output_tokens: output,
        total_tokens: input
            .zip(output)
            .map(|(i, o)| i + read.unwrap_or_default() + write.unwrap_or_default() + o),
        reasoning_tokens: details["thinking_tokens"]
            .as_u64()
            .or_else(|| details["reasoning_tokens"].as_u64()),
        cost_details: common::cost_details(fields),
        provider_cost: common::provider_cost(fields),
    }
}

pub(super) fn write_usage(usage: &Usage) -> Value {
    let mut out = json!({"output_tokens":usage.output_tokens.unwrap_or_default(), "input_tokens":usage.input_tokens.unwrap_or_default()});
    for (key, count) in [
        ("cache_read_input_tokens", usage.cached_input_tokens()),
        (
            "cache_creation_input_tokens",
            usage.cache_creation_input_tokens(),
        ),
    ] {
        if let Some(n) = count {
            out[key] = json!(n);
        }
    }
    if let Some(n) = usage.reasoning_tokens {
        out["output_tokens_details"] = json!({"thinking_tokens":n});
    }
    common::encode_usage_metadata(out, usage)
}
