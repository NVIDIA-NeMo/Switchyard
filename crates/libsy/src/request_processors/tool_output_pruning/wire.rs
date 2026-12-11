// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use serde_json::Value;
use switchyard_protocol::FormatId;

// Same-format encoding can replay the original body. Index its tool results once per request.
pub(super) fn result_paths(format: &FormatId, body: &Value) -> HashMap<String, Option<String>> {
    let mut paths = HashMap::new();
    let mut add = |id: &Value, content: &Value, path: String, block_type: &str| {
        let Some(id) = id.as_str() else { return };
        let path = match content {
            Value::String(_) => Some(path),
            Value::Array(blocks) => match blocks.as_slice() {
                [b] if b["text"].is_string()
                    && (block_type.is_empty() || b["type"] == block_type) =>
                {
                    Some(format!("{path}/0/text"))
                }
                _ => None,
            },
            _ => None,
        };
        paths
            .entry(id.to_owned())
            .and_modify(|p| *p = None)
            .or_insert(path);
    };
    if format.as_str() == "openai_responses" {
        for (i, item) in body["input"].as_array().into_iter().flatten().enumerate() {
            if item["type"] == "function_call_output" {
                add(
                    &item["call_id"],
                    &item["output"],
                    format!("/input/{i}/output"),
                    "input_text",
                );
            }
        }
    } else {
        for (i, msg) in body["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            if format.as_str() == "openai_chat" && msg["role"] == "tool" {
                add(
                    &msg["tool_call_id"],
                    &msg["content"],
                    format!("/messages/{i}/content"),
                    "text",
                );
            } else if msg["role"] == "user"
                && let Some(blocks) = msg["content"].as_array()
            {
                for (j, block) in blocks.iter().enumerate() {
                    match format.as_str() {
                        "anthropic_messages" if block["type"] == "tool_result" => add(
                            &block["tool_use_id"],
                            &block["content"],
                            format!("/messages/{i}/content/{j}/content"),
                            "text",
                        ),
                        "amazon_converse" if block.get("toolResult").is_some() => add(
                            &block["toolResult"]["toolUseId"],
                            &block["toolResult"]["content"],
                            format!("/messages/{i}/content/{j}/toolResult/content"),
                            "",
                        ),
                        _ => {}
                    }
                }
            }
        }
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn finds_only_the_text_of_a_native_tool_result() {
        let outputs = [
            (
                "openai_responses",
                json!({"input":[{"type":"function_call_output","call_id":"a","output":"read"}]}),
            ),
            (
                "anthropic_messages",
                json!({"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"read","cache_control":{"type":"ephemeral"}}]}]}]}),
            ),
            (
                "amazon_converse",
                json!({"messages":[{"role":"user","content":[{"toolResult":{"toolUseId":"a","content":[{"text":"read"}]}}]}]}),
            ),
        ];
        for (format, body) in outputs {
            let paths = result_paths(&format.into(), &body);
            assert_eq!(
                body.pointer(paths["a"].as_ref().unwrap()),
                Some(&json!("read"))
            );
        }
    }
}
