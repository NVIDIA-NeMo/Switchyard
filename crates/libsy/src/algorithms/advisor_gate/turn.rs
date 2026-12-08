// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use switchyard_protocol::{AggLlmResponse, ContentBlock, StopReason};

pub(super) fn has_tool_use(agg: &AggLlmResponse) -> bool {
    for turn in &agg.outputs {
        if matches!(turn.stop_reason, Some(StopReason::ToolUse)) {
            return true;
        }
        for part in &turn.content {
            if matches!(part, ContentBlock::ToolCall(_)) {
                return true;
            }
        }
    }
    false
}

fn join_text(agg: &AggLlmResponse, reasoning: bool) -> Option<String> {
    let mut parts =
        agg.outputs
            .iter()
            .flat_map(|turn| &turn.content)
            .filter_map(|part| match (part, reasoning) {
                (ContentBlock::Text { text }, false)
                | (ContentBlock::Reasoning { text, .. }, true) => Some(text.as_str()),
                _ => None,
            });
    let mut joined = parts.next()?.to_owned();
    for part in parts {
        joined.push('\n');
        joined.push_str(part);
    }
    (!joined.is_empty()).then_some(joined)
}

pub(super) fn reasoning_text(agg: &AggLlmResponse) -> Option<String> {
    join_text(agg, true)
}

pub(super) fn visible_text(agg: &AggLlmResponse) -> Option<String> {
    join_text(agg, false)
}
