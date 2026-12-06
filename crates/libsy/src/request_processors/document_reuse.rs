// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reference repeated search-result bodies in the current request.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use sha2::{Digest, Sha256};
use switchyard_protocol::{ContentBlock, FormatId, ModelId, Request, Role, WireFormat};

/// One document in a tool result. Offsets are UTF-8 byte boundaries.
pub struct DocumentSpan {
    /// Stable source identifier from the tool.
    pub id: String,
    /// Title as returned in this result.
    pub title: String,
    /// Body only, excluding rank and other search metadata.
    pub body: Range<usize>,
}

/// An earlier full copy still visible in the current conversation.
#[derive(Clone)]
pub struct SourceReference {
    /// Stable document identifier.
    pub id: String,
    /// SHA-256 of the original UTF-8 body.
    pub sha256: String,
    /// One-based ordinal among the registered tool's visible results.
    pub result: usize,
    /// One-based position inside that result.
    pub rank: usize,
}

/// Application-specific document layout and reference text.
pub trait DocumentFormat: Send + Sync {
    /// Return ordered, nonoverlapping body spans. An unrecognized result yields no spans.
    fn documents(&self, content: &str) -> Vec<DocumentSpan>;
    /// Format the text that replaces a repeated body.
    fn reference(&self, first: &SourceReference) -> String;
}

/// First copies and changed IDs for one visible request. A fresh request starts empty.
#[derive(Default)]
pub struct DocumentIndex {
    first: HashMap<String, Option<(String, SourceReference)>>,
}

impl DocumentIndex {
    /// Identify the zero-based spans whose body can be replaced by an earlier source.
    pub fn matches(
        &mut self,
        text: &str,
        result: usize,
        spans: &[DocumentSpan],
    ) -> Vec<(usize, SourceReference)> {
        let mut end = 0;
        for span in spans {
            if span.id.is_empty()
                || span.body.start < end
                || span.body.is_empty()
                || text.get(span.body.clone()).is_none()
            {
                return Vec::new();
            }
            end = span.body.end;
        }
        let mut replacements = Vec::new();
        for (rank, span) in spans.iter().enumerate() {
            let digest = format!("{:x}", Sha256::digest(text[span.body.clone()].as_bytes()));
            let entry = self.first.entry(span.id.clone());
            match entry {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(Some((
                        span.title.clone(),
                        SourceReference {
                            id: span.id.clone(),
                            sha256: digest,
                            result,
                            rank: rank + 1,
                        },
                    )));
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    if let Some((title, source)) = entry.get() {
                        if title == &span.title && source.sha256 == digest {
                            replacements.push((rank, source.clone()));
                        } else {
                            entry.insert(None);
                        }
                    }
                }
            }
        }
        replacements
    }
}

/// Replace exact repeated spans from one registered tool.
#[derive(Clone)]
pub struct ContextReuse {
    tool: String,
    format: Arc<dyn DocumentFormat>,
}

pub use ContextReuse as DocumentReuse;

impl ContextReuse {
    /// Bind a tool name to its application-owned document format.
    pub fn new(tool: impl Into<String>, format: impl DocumentFormat + 'static) -> Self {
        Self {
            tool: tool.into(),
            format: Arc::new(format),
        }
    }

    fn project(&self, text: &str, result: usize, seen: &mut DocumentIndex) -> Option<String> {
        let spans = self.format.documents(text);
        let replacements = seen.matches(text, result, &spans);
        if replacements.is_empty() {
            return None;
        }
        let mut out = String::with_capacity(text.len());
        let mut pos = 0;
        for (rank, source) in replacements {
            let span = &spans[rank].body;
            out.push_str(&text[pos..span.start]);
            out.push_str(&self.format.reference(&source));
            pos = span.end;
        }
        out.push_str(&text[pos..]);
        Some(out)
    }

    /// Replace repeated spans on one selected target’s outgoing request.
    pub fn prepare(&self, _target: &ModelId, request: &mut Request) {
        let llm = &mut request.llm_request;
        let chat = FormatId::known(WireFormat::OpenAiChat);
        if llm.preservation.requests.keys().any(|key| key != &chat) {
            return;
        }
        let mut selected = HashSet::new();
        let mut seen = DocumentIndex::default();
        let mut original = Vec::new();
        let mut edits = Vec::new();
        for (index, message) in llm.messages.iter().enumerate() {
            for (block, item) in message.content.iter().enumerate() {
                match item {
                    ContentBlock::ToolCall(call) if message.role == Role::Assistant => {
                        if call.name == self.tool {
                            selected.insert(&call.id);
                        } else {
                            selected.remove(&call.id);
                        }
                    }
                    ContentBlock::ToolResult(hit) if selected.contains(&hit.tool_call_id) => {
                        let text = match hit.content.as_slice() {
                            [ContentBlock::Text { text }] => Some(text.as_str()),
                            _ => None,
                        };
                        original.push((hit.tool_call_id.as_str(), text));
                        if let Some(after) =
                            text.and_then(|t| self.project(t, original.len(), &mut seen))
                        {
                            edits.push((index, block, original.len() - 1, after));
                        }
                    }
                    _ => {}
                }
            }
        }
        if edits.is_empty() {
            return;
        }
        if let Some(body) = llm.preservation.requests.get_mut(&chat) {
            let Some(messages) = body.get_mut("messages").and_then(|v| v.as_array_mut()) else {
                return;
            };
            // Match the whole tool history before touching either copy.
            let mut names = HashSet::new();
            let mut positions = Vec::new();
            for (i, m) in messages.iter().enumerate() {
                if m["role"] == "assistant"
                    && let Some(calls) = m["tool_calls"].as_array()
                {
                    for call in calls {
                        if let Some(id) = call["id"].as_str() {
                            if call["function"]["name"] == self.tool {
                                names.insert(id);
                            } else {
                                names.remove(id);
                            }
                        }
                    }
                }
                if m["role"] == "tool"
                    && let Some(id) = m["tool_call_id"].as_str()
                    && names.contains(id)
                {
                    if original.get(positions.len()) != Some(&(id, m["content"].as_str())) {
                        return;
                    }
                    positions.push(i);
                }
            }
            if positions.len() != original.len() {
                return;
            }
            for (_, _, ordinal, after) in &edits {
                messages[positions[*ordinal]]["content"] = serde_json::Value::String(after.clone());
            }
        }
        for (i, b, _, after) in edits {
            if let ContentBlock::ToolResult(hit) = &mut llm.messages[i].content[b] {
                hit.content[0] = ContentBlock::Text { text: after };
            }
        }
    }
}
