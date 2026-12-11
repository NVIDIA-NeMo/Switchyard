// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prune Python file reads on the selected model's outbound request.

mod python;
mod wire;

use super::RequestProcessor;
use async_trait::async_trait;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use python::{Method, Read};
use tokio::sync::OnceCell;

type Selection = Arc<OnceCell<Vec<Range<usize>>>>;
use serde_json::json;
use switchyard_observability::{ModelCallObservation, RunObservation, RunObserver};
use switchyard_protocol::{
    BooleanEstimate, ChoiceOption, ContentBlock, DecisionKind, DecisionQuestion, DecisionRequest,
    DecisionValue, LlmRequest, ModelId, Role, RoutedDecisionClient,
};

/// Selects whole functions or methods from results of one registered read tool.
pub struct ToolOutputPruner {
    tool: String,
    model: ModelId,
    client: Arc<dyn RoutedDecisionClient>,
    timeout: Duration,
    // Replayed histories and fallbacks reuse line ranges without retaining source text.
    selections: Mutex<VecDeque<(blake3::Hash, Selection)>>,
}

impl ToolOutputPruner {
    /// Use the configured decision model to score reads with a context_focus_question argument.
    pub fn new(
        tool: String,
        model: ModelId,
        client: Arc<dyn RoutedDecisionClient>,
        timeout: Duration,
    ) -> Self {
        Self {
            tool,
            model,
            client,
            timeout,
            selections: Mutex::default(),
        }
    }
}

#[async_trait]
impl RequestProcessor for ToolOutputPruner {
    async fn prepare(
        &self,
        _target: &ModelId,
        request: &mut LlmRequest,
        observer: Option<&RunObserver>,
    ) {
        let _ = tokio::time::timeout(self.timeout, self.prepare_reads(request, observer)).await;
    }
}

impl ToolOutputPruner {
    async fn prepare_reads(&self, request: &mut LlmRequest, observer: Option<&RunObserver>) {
        if request
            .tools
            .iter()
            .filter_map(|tool| tool.function())
            .any(|tool| {
                tool.name == self.tool
                    && tool.parameters["properties"]
                        .get("context_focus_question")
                        .is_some()
            })
        {
            let prompt = format!(
                "When calling {}, put the specific question you want the code to answer in context_focus_question. Omit it when you need the full read.",
                self.tool
            );
            let already_present = request.instructions.iter().flat_map(|i| &i.content).any(|b| {
                matches!(b, ContentBlock::Text { text } if text.lines().any(|line| line == prompt))
            });
            if !already_present {
                crate::prepend_system_prompt(request, &prompt);
            }
        }
        let mut bodies = request.preservation.requests.iter_mut();
        let mut preserved = bodies
            .next()
            .map(|(format, body)| (wire::result_paths(format, body), body));
        if bodies.next().is_some() {
            return;
        }
        let mut questions = HashMap::new();
        for message in &mut request.messages {
            for block in &mut message.content {
                match block {
                    ContentBlock::ToolCall(call) if message.role == Role::Assistant => {
                        questions.remove(&call.id);
                        if call.name == self.tool
                            && !call.id.is_empty()
                            && let Some(q) = call.arguments["context_focus_question"].as_str()
                            && !q.trim().is_empty()
                        {
                            questions.insert(call.id.clone(), q.to_owned());
                        }
                    }
                    ContentBlock::ToolResult(result)
                        if matches!(message.role, Role::User | Role::Tool) =>
                    {
                        let Some(question) = questions.remove(&result.tool_call_id) else {
                            continue;
                        };
                        let [ContentBlock::Text { text }] = result.content.as_mut_slice() else {
                            continue;
                        };
                        if result.is_error == Some(true) || text.chars().nth(500).is_none() {
                            continue;
                        }
                        let wire_text = match preserved.as_mut() {
                            Some((paths, body)) => {
                                let Some(slot) = paths
                                    .get(&result.tool_call_id)
                                    .and_then(Option::as_ref)
                                    .and_then(|path| body.pointer_mut(path))
                                    .filter(|slot| slot.as_str() == Some(text))
                                else {
                                    continue;
                                };
                                Some(slot)
                            }
                            None => None,
                        };
                        if let Some(after) = self.prune(text, &question, observer).await {
                            if let Some(slot) = wire_text {
                                *slot = json!(after);
                            }
                            *text = after;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    async fn prune(
        &self,
        text: &str,
        focus: &str,
        observer: Option<&RunObserver>,
    ) -> Option<String> {
        let mut hash = blake3::Hasher::new();
        hash.update(&focus.len().to_le_bytes())
            .update(focus.as_bytes())
            .update(text.as_bytes());
        let key = hash.finalize();
        let selection = {
            let mut selections = self.selections.lock();
            if let Some((_, hit)) = selections.iter().find(|(k, _)| k == &key) {
                Arc::clone(hit)
            } else {
                if selections.len() == 256 {
                    selections.pop_front();
                }
                let cell = Arc::new(OnceCell::new());
                selections.push_back((key, Arc::clone(&cell)));
                cell
            }
        };
        let kept = selection
            .get_or_try_init(|| async {
                let read = Read::parse(text).ok_or(())?;
                self.select(&read, focus, observer).await.ok_or(())
            })
            .await
            .ok()?;
        python::render(text, kept)
    }

    async fn select(
        &self,
        read: &Read,
        focus: &str,
        observer: Option<&RunObserver>,
    ) -> Option<Vec<Range<usize>>> {
        let mut kept = Vec::new();
        for methods in read.methods.chunks(48) {
            let request = decision_request(&self.model, focus, &read.numbered, methods);
            let started = Instant::now();
            let result = self.client.call(request).await;
            if let Some(observer) = observer {
                observer(RunObservation::DecisionCall(ModelCallObservation {
                    selected_model: self.model.clone(),
                    is_success: result.is_ok(),
                    duration: started.elapsed(),
                    usage: result.as_ref().ok().map(|r| r.usage.clone()),
                }));
            }
            let answers = result.ok()?.answers;
            for (i, method) in methods.iter().enumerate() {
                let DecisionValue::Boolean(BooleanEstimate::ProbabilityTrue(p)) =
                    answers.get(&format!("m{i}"))?.value
                else {
                    return None;
                };
                if !(0.0..=1.0).contains(&p.0) {
                    return None;
                }
                if p.0 >= 0.5 {
                    kept.push(method.lines.clone())
                }
            }
        }
        Some(kept)
    }
}

fn decision_request(
    model: &ModelId,
    focus: &str,
    numbered: &str,
    methods: &[Method],
) -> DecisionRequest {
    let mut catalog = Vec::new();
    let mut options = Vec::new();
    let mut questions = BTreeMap::new();
    for (i, method) in methods.iter().enumerate() {
        let key = format!("m{i}");
        let name = &method.name;
        catalog.push(format!(
            "{key}  {name}  lines {}-{}",
            method.lines.start + 1,
            method.lines.end
        ));
        options.push(ChoiceOption {
            id: key.clone(),
            description: Some(json!(name)),
        });
        questions.insert(key.clone(), DecisionQuestion {
            instructions: json!(format!("Does complete method {key} ({name}) contain direct evidence needed to answer the original focus question? Drop incidental or merely related code.")),
            kind: DecisionKind::Boolean { true_description: None, false_description: None },
        });
    }
    options.push(ChoiceOption {
        id: "none".into(),
        description: Some(json!("None contains useful direct evidence")),
    });
    questions.insert("best".into(), DecisionQuestion {
        instructions: json!("Which one complete listed function or method most directly answers the agent's focus question? Select none if none contains useful direct evidence."),
        kind: DecisionKind::Choice { options },
    });
    let catalog = catalog.join("\n");
    DecisionRequest {
        model: Some(model.clone()),
        questions,
        input: json!(format!(
            "Agent's original focus question:\n{focus}\n\nComplete functions or methods available for selection:\n{catalog}\n\nNumbered file-read output:\n{numbered}"
        )),
    }
}
