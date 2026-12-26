// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! This command prices recorded usage and predicts the next call without reading prompt text.

use std::collections::{BTreeMap, HashMap};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use switchyard_costs::session::{
    InputCacheUsage, LlmRequest, Metadata, ModelCallObservation, ModelId, ObservedCall,
    PredictionMethod, PredictionRequest, SessionCall, SessionState, Usage, UsagePrediction,
};
use switchyard_costs::{CostTotals, EstimatedCostComparison, Pricing, RecordedCost};

const HELP: &str = r#"Usage: switchyard-quote [--pricing-file FILE]

Read one JSON object from stdin and write one JSON report to stdout.
Use the bundled rates or supply a TOML or JSON pricing file. Model IDs match exactly.

Example:
{"calls":[{"model":"a","prompt_tokens":100,"cached_tokens":60,"completion_tokens":5}],"alternatives":["b"]}

prompt_tokens includes cached_tokens and cache_creation_tokens. cache_creation_1h_tokens
is part of cache_creation_tokens. Omit a cache count for zero, or use null for unknown.
provider_reported_usd records a charge independently of the token estimate. Each total
shows the known subtotal, the number of unknown calls and the full total when available.

For a prediction, supply calls in completion order with session_id, target (defaults to
model), agent_id (defaults to the root agent), success and prompt_bytes. Only calls with
success=true contribute samples. Measure all prompt sizes the same way. Add a next_call
object with session_id, agent_id, prompt_bytes
and targets, an array of {"target":"route","model":"a"} objects. The first target is
the comparison baseline. A null prediction means the session lacks enough samples."#;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    calls: Vec<Call>,
    alternatives: Option<Vec<String>>,
    next_call: Option<NextCall>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Call {
    model: Option<ModelId>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    #[serde(default = "zero")]
    cached_tokens: Option<u64>,
    #[serde(default = "zero")]
    cache_creation_tokens: Option<u64>,
    #[serde(default = "zero")]
    cache_creation_1h_tokens: Option<u64>,
    provider_reported_usd: Option<f64>,
    session_id: Option<String>,
    target: Option<ModelId>,
    agent_id: Option<String>,
    prompt_bytes: Option<u64>,
    success: Option<bool>,
}

fn zero() -> Option<u64> {
    Some(0)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NextCall {
    session_id: String,
    agent_id: Option<String>,
    prompt_bytes: u64,
    targets: Vec<Target>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Target {
    target: ModelId,
    model: ModelId,
}

#[derive(Serialize)]
struct Report<'a> {
    pricing_blake3: &'a str,
    calls: Vec<Quote<'a>>,
    totals: Totals<'a>,
    next_call: Vec<Prediction<'a>>,
}

#[derive(Serialize)]
struct Quote<'a> {
    provider_reported_usd: Option<f64>,
    estimated_usd: Option<f64>,
    input_usd: Option<f64>,
    output_usd: Option<f64>,
    cache_read_usd: Option<f64>,
    cache_write_usd: Option<f64>,
    no_cache_usd: Option<f64>,
    alternatives: BTreeMap<&'a str, Option<f64>>,
}

#[derive(Default, Serialize)]
struct Totals<'a> {
    provider_reported: CostTotals,
    estimated: CostTotals,
    no_cache: CostTotals,
    alternatives: BTreeMap<&'a str, CostTotals>,
}

#[derive(Serialize)]
struct Prediction<'a> {
    #[serde(flatten)]
    target: &'a Target,
    usage: Option<UsagePrediction>,
    estimated_usd: Option<f64>,
    comparison: Option<EstimatedCostComparison>,
}

fn validate_id(id: &str) -> Result<(), &'static str> {
    if id.is_empty() || id.trim() != id {
        return Err("IDs must be nonempty and have no leading or trailing whitespace");
    }
    Ok(())
}

impl Call {
    fn usage(&self, for_prediction: bool) -> Result<Usage, &'static str> {
        for id in [
            self.model.as_deref(),
            self.target.as_deref(),
            self.session_id.as_deref(),
            self.agent_id.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            validate_id(id)?;
        }
        if self.provider_reported_usd.is_some_and(|usd| usd < 0.0) {
            return Err("provider_reported_usd cannot be negative");
        }
        let read = self.cached_tokens;
        let write = self.cache_creation_tokens;
        let hour = self.cache_creation_1h_tokens;
        if let (Some(hour), Some(write)) = (hour, write)
            && hour > write
        {
            return Err("cache_creation_1h_tokens exceeds cache_creation_tokens");
        }
        // Even a partial record has a lower bound on the prompt size.
        let cached = read
            .unwrap_or(0)
            .checked_add(write.or(hour).unwrap_or(0))
            .ok_or("cache counts overflow")?;
        if self.prompt_tokens.is_some_and(|prompt| cached > prompt) {
            return Err("cache reads plus writes exceed prompt_tokens");
        }
        let known = read.is_some() && write.is_some() && hour.is_some();
        Ok(Usage {
            provider_cost: self.provider_reported_usd,
            input_tokens: self.prompt_tokens.filter(|_| known).map(|n| n - cached),
            output_tokens: self.completion_tokens,
            // The predictor needs explicit zero reads as evidence of a cache miss.
            cache: (known && (for_prediction || cached > 0)).then(|| {
                Box::new(InputCacheUsage {
                    cached_input_tokens: read,
                    cache_creation_input_tokens: write,
                    cache_creation_1h_input_tokens: hour,
                })
            }),
            ..Usage::default()
        })
    }
}

impl<'a> Totals<'a> {
    fn quote(&mut self, pricing: &Pricing, call: &Call, usage: &Usage) -> Quote<'a> {
        let model = call.model.as_deref();
        let estimate = model
            .and_then(|id| pricing.estimate_components(id, usage))
            .unwrap_or_default();
        let no_cache = model.and_then(|id| {
            pricing.estimate(
                id,
                &Usage {
                    input_tokens: call.prompt_tokens,
                    output_tokens: call.completion_tokens,
                    ..Usage::default()
                },
            )
        });
        self.provider_reported
            .add(RecordedCost::from_provider(usage));
        self.estimated.add(estimate.cost);
        self.no_cache.add(no_cache);
        let alternatives = self
            .alternatives
            .iter_mut()
            .map(|(&id, total)| {
                let cost = pricing.estimate(id, usage);
                total.add(cost);
                (id, cost.map(|cost| cost.usd))
            })
            .collect();
        Quote {
            provider_reported_usd: call.provider_reported_usd,
            estimated_usd: estimate.cost.map(|cost| cost.usd),
            input_usd: estimate.input_usd,
            output_usd: estimate.output_usd,
            cache_read_usd: estimate.cache_read_usd,
            cache_write_usd: estimate.cache_write_usd,
            no_cache_usd: no_cache.map(|cost| cost.usd),
            alternatives,
        }
    }
}

struct History<'a> {
    next: &'a NextCall,
    models: HashMap<&'a ModelId, &'a ModelId>,
    session: SessionState,
    request: Arc<LlmRequest>,
}

impl<'a> History<'a> {
    fn new(next: &'a NextCall) -> Result<Self, &'static str> {
        validate_id(&next.session_id)?;
        if let Some(agent) = &next.agent_id {
            validate_id(agent)?;
        }
        if next.targets.is_empty() || next.prompt_bytes == 0 {
            return Err("next_call needs at least one target and a positive prompt_bytes count");
        }
        let mut models = HashMap::new();
        for target in &next.targets {
            validate_id(&target.model)?;
            validate_id(&target.target)?;
            if models.insert(&target.target, &target.model).is_some() {
                return Err("duplicate next_call target");
            }
        }
        Ok(Self {
            next,
            models,
            session: SessionState::new(&next.session_id, Vec::new()),
            request: Arc::default(),
        })
    }

    fn record(&mut self, call: Call, usage: Usage) -> Result<(), Box<dyn std::error::Error>> {
        let Some(model) = call.model else {
            return Ok(());
        };
        let target = call.target.as_ref().unwrap_or(&model);
        if self.models.get(target).is_some_and(|id| **id != model) {
            return Err(
                format!("target {target:?} served a different model in this session").into(),
            );
        }
        let mut record = SessionCall::new(ObservedCall {
            request: Arc::clone(&self.request),
            response: None,
            outcome: ModelCallObservation {
                logical_call_id: None,
                selected_model: model,
                duration: Duration::ZERO,
                is_success: true,
                usage: Some(usage),
            },
        });
        record.request_metadata = Some(Metadata {
            agent_id: call.agent_id,
            ..Metadata::default()
        });
        if let Some(target) = call.target {
            record.response_metadata = Some(Metadata {
                served_model: Some(target),
                ..Metadata::default()
            });
        }
        if let Some(bytes) = call.prompt_bytes {
            record.record_sent_request(bytes);
        }
        self.session.append_call(record)?;
        Ok(())
    }

    fn predict(&self, pricing: &Pricing) -> Vec<Prediction<'a>> {
        let mut predictions: Vec<Prediction<'a>> = Vec::with_capacity(self.next.targets.len());
        for target in &self.next.targets {
            let request = PredictionRequest::NextCall {
                agent_id: self.next.agent_id.as_deref(),
                target: &target.target,
                prompt_bytes: self.next.prompt_bytes,
                method: PredictionMethod::CalibrationSamples,
            };
            let usage = self.session.predict_cost(request).usage;
            let comparison = usage.as_ref().and_then(|candidate| {
                let first = predictions.first()?;
                pricing.compare_estimates(
                    (&first.target.model, first.usage.as_ref()?),
                    (&target.model, candidate),
                )
            });
            let estimated_usd = match comparison {
                Some(quote) if quote.includes_output => Some(quote.candidate_usd),
                _ => usage.and_then(|u| {
                    pricing
                        .estimate(&target.model, &u.usage(true))
                        .map(|cost| cost.usd)
                }),
            };
            predictions.push(Prediction {
                target,
                usage,
                estimated_usd,
                comparison,
            });
        }
        predictions
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let path = match args.as_slice() {
        [] => None,
        [flag, path] if flag == "--pricing-file" => Some(Path::new(path)),
        [flag] if flag == "--help" || flag == "-h" => {
            println!("{HELP}");
            return Ok(());
        }
        _ => return Err("usage: switchyard-quote [--pricing-file FILE]".into()),
    };
    let (pricing, fingerprint) = Pricing::load_with_fingerprint(path)?;
    let mut input = io::stdin().lock();
    // Serde also accepts positional arrays for structs. Require named fields here.
    loop {
        let bytes = input.fill_buf()?;
        match bytes.iter().find(|b| !b.is_ascii_whitespace()) {
            Some(b'{') => break,
            None if !bytes.is_empty() => {
                let len = bytes.len();
                input.consume(len);
            }
            _ => return Err("expected a JSON object on stdin".into()),
        }
    }
    let request: Request = serde_json::from_reader(input)?;
    let mut history = request.next_call.as_ref().map(History::new).transpose()?;
    let mut totals = Totals::default();
    for id in request.alternatives.iter().flatten() {
        validate_id(id)?;
        if totals
            .alternatives
            .insert(id, CostTotals::default())
            .is_some()
        {
            return Err(format!("duplicate alternative model {id:?}").into());
        }
    }
    let mut calls = Vec::with_capacity(request.calls.len());
    for (index, call) in request.calls.into_iter().enumerate() {
        let session = history.as_mut().filter(|history| {
            call.session_id.as_deref() == Some(history.session.session_id())
                && call.success == Some(true)
        });
        let usage = call
            .usage(session.is_some())
            .map_err(|error| format!("calls[{index}]: {error}"))?;
        calls.push(totals.quote(&pricing, &call, &usage));
        if let Some(session) = session {
            session.record(call, usage)?;
        }
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer(
        &mut out,
        &Report {
            pricing_blake3: fingerprint.to_hex().as_str(),
            calls,
            totals,
            next_call: history.map(|h| h.predict(&pricing)).unwrap_or_default(),
        },
    )?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("switchyard-quote: {error}");
            ExitCode::FAILURE
        }
    }
}
