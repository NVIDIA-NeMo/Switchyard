// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prices recorded calls and predicts next-call usage without reading prompt text.

use std::collections::BTreeMap;
use std::io::{self, Write};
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

const HELP: &str = "\
Usage: switchyard-quote [--pricing-file FILE]
Read one JSON object from stdin and write one JSON report to stdout.
Uses bundled rates or a TOML/JSON pricing file; model IDs match exactly.
prompt_tokens includes cached_tokens and cache_creation_tokens (which includes cache_creation_1h_tokens).
Omit cache counts for 0, or pass null for unknown. provider_reported_usd tracks provider charges separately.
For predictions, pass calls in completion order with session_id, target (default model), agent_id,
success, and prompt_bytes, plus next_call {session_id, agent_id, prompt_bytes, targets:[{target,model}]}.
The first target is the comparison baseline; null prediction means too few samples.";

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
    (!id.is_empty() && id.trim() == id)
        .then_some(())
        .ok_or("IDs must be nonempty and have no leading or trailing whitespace")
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
        let (read, write, hour) = (
            self.cached_tokens,
            self.cache_creation_tokens,
            self.cache_creation_1h_tokens,
        );
        if let (Some(h), Some(w)) = (hour, write)
            && h > w
        {
            return Err("cache_creation_1h_tokens exceeds cache_creation_tokens");
        }
        let cached = read
            .unwrap_or(0)
            .checked_add(write.or(hour).unwrap_or(0))
            .ok_or("cache counts overflow")?;
        if self.prompt_tokens.is_some_and(|prompt| cached > prompt) {
            return Err("cache reads plus writes exceed prompt_tokens");
        }
        let known = read.is_some() && write.is_some() && hour.is_some();
        // The predictor needs explicit zero cache reads to record a cache miss.
        let cache = (known && (for_prediction || cached > 0)).then(|| {
            Box::new(InputCacheUsage {
                cached_input_tokens: read,
                cache_creation_input_tokens: write,
                cache_creation_1h_input_tokens: hour,
            })
        });
        Ok(Usage {
            provider_cost: self.provider_reported_usd,
            // Omit uncached input tokens whenever any cache field is null, because prompt_tokens
            // includes cached and cache-write tokens.
            input_tokens: self.prompt_tokens.filter(|_| known).map(|n| n - cached),
            output_tokens: self.completion_tokens,
            cache,
            ..Usage::default()
        })
    }
}

impl<'a> Totals<'a> {
    fn quote(&mut self, pricing: &Pricing, call: &Call, usage: &Usage) -> Quote<'a> {
        let model = call.model.as_deref();
        let est = model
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
        self.estimated.add(est.cost);
        self.no_cache.add(no_cache);
        let alternatives = self
            .alternatives
            .iter_mut()
            .map(|(&id, total)| {
                let cost = pricing.estimate(id, usage);
                total.add(cost);
                (id, cost.map(|c| c.usd))
            })
            .collect();
        Quote {
            provider_reported_usd: call.provider_reported_usd,
            estimated_usd: est.cost.map(|c| c.usd),
            input_usd: est.input_usd,
            output_usd: est.output_usd,
            cache_read_usd: est.cache_read_usd,
            cache_write_usd: est.cache_write_usd,
            no_cache_usd: no_cache.map(|c| c.usd),
            alternatives,
        }
    }
}

fn init_session(next: &NextCall) -> Result<SessionState, &'static str> {
    if next.targets.is_empty() || next.prompt_bytes == 0 {
        return Err("next_call needs at least one target and a positive prompt_bytes count");
    }
    validate_id(&next.session_id)?;
    if let Some(id) = &next.agent_id {
        validate_id(id)?;
    }
    for (i, t) in next.targets.iter().enumerate() {
        validate_id(&t.model)?;
        validate_id(&t.target)?;
        if next.targets[..i].iter().any(|p| p.target == t.target) {
            return Err("duplicate next_call target");
        }
    }
    Ok(SessionState::new(&next.session_id, Vec::new()))
}

fn predict<'a>(
    next: &'a NextCall,
    session: &SessionState,
    pricing: &Pricing,
) -> Vec<Prediction<'a>> {
    let mut out: Vec<Prediction<'a>> = Vec::with_capacity(next.targets.len());
    for target in &next.targets {
        let usage = session
            .predict_cost(PredictionRequest::NextCall {
                agent_id: next.agent_id.as_deref(),
                target: &target.target,
                prompt_bytes: next.prompt_bytes,
                method: PredictionMethod::CalibrationSamples,
            })
            .usage;
        let comparison = usage.as_ref().and_then(|cand| {
            let first = out.first()?;
            pricing.compare_estimates(
                (&first.target.model, first.usage.as_ref()?),
                (&target.model, cand),
            )
        });
        // Reuse `candidate_usd` only when the comparison includes output tokens;
        // otherwise estimate full usage directly.
        let estimated_usd = comparison
            .filter(|q| q.includes_output)
            .map(|q| q.candidate_usd)
            .or_else(|| {
                usage.and_then(|u| {
                    pricing
                        .estimate(&target.model, &u.usage(true))
                        .map(|c| c.usd)
                })
            });
        out.push(Prediction {
            target,
            usage,
            estimated_usd,
            comparison,
        });
    }
    out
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
    let input = io::read_to_string(io::stdin())?;
    if !input.trim_start().starts_with('{') {
        return Err("expected a JSON object on stdin".into());
    }
    let req: Request = serde_json::from_str(&input)?;
    let mut session = req.next_call.as_ref().map(init_session).transpose()?;
    let dummy_req = Arc::<LlmRequest>::default();
    let mut totals = Totals::default();
    for id in req.alternatives.iter().flatten() {
        validate_id(id)?;
        if totals
            .alternatives
            .insert(id, CostTotals::default())
            .is_some()
        {
            return Err(format!("duplicate alternative model {id:?}").into());
        }
    }
    let mut calls = Vec::with_capacity(req.calls.len());
    for (i, call) in req.calls.into_iter().enumerate() {
        let next = req.next_call.as_ref();
        let active = next.is_some_and(|n| {
            call.session_id.as_deref() == Some(&n.session_id) && call.success == Some(true)
        });
        let usage = call.usage(active).map_err(|e| format!("calls[{i}]: {e}"))?;
        calls.push(totals.quote(&pricing, &call, &usage));
        if active
            && let (Some(next), Some(state), Some(model)) = (next, session.as_mut(), call.model)
        {
            let target = call.target.as_ref().unwrap_or(&model);
            if next
                .targets
                .iter()
                .any(|t| &t.target == target && t.model != model)
            {
                return Err(
                    format!("target {target:?} served a different model in this session").into(),
                );
            }
            let mut rec = SessionCall::new(ObservedCall {
                request: Arc::clone(&dummy_req),
                response: None,
                outcome: ModelCallObservation {
                    logical_call_id: None,
                    selected_model: model,
                    duration: Duration::ZERO,
                    is_success: true,
                    usage: Some(usage),
                },
            });
            rec.request_metadata = Some(Metadata {
                agent_id: call.agent_id,
                ..Metadata::default()
            });
            rec.response_metadata = call.target.map(|t| Metadata {
                served_model: Some(t),
                ..Metadata::default()
            });
            if let Some(bytes) = call.prompt_bytes {
                rec.record_sent_request(bytes);
            }
            state.append_call(rec)?;
        }
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer(
        &mut out,
        &Report {
            pricing_blake3: fingerprint.to_hex().as_str(),
            calls,
            totals,
            next_call: req
                .next_call
                .as_ref()
                .zip(session.as_ref())
                .map(|(n, s)| predict(n, s, &pricing))
                .unwrap_or_default(),
        },
    )?;
    writeln!(out)?;
    Ok(out.flush()?)
}

fn main() -> ExitCode {
    run().map(|()| ExitCode::SUCCESS).unwrap_or_else(|e| {
        eprintln!("switchyard-quote: {e}");
        ExitCode::FAILURE
    })
}
