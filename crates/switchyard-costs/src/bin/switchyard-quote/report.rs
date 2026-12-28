// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use switchyard_costs::session::{
    InputCacheUsage, Metadata, ModelCallObservation, ModelId, ObservedCall, SessionCall,
    SessionState, Usage, UsagePrediction,
};
use switchyard_costs::{CostTotals, EstimatedCostComparison, Pricing, RecordedCost};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Call {
    model: Option<ModelId>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    #[serde(default = "omitted_cache_count")]
    cached_tokens: Option<u64>,
    #[serde(default = "omitted_cache_count")]
    cache_creation_tokens: Option<u64>,
    #[serde(default = "omitted_cache_count")]
    cache_creation_1h_tokens: Option<u64>,
    provider_reported_usd: Option<f64>,
    session_id: Option<String>,
    target: Option<ModelId>,
    agent_id: Option<String>,
    prompt_bytes: Option<u64>,
    success: Option<bool>,
}

// Omitted counts mean zero. An explicit null means the count is unknown.
fn omitted_cache_count() -> Option<u64> {
    Some(0)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NextCall {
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
pub(super) struct Report<'a> {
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
    fn usage(&self, keep_cache_misses: bool) -> Result<Usage, &'static str> {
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
        let reads = self.cached_tokens;
        let writes = self.cache_creation_tokens;
        let one_hour = self.cache_creation_1h_tokens;
        if let (Some(long), Some(total)) = (one_hour, writes)
            && long > total
        {
            return Err("cache_creation_1h_tokens exceeds cache_creation_tokens");
        }
        // Even when total writes are unknown, the one-hour writes must fit in the prompt.
        let cached = reads
            .unwrap_or(0)
            .checked_add(writes.or(one_hour).unwrap_or(0))
            .ok_or("cache counts overflow")?;
        if self.prompt_tokens.is_some_and(|prompt| cached > prompt) {
            return Err("cache reads plus writes exceed prompt_tokens");
        }

        let counts_known = reads.is_some() && writes.is_some() && one_hour.is_some();
        let input_tokens = if counts_known {
            self.prompt_tokens.map(|prompt| prompt - cached)
        } else {
            None
        };
        let cache = (counts_known && (keep_cache_misses || cached > 0)).then(|| {
            Box::new(InputCacheUsage {
                cached_input_tokens: reads,
                cache_creation_input_tokens: writes,
                cache_creation_1h_input_tokens: one_hour,
            })
        });
        Ok(Usage {
            provider_cost: self.provider_reported_usd,
            input_tokens,
            output_tokens: self.completion_tokens,
            cache,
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
        let no_cache = if usage.input_tokens == call.prompt_tokens {
            estimate.cost
        } else {
            let full_prompt = Usage {
                input_tokens: call.prompt_tokens,
                output_tokens: call.completion_tokens,
                ..Usage::default()
            };
            model.and_then(|id| pricing.estimate(id, &full_prompt))
        };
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
                (id, cost.map(|c| c.usd))
            })
            .collect();
        Quote {
            provider_reported_usd: call.provider_reported_usd,
            estimated_usd: estimate.cost.map(|cost| cost.usd),
            input_usd: estimate.input_usd,
            output_usd: estimate.output_usd,
            cache_read_usd: estimate.cache_read_usd,
            cache_write_usd: estimate.cache_write_usd,
            no_cache_usd: no_cache.map(|c| c.usd),
            alternatives,
        }
    }
}

struct History<'a> {
    next: &'a NextCall,
    models: HashMap<&'a ModelId, &'a ModelId>,
    session: SessionState,
}

impl<'a> History<'a> {
    fn new(next: &'a NextCall) -> Result<Self, &'static str> {
        if next.targets.is_empty() || next.prompt_bytes == 0 {
            return Err("next_call needs at least one target and a positive prompt_bytes count");
        }
        validate_id(&next.session_id)?;
        if let Some(id) = &next.agent_id {
            validate_id(id)?;
        }
        let mut models = HashMap::with_capacity(next.targets.len());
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
            session: SessionState::new_without_trajectory(&next.session_id, Vec::new()),
        })
    }

    fn record(&mut self, call: Call, usage: Usage) -> Result<(), Box<dyn Error>> {
        let Some(model) = call.model else {
            return Ok(());
        };
        let mut record = SessionCall::new(ObservedCall {
            request: SessionCall::empty_request(),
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
        record.response_metadata = call.target.map(|target| Metadata {
            served_model: Some(target),
            ..Metadata::default()
        });
        let target = record.served_model();
        if let Some(&expected) = self.models.get(target)
            && expected != &record.observed.outcome.selected_model
        {
            return Err(
                format!("target {target:?} served a different model in this session").into(),
            );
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
            let usage = self.session.predict_usage(
                self.next.agent_id.as_deref(),
                &target.target,
                self.next.prompt_bytes,
            );
            let comparison = usage.as_ref().and_then(|candidate| {
                let baseline = predictions.first()?;
                pricing.compare_estimates(
                    (&baseline.target.model, baseline.usage.as_ref()?),
                    (&target.model, candidate),
                )
            });
            // An input-only comparison cannot stand in for a full bill.
            let estimated_usd = match comparison {
                Some(cost) if cost.includes_output => Some(cost.candidate_usd),
                _ => usage
                    .filter(|prediction| prediction.output.is_some())
                    .and_then(|prediction| pricing.estimate(&target.model, &prediction.usage(true)))
                    .map(|cost| cost.usd),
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

pub(super) fn quote<'a>(
    pricing: &Pricing,
    pricing_blake3: &'a str,
    calls: Vec<Call>,
    alternatives: &'a [String],
    next_call: Option<&'a NextCall>,
) -> Result<Report<'a>, Box<dyn Error>> {
    let mut history = next_call.map(History::new).transpose()?;
    let mut totals = Totals::default();
    for id in alternatives {
        validate_id(id)?;
        if totals
            .alternatives
            .insert(id, CostTotals::default())
            .is_some()
        {
            return Err(format!("duplicate alternative model {id:?}").into());
        }
    }

    let mut quotes = Vec::with_capacity(calls.len());
    for (index, call) in calls.into_iter().enumerate() {
        let sample = history.as_mut().filter(|history| {
            call.success == Some(true)
                && call.session_id.as_deref() == Some(history.session.session_id())
        });
        let usage = call
            .usage(sample.is_some())
            .map_err(|error| format!("calls[{index}]: {error}"))?;
        quotes.push(totals.quote(pricing, &call, &usage));
        if let Some(history) = sample {
            history.record(call, usage)?;
        }
    }
    Ok(Report {
        pricing_blake3,
        calls: quotes,
        totals,
        next_call: history
            .map(|history| history.predict(pricing))
            .unwrap_or_default(),
    })
}
