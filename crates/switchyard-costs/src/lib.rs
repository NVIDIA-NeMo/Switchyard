// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! This module prices observed calls and keeps missing usage or rates unknown.

mod anthropic;
mod comparison;

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use switchyard_protocol::Usage;

pub use comparison::EstimatedCostComparison;
pub mod session;
pub mod trajectory;

const BUNDLED_PRICES: &str = include_str!("../prices.toml");

/// Pricing maps served model IDs to token rates in USD per million tokens.
#[derive(Clone, Debug, Default)]
pub struct Pricing(HashMap<String, Rates>);

impl<'de> Deserialize<'de> for Pricing {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // This visitor rejects duplicate IDs before a map can overwrite a rate table.
        struct UniqueModels;
        impl<'de> serde::de::Visitor<'de> for UniqueModels {
            type Value = Pricing;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a map of unique model IDs to token rates")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> Result<Pricing, M::Error> {
                let mut rates = HashMap::new();
                while let Some((model, rate)) = map.next_entry::<String, Rates>()? {
                    if rates.insert(model.clone(), rate).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate pricing model {model:?}"
                        )));
                    }
                }
                Ok(Pricing(rates))
            }
        }
        deserializer.deserialize_map(UniqueModels)
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rates {
    input: f64,
    output: f64,
    cache_read: f64,
    cache_write: f64,
    cache_write_1h: Option<f64>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum PricingFile {
    Grouped { prices: Vec<PriceGroup> },
    Keyed(Pricing),
}

// These explicit rate fields let Serde reject unknown and repeated fields.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PriceGroup {
    models: Vec<String>,
    input: f64,
    output: f64,
    cache_read: f64,
    cache_write: f64,
    cache_write_1h: Option<f64>,
}

impl PricingFile {
    /// This method expands groups once so cost calculations keep using exact model lookups.
    fn into_pricing(self) -> Result<Pricing, String> {
        let pricing = match self {
            Self::Keyed(pricing) => pricing,
            Self::Grouped { prices } => {
                let mut rates = HashMap::new();
                for group in prices {
                    if group.models.is_empty() {
                        return Err("a pricing group must contain at least one model ID".into());
                    }
                    let rate = Rates {
                        input: group.input,
                        output: group.output,
                        cache_read: group.cache_read,
                        cache_write: group.cache_write,
                        cache_write_1h: group.cache_write_1h,
                    };
                    for model in group.models {
                        if rates.insert(model.clone(), rate.clone()).is_some() {
                            return Err(format!("duplicate pricing model {model:?}"));
                        }
                    }
                }
                Pricing(rates)
            }
        };
        pricing.validate()
    }
}

/// Spend on one completed call. The total retains its source. Catalog components
/// are optional and can differ in sum from the provider's charge.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
pub struct CallCost {
    pub cost: Option<RecordedCost>,
    pub input_usd: Option<f64>,
    pub output_usd: Option<f64>,
    pub cache_read_usd: Option<f64>,
    pub cache_write_usd: Option<f64>,
}

/// This value identifies how a saved monetary amount was obtained.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CostSource {
    /// The provider supplied this charge.
    ProviderReported,
    /// Configured token rates supplied this estimate.
    Estimated,
}

/// This record stores a charge or estimate for one call.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
pub struct RecordedCost {
    /// The amount is in USD.
    pub usd: f64,
    /// The source distinguishes charges from estimates.
    pub source: CostSource,
}

impl RecordedCost {
    /// The charge supplied by the provider, including an explicit zero.
    pub fn from_provider(usage: &Usage) -> Option<Self> {
        let usd = usage
            .provider_cost
            .filter(|usd| usd.is_finite() && *usd >= 0.0)?;
        Some(Self {
            usd,
            source: CostSource::ProviderReported,
        })
    }
}

impl Pricing {
    /// This method reports whether the file includes rates for a model.
    pub fn contains(&self, model: &str) -> bool {
        self.0.contains_key(model)
    }

    /// This method loads the rates shipped with this version of Switchyard.
    pub fn bundled() -> Result<Self, String> {
        Self::parse_toml(BUNDLED_PRICES)
    }

    /// Returns the table and the BLAKE3 digest of the exact bytes used to price calls.
    /// Omit the path to use the bundled table.
    pub fn load_with_fingerprint(path: Option<&Path>) -> Result<(Self, blake3::Hash), String> {
        match path {
            Some(path) => {
                let (pricing, bytes) = Self::read_file(path)?;
                Ok((pricing, blake3::hash(&bytes)))
            }
            None => Ok((Self::bundled()?, blake3::hash(BUNDLED_PRICES.as_bytes()))),
        }
    }

    /// This method loads TOML from `.toml` files and JSON from other filenames.
    /// The extension check ignores ASCII case.
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::read_file(path).map(|(pricing, _)| pricing)
    }

    fn read_file(path: &Path) -> Result<(Self, Vec<u8>), String> {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("read pricing file {}: {error}", path.display()))?;
        let pricing = if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
        {
            std::str::from_utf8(&bytes)
                .map_err(|error| error.to_string())
                .and_then(Self::parse_toml)
        } else {
            Self::parse(&bytes)
        };
        let pricing =
            pricing.map_err(|error| format!("invalid pricing file {}: {error}", path.display()))?;
        Ok((pricing, bytes))
    }

    /// This function reads JSON with model-keyed rates or a `prices` array of model groups.
    /// This function checks every model ID and rate before returning the table.
    pub fn parse(json: &[u8]) -> Result<Self, String> {
        let file: PricingFile = serde_json::from_slice(json).map_err(|error| error.to_string())?;
        file.into_pricing()
    }

    /// TOML rates use the same typed fields and validation as JSON rates.
    fn parse_toml(text: &str) -> Result<Self, String> {
        let file: PricingFile = toml::from_str(text).map_err(|error| error.to_string())?;
        file.into_pricing()
    }

    /// Both parsers use this check so model IDs and rate limits agree across formats.
    fn validate(self) -> Result<Self, String> {
        for (model, rate) in &self.0 {
            if model.trim().is_empty()
                || model.trim() != model
                || [
                    Some(rate.input),
                    Some(rate.output),
                    Some(rate.cache_read),
                    Some(rate.cache_write),
                    rate.cache_write_1h,
                ]
                .into_iter()
                .flatten()
                .any(|value| !value.is_finite() || !(0.0..=10000.0).contains(&value))
            {
                return Err(format!(
                    "invalid pricing for model {model:?}: use a nonempty model ID and rates from 0 to 10000 USD per million tokens"
                ));
            }
        }
        Ok(self)
    }

    /// Provider charges take precedence because token rates may omit provider surcharges.
    pub fn cost(&self, model: &str, usage: &Usage) -> Option<RecordedCost> {
        RecordedCost::from_provider(usage).or_else(|| self.estimate(model, usage))
    }

    /// This method uses token rates alone so baseline estimates exclude provider charges.
    pub fn estimate(&self, model: &str, usage: &Usage) -> Option<RecordedCost> {
        self.estimate_components(model, usage)?.cost
    }

    /// Estimates the bill and its components from token rates alone.
    /// The write charge includes both short and one-hour writes.
    pub fn estimate_components(&self, model: &str, usage: &Usage) -> Option<CallCost> {
        const RATE_UNIT_TOKENS: f64 = 1_000_000.0;
        let rate = self.0.get(model)?;
        let input = usage.input_tokens? as f64 * rate.input;
        let output = usage.output_tokens? as f64 * rate.output;
        let read = usage.cached_input_tokens().unwrap_or(0) as f64 * rate.cache_read;
        let write = anthropic::cache_write_cost(usage, rate.cache_write, rate.cache_write_1h)?;
        Some(CallCost {
            cost: Some(RecordedCost {
                usd: (input + output + read + write) / RATE_UNIT_TOKENS,
                source: CostSource::Estimated,
            }),
            input_usd: Some(input / RATE_UNIT_TOKENS),
            output_usd: Some(output / RATE_UNIT_TOKENS),
            cache_read_usd: Some(read / RATE_UNIT_TOKENS),
            cache_write_usd: Some(write / RATE_UNIT_TOKENS),
        })
    }
}

/// The known subtotal remains visible when any call has unknown cost.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct CostTotals {
    /// This subtotal includes every known cost.
    pub known_usd: f64,
    /// This count includes calls whose cost is unknown.
    pub unknown_calls: u64,
    /// This count includes calls priced from configured rates.
    pub estimated_calls: u64,
    /// This count includes calls with a provider charge.
    pub provider_reported_calls: u64,
    /// The total is absent when any call has unknown cost.
    pub total_usd: Option<f64>,
}

impl Default for CostTotals {
    fn default() -> Self {
        Self {
            known_usd: 0.0,
            unknown_calls: 0,
            estimated_calls: 0,
            provider_reported_calls: 0,
            total_usd: Some(0.0),
        }
    }
}

impl CostTotals {
    /// This method adds one call and keeps the total unknown if any cost is unknown.
    pub fn add(&mut self, cost: Option<RecordedCost>) {
        match cost.filter(|cost| {
            cost.usd.is_finite() && cost.usd >= 0.0 && (self.known_usd + cost.usd).is_finite()
        }) {
            Some(cost) => {
                self.known_usd += cost.usd;
                match cost.source {
                    CostSource::Estimated => self.estimated_calls += 1,
                    CostSource::ProviderReported => self.provider_reported_calls += 1,
                }
            }
            None => self.unknown_calls += 1,
        }
        self.total_usd = (self.unknown_calls == 0).then_some(self.known_usd);
    }

    /// This method combines disjoint groups of calls without repricing them.
    pub fn merge(&mut self, other: &Self) {
        if (self.known_usd + other.known_usd).is_finite() {
            self.known_usd += other.known_usd;
        } else {
            self.unknown_calls += 1;
        }
        self.unknown_calls += other.unknown_calls;
        self.estimated_calls += other.estimated_calls;
        self.provider_reported_calls += other.provider_reported_calls;
        self.total_usd = (self.unknown_calls == 0).then_some(self.known_usd);
    }
}
