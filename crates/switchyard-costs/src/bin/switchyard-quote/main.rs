// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prices recorded calls and predicts next-call usage without reading prompt text.

mod report;

use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

use serde::Deserialize;
use switchyard_costs::Pricing;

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
    calls: Vec<report::Call>,
    alternatives: Option<Vec<String>>,
    next_call: Option<report::NextCall>,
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
    let request: Request = serde_json::from_str(&input)?;
    let fingerprint = fingerprint.to_hex();
    let report = report::quote(
        &pricing,
        fingerprint.as_str(),
        request.calls,
        request.alternatives.as_deref().unwrap_or_default(),
        request.next_call.as_ref(),
    )?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer(&mut out, &report)?;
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
