// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! This module reads recent completed model calls and counts them by hour.

use serde::Deserialize;
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const MAX_BYTES: u64 = 8 * 1024 * 1024;
const MAX_RECORDS: usize = 5000;

#[derive(Clone, Debug, Deserialize, serde::Serialize)]
pub struct Entry {
    pub ts: String,
    pub model: String,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub turn_id: Option<String>,
    #[serde(default)]
    pub route_id: String,
    #[serde(default)]
    pub tier: String,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub cache_creation_tokens: u64,
    #[serde(default)]
    pub cache_creation_1h_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    /// The server records the charge or estimate when it has rates; older records have none.
    #[serde(default)]
    pub cost: Option<switchyard_costs::RecordedCost>,
}

const RECORD_TYPE_KEY: &[u8] = b"\"record_type\"";

/// Parses one call entry, skipping valid provider attempts and routing outcomes.
pub(crate) fn parse_entry(line: &[u8]) -> serde_json::Result<Option<Entry>> {
    // Skip direct `Entry` deserialization when `record_type` appears so typed rows cannot parse as call entries.
    if !line.windows(RECORD_TYPE_KEY.len()).any(|w| w == RECORD_TYPE_KEY)
        && let Ok(entry) = serde_json::from_slice::<Entry>(line)
    {
        return Ok(Some(entry));
    }
    let record: serde_json::Value = serde_json::from_slice(line)?;
    if let Some(kind) = record.get("record_type") {
        return if kind == "provider_attempt" {
            serde_json::from_value::<switchyard_protocol::AttemptUsage>(record).map(|_| None)
        } else {
            Err(serde::de::Error::custom("unknown routing record type"))
        };
    }
    let is_outcome = record.as_object().is_some_and(|obj| {
        obj.get("outcome").is_some_and(serde_json::Value::is_object)
            && obj
                .keys()
                .all(|k| matches!(k.as_str(), "session_id" | "request_id" | "outcome"))
    });
    if is_outcome {
        Ok(None)
    } else {
        serde_json::from_value(record).map(Some)
    }
}

#[derive(Default)]
pub struct History {
    pub entries: Vec<Entry>,
    pub limited: bool,
    pub skipped: usize,
}

// `hourly_calls` uses bounded recent history, so its buckets may omit calls from a busy day.
pub fn hourly_calls(entries: &[Entry], now: chrono::DateTime<chrono::Utc>) -> [u64; 24] {
    let mut buckets = [0; 24];
    for entry in entries {
        if let Ok(time) = chrono::DateTime::parse_from_rfc3339(&entry.ts) {
            let age = now.signed_duration_since(time);
            if (chrono::Duration::zero()..chrono::Duration::hours(24)).contains(&age) {
                buckets[23 - age.num_seconds() as usize / 3600] += 1;
            }
        }
    }
    buckets
}

pub fn load(path: &Path) -> Result<History, String> {
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(History::default()),
        Err(e) => return Err(e.to_string()),
    };
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let offset = size.saturating_sub(MAX_BYTES);
    // The preceding byte distinguishes a partial record from a complete first
    // record when the byte limit starts immediately after a newline.
    let mut previous = *b"\n";
    if offset > 0 {
        file.seek(SeekFrom::Start(offset - 1))
            .map_err(|e| e.to_string())?;
        file.read_exact(&mut previous).map_err(|e| e.to_string())?;
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    file.take(MAX_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let mut history = parse(&bytes, offset > 0 && previous[0] != b'\n');
    history.limited |= offset > 0;
    Ok(history)
}

fn parse(bytes: &[u8], truncated: bool) -> History {
    let mut result = History {
        limited: truncated,
        ..History::default()
    };
    let mut lines = bytes.split_inclusive(|b| *b == b'\n');
    if truncated {
        lines.next();
    }
    let mut entries = VecDeque::new();
    for line in lines {
        if !line.ends_with(b"\n") {
            break;
        }
        match parse_entry(line) {
            Ok(Some(entry))
                if !entry.model.trim().is_empty()
                    && chrono::DateTime::parse_from_rfc3339(&entry.ts).is_ok() =>
            {
                if entries.len() == MAX_RECORDS {
                    entries.pop_front();
                    result.limited = true;
                }
                entries.push_back(entry);
            }
            Ok(None) => {}
            _ => result.skipped += 1,
        }
    }
    result.entries = entries.into();
    result
}

impl History {
    /// The Calls page cycles through these unique, nonempty session IDs in sorted order.
    pub fn sessions(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter_map(|entry| entry.session_id.as_deref())
            .filter(|session| !session.trim().is_empty())
            .map(str::to_string)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_BYTES, MAX_RECORDS, load};

    #[test]
    fn ignores_outcomes_without_counting_them_as_unreadable_calls() {
        let directory = tempfile::tempdir().expect("directory");
        let path = directory.path().join("routing.jsonl");
        let outcome = r#"{"session_id":"s","outcome":{"ts":"2026-10-08T12:00:00Z","route_id":"smart","judgments":[]}}"#;
        let linked_outcome = r#"{"session_id":"s","request_id":"r","outcome":{}}"#;
        let attempt = concat!(
            r#"{"record_type":"provider_attempt","request_id":"r","logical_call_id":"c","attempt_id":"a","purpose":"answer","provider_model":"luna","outcome":"error","#,
            r#""usage_final":false,"duration_ms":1}"#,
        );
        let first = r#"{"ts":"2026-10-08T12:00:00Z","model":"luna"}"#;
        let second = r#"{"ts":"2026-10-08T12:00:01Z","model":"astra"}"#;
        let invalid_usage = r#"{"outcome":{},"prompt_tokens":100}"#;
        let invalid_cost = r#"{"outcome":{},"cost":{}}"#;
        let unknown_typed = r#"{"record_type":"future_event","ts":"2026-10-08T12:00:02Z","model":"luna"}"#;
        std::fs::write(
            &path,
            format!(
                "{outcome}\n{first}\n{attempt}\n{linked_outcome}\n{outcome}\nnot json\n{invalid_usage}\n{second}\n{invalid_cost}\n{unknown_typed}\n{outcome}\n"
            ),
        )
        .expect("write log");
        let history = load(&path).expect("history");
        assert_eq!(history.entries.len(), 2);
        assert_eq!(history.entries[0].model, "luna");
        assert_eq!(history.entries[1].model, "astra");
        assert_eq!(history.skipped, 4);
        assert!(!history.limited);
    }

    #[test]
    fn retains_recent_records_and_complete_byte_limited_records() {
        let directory = tempfile::tempdir().expect("directory");
        let path = directory.path().join("log");
        let line = b"{\"ts\":\"2026-10-08T12:00:00Z\",\"model\":\"recent\"}\n";
        let mut contents = b"{\"ts\":\"2026-10-08T11:00:00Z\",\"model\":\"old\"}\n".to_vec();
        contents.extend(line.repeat(MAX_RECORDS));
        std::fs::write(&path, contents).expect("record-limited log");
        let history = load(&path).expect("record-limited history");
        assert_eq!(history.entries.len(), MAX_RECORDS);
        assert!(history.entries.iter().all(|entry| entry.model == "recent"));
        assert!(history.limited);

        for prefix in [
            b"discarded prefix\n".as_slice(),
            b"partial prefix".as_slice(),
        ] {
            let mut contents = prefix.to_vec();
            contents.extend_from_slice(line);
            contents.resize(prefix.len() + MAX_BYTES as usize, b' ');
            std::fs::write(&path, contents).expect("byte-limited log");
            let history = load(&path).expect("byte-limited history");
            assert!(history.limited);
            if prefix.ends_with(b"\n") {
                assert_eq!(history.entries.len(), 1);
                assert_eq!(history.entries[0].model, "recent");
            } else {
                assert!(history.entries.is_empty());
            }
        }
    }
}
