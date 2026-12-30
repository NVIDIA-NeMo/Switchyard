// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared output-boundary redaction for configured provider credentials.

use serde_json::Value;

/// Replaces configured provider keys without changing the credentials sent upstream.
///
/// Apply this after response translation, including to preserved provider fields.
/// Each call is independent: keys split across stream events or separate JSON strings
/// are not reconstructed. This is exact substring matching, not a general secret detector.
#[derive(Default)]
pub struct ProviderKeyRedactor {
    text: Vec<String>,
    json: Vec<String>,
}

impl ProviderKeyRedactor {
    /// Registers nonempty keys, matching longer keys before their prefixes.
    pub fn new(keys: &[String]) -> Self {
        let mut raw: Vec<String> = keys.iter().filter(|key| !key.is_empty()).cloned().collect();
        raw.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        raw.dedup();
        let mut json: Vec<String> = raw
            .iter()
            .map(|key| {
                let encoded = Value::String(key.clone()).to_string();
                encoded[1..encoded.len() - 1].to_string()
            })
            .collect();
        json.sort_by_key(|key| std::cmp::Reverse(key.len()));
        // Match escaped forms before any raw-key suffix they contain. Otherwise a
        // leading backslash can survive replacement and invalidate embedded JSON.
        let mut text = raw;
        text.extend(json.iter().cloned());
        text.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        text.dedup();
        Self { text, json }
    }

    /// Returns whether there are no configured secrets to redact.
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// Redacts configured keys in serialized JSON, including JSON escape sequences.
    pub fn json(&self, value: String) -> String {
        if self.is_empty() {
            return value;
        }
        if !has_noncanonical_escape(&value) {
            return replace(value, &self.json);
        }
        self.redact_json_tokens(value)
    }

    // Runs in O(keys * bytes) time in one pass; allocates only for \u, \/, or \\ tokens or matches.
    fn redact_json_tokens(&self, value: String) -> String {
        let bytes = value.as_bytes();
        let mut out: Option<String> = None;
        let mut cursor = 0;
        let mut i = 0;

        while i < bytes.len() {
            if bytes[i] != b'"' {
                i += 1;
                continue;
            }

            let start = i;
            i += 1;
            let mut is_closed = false;
            let mut needs_unescape = false;
            while i < bytes.len() {
                match bytes[i] {
                    b'\\' => {
                        if matches!(bytes.get(i + 1), Some(b'u' | b'/' | b'\\')) {
                            needs_unescape = true;
                        }
                        i = (i + 2).min(bytes.len());
                    }
                    b'"' => {
                        is_closed = true;
                        i += 1;
                        break;
                    }
                    _ => i += 1,
                }
            }

            if !needs_unescape {
                continue;
            }

            let prefix = &value[cursor..start];
            if let Some(redacted) = replace_if_changed(prefix, &self.json) {
                ensure_out(&mut out, &value, cursor).push_str(&redacted);
            } else if let Some(buf) = &mut out {
                buf.push_str(prefix);
            }

            let inner = if is_closed {
                &value[start + 1..i - 1]
            } else {
                &value[start + 1..]
            };
            let decoded = unescape_json_string(inner);
            if let Some(redacted) = replace_if_changed(&decoded, &self.text) {
                let encoded = Value::String(redacted).to_string();
                let encoded = if is_closed {
                    encoded.as_str()
                } else {
                    &encoded[..encoded.len() - 1]
                };
                ensure_out(&mut out, &value, start).push_str(encoded);
            } else if let Some(buf) = &mut out {
                buf.push_str(&value[start..i]);
            }

            cursor = i;
        }

        let tail = &value[cursor..];
        if let Some(redacted) = replace_if_changed(tail, &self.json) {
            ensure_out(&mut out, &value, cursor).push_str(&redacted);
        } else if let Some(buf) = &mut out {
            buf.push_str(tail);
        }

        out.unwrap_or(value)
    }

    /// Redacts raw and JSON-escaped keys in text, including headers and error messages.
    pub fn text(&self, value: String) -> String {
        replace(value, &self.text)
    }

    /// Redacts raw and JSON-escaped keys in string values and member names throughout JSON.
    pub fn value(&self, value: Value) -> Value {
        if self.is_empty() {
            return value;
        }
        match value {
            Value::String(text) => Value::String(self.text(text)),
            Value::Array(values) => {
                Value::Array(values.into_iter().map(|value| self.value(value)).collect())
            }
            Value::Object(fields) => Value::Object(
                fields
                    .into_iter()
                    .map(|(name, value)| (self.text(name), self.value(value)))
                    .collect(),
            ),
            value => value,
        }
    }
}

fn ensure_out<'a>(out: &'a mut Option<String>, value: &str, prefix_end: usize) -> &'a mut String {
    out.get_or_insert_with(|| {
        let mut buf = String::with_capacity(value.len());
        buf.push_str(&value[..prefix_end]);
        buf
    })
}

fn has_noncanonical_escape(value: &str) -> bool {
    let bytes = value.as_bytes();
    let mut i = 0;
    while let Some(offset) = bytes[i..].iter().position(|&b| b == b'\\') {
        let next = i + offset + 1;
        if matches!(bytes.get(next), Some(b'u' | b'/' | b'\\')) {
            return true;
        }
        i = next;
    }
    false
}

fn replace(value: String, secrets: &[String]) -> String {
    replace_if_changed(&value, secrets).unwrap_or(value)
}

fn replace_if_changed(value: &str, secrets: &[String]) -> Option<String> {
    let mut out: Option<String> = None;
    for secret in secrets {
        let current = out.as_deref().unwrap_or(value);
        if current.contains(secret.as_str()) {
            out = Some(current.replace(secret.as_str(), "[REDACTED]"));
        }
    }
    out
}

// Runs in O(bytes) time in one pass with a single pre-sized allocation.
fn unescape_json_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let Some(offset) = bytes[i..].iter().position(|&b| b == b'\\') else {
            out.push_str(&input[i..]);
            break;
        };
        out.push_str(&input[i..i + offset]);
        i += offset + 1;
        if i >= bytes.len() {
            out.push('\\');
            break;
        }
        if let Some(ch) = simple_escape(bytes[i]) {
            out.push(ch);
            i += 1;
        } else if bytes[i] == b'u' {
            if let Some(code) = parse_hex4(bytes, i + 1) {
                i += 5;
                if (0xD800..=0xDBFF).contains(&code) {
                    if bytes.get(i..).is_some_and(|rest| rest.starts_with(b"\\u"))
                        && let Some(low) = parse_hex4(bytes, i + 2)
                        && (0xDC00..=0xDFFF).contains(&low)
                    {
                        let scalar =
                            0x10000 + (((code as u32) - 0xD800) << 10) + ((low as u32) - 0xDC00);
                        out.push(char::from_u32(scalar).unwrap_or(char::REPLACEMENT_CHARACTER));
                        i += 6;
                    } else {
                        out.push(char::REPLACEMENT_CHARACTER);
                    }
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    out.push(char::REPLACEMENT_CHARACTER);
                } else {
                    out.push(char::from_u32(code as u32).unwrap_or(char::REPLACEMENT_CHARACTER));
                }
            } else {
                out.push_str("\\u");
                i += 1;
            }
        } else {
            out.push('\\');
            if let Some(ch) = input[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }

    out
}

fn simple_escape(byte: u8) -> Option<char> {
    match byte {
        b'"' => Some('"'),
        b'\\' => Some('\\'),
        b'/' => Some('/'),
        b'b' => Some('\u{0008}'),
        b'f' => Some('\u{000C}'),
        b'n' => Some('\n'),
        b'r' => Some('\r'),
        b't' => Some('\t'),
        _ => None,
    }
}

fn parse_hex4(bytes: &[u8], start: usize) -> Option<u16> {
    let slice = bytes.get(start..)?.get(..4)?;
    let mut value = 0u16;
    for &b in slice {
        let digit = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        value = (value << 4) | (digit as u16);
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn escaped_credentials_are_redacted_in_names_and_nested_values() {
        let key = "synthetic-\"provider\\key-雪";
        let redactor = ProviderKeyRedactor::new(&[key.into()]);
        let value = json!({
            "error": {"debug": format!("Bearer {key}"), key: [key, "ordinary diagnostics"]},
            "count": 3, "enabled": true, "missing": null,
        });
        let sanitized = redactor.value(value.clone());
        assert_eq!(sanitized["error"]["debug"], "Bearer [REDACTED]");
        assert_eq!(
            sanitized["error"]["[REDACTED]"],
            json!(["[REDACTED]", "ordinary diagnostics"])
        );
        assert_eq!(sanitized["count"], 3);
        assert_eq!(sanitized["enabled"], true);
        assert!(sanitized["missing"].is_null());
        let wire: Value = serde_json::from_str(&redactor.json(value.to_string())).unwrap();
        assert_eq!(wire, sanitized);
        assert_eq!(redactor.text(format!("Bearer {key}")), "Bearer [REDACTED]");
    }

    #[test]
    fn tool_arguments_and_preserved_extensions_are_redacted() {
        let redactor = ProviderKeyRedactor::new(&["qa-token".into()]);
        let value = json!({
            "arguments": json!({"credential": "qa-token", "query": "ordinary text"}).to_string(),
            "provider_extension": {"debug": ["Bearer qa-token"]},
        });
        let sanitized = redactor.value(value.clone());
        let arguments: Value =
            serde_json::from_str(sanitized["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(
            arguments,
            json!({"credential": "[REDACTED]", "query": "ordinary text"})
        );
        assert_eq!(
            sanitized["provider_extension"]["debug"],
            json!(["Bearer [REDACTED]"])
        );
        assert_eq!(
            serde_json::from_str::<Value>(&redactor.json(value.to_string())).unwrap(),
            sanitized
        );
    }

    #[test]
    fn json_escaped_credentials_are_redacted_in_error_text() {
        for key in [r#"provider-"key"#, r"provider-\key", r#"\provider-"key"#] {
            let redactor = ProviderKeyRedactor::new(&[key.into()]);
            let detail = json!({"credential": key, "message": "ordinary diagnostics"});
            let text = format!("raw: {key}; provider error: {detail}");
            let expected = format!(
                "raw: [REDACTED]; provider error: {}",
                json!({"credential": "[REDACTED]", "message": "ordinary diagnostics"})
            );
            assert_eq!(redactor.text(text), expected);
        }
    }

    #[test]
    fn nested_json_strings_cannot_recover_escaped_credentials() {
        for key in [r#"provider-"key"#, r"provider-\key", r#"\provider-"key"#] {
            let redactor = ProviderKeyRedactor::new(&[key.into()]);
            let arguments = json!({key: {"credential": key, "query": "ordinary text"}});
            let response = json!({"result": {"arguments": arguments.to_string()}});
            // Decode both layers, as a client consuming serialized tool arguments would.
            let sanitized = redactor.value(response);
            let decoded: Value =
                serde_json::from_str(sanitized["result"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(
                decoded,
                json!({"[REDACTED]": {
                    "credential": "[REDACTED]", "query": "ordinary text"
                }})
            );
        }
    }

    #[test]
    fn escaped_form_is_replaced_before_an_overlapping_raw_key() {
        let key = r"\provider-key";
        let redactor = ProviderKeyRedactor::new(&[key.into()]);
        let text = json!({"credential": key}).to_string();
        // Replacing the raw suffix first would leave a stray escape in the JSON string.
        let sanitized = redactor.text(text);
        assert_eq!(
            serde_json::from_str::<Value>(&sanitized).unwrap(),
            json!({"credential": "[REDACTED]"})
        );
    }

    #[test]
    fn empty_duplicate_and_overlapping_keys_preserve_nonsecret_content() {
        let redactor = ProviderKeyRedactor::new(&[
            "".into(),
            "qa-token".into(),
            "qa-token-extra".into(),
            "qa-token".into(),
        ]);
        assert_eq!(
            redactor.text("keep qa-token-extra / qa-token".into()),
            "keep [REDACTED] / [REDACTED]"
        );
        assert!(ProviderKeyRedactor::new(&["".into()]).is_empty());
        let value = json!({"choices": [{"delta": {"content": "ordinary text"}}]});
        assert_eq!(redactor.value(value.clone()), value);
        assert_eq!(ProviderKeyRedactor::default().value(value.clone()), value);
    }

    #[test]
    fn independent_events_do_not_reassemble_split_credentials() {
        let redactor = ProviderKeyRedactor::new(&["qa-token".into()]);
        let events = [json!({"delta": "qa-"}), json!({"delta": "token"})];
        for event in events {
            assert_eq!(redactor.value(event.clone()), event);
        }
    }
}
