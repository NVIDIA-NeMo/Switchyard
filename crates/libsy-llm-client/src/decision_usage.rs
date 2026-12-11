// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Response-body collection shared by native HTTP clients.

use serde_json::Value;

/// Retains complete JSON billing before a body read fails.
pub(crate) async fn collect_response_body(
    mut response: reqwest::Response,
    enabled: bool,
    mut observe: impl FnMut(&Value, bool),
) -> std::result::Result<Vec<u8>, reqwest::Error> {
    if !enabled {
        return response.bytes().await.map(|body| body.to_vec());
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        body.extend_from_slice(&chunk);
        if chunk.iter().rev().find(|byte| !byte.is_ascii_whitespace()) == Some(&b'}')
            && let Ok(value) = serde_json::from_slice::<Value>(&body)
        {
            observe(&value, false);
        }
    }
    if let Ok(value) = serde_json::from_slice::<Value>(&body) {
        observe(&value, true);
    }
    Ok(body)
}
