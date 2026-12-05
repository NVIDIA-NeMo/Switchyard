// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compatibility wrapper for loading shared runner configuration.

use std::path::Path;

use switchyard_runner::Runner;

use crate::{ServerError, ServerResult, ServerState};

/// Loads a TOML deployment file and constructs the complete server state.
pub fn load_server_state(path: impl AsRef<Path>) -> ServerResult<ServerState> {
    let path = path.as_ref();
    let mut state = ServerState::from_runner(Runner::load(path).map_err(ServerError::from)?)?;
    state.config_path = Some(path.to_path_buf());
    Ok(state)
}
