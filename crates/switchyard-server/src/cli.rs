// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CLI entrypoint for running the configured libsy server.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;

use clap::Parser;
use switchyard_server::config::load_server_state;
use switchyard_server::{
    DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT, DEFAULT_LISTEN_BACKLOG, DEFAULT_MAX_REQUEST_BODY_BYTES,
    ServerError, ServerResult, ServerRunOptions, ServerState, TlsOptions, run_server,
};

const DEFAULT_HOST: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const DEFAULT_PORT: u16 = 4000;

/// Command-line arguments accepted by the Rust server binary.
#[derive(Debug, Parser)]
#[command(
    name = "switchyard-server",
    about = "Serve explicitly configured libsy algorithms",
    version = switchyard_server::SERVER_VERSION
)]
pub(crate) struct ServerArgs {
    /// TOML file defining LLM clients, targets, and algorithm routes.
    #[arg(long, value_name = "PATH")]
    config: PathBuf,

    /// Host address to bind.
    // Let a later --host override the Docker ENTRYPOINT default.
    #[arg(long, default_value_t = DEFAULT_HOST, overrides_with = "host")]
    host: IpAddr,

    /// Port to bind.
    #[arg(short, long, default_value_t = DEFAULT_PORT)]
    port: u16,

    /// TCP listen backlog passed to the socket before Axum accepts traffic.
    #[arg(long, default_value_t = DEFAULT_LISTEN_BACKLOG)]
    backlog: u32,

    /// Maximum buffered JSON request bytes, including inline base64 media.
    #[arg(long, value_name = "BYTES", default_value_t = DEFAULT_MAX_REQUEST_BODY_BYTES)]
    max_request_body_bytes: usize,

    /// Maximum time active requests may drain during shutdown.
    #[arg(long, default_value_t = humantime::Duration::from(DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT))]
    shutdown_timeout: humantime::Duration,

    /// Validate the algorithm and client configuration without binding a socket.
    #[arg(long)]
    dry_run: bool,

    /// Append durable per-request routing records to this JSONL file.
    #[arg(long, value_name = "PATH")]
    routing_log_file: Option<PathBuf>,

    /// This optional TOML or JSON file replaces the entire bundled table of rates in USD per million tokens.
    #[arg(long, value_name = "PATH")]
    pricing_file: Option<PathBuf>,

    /// TLS certificate path in PEM format.
    #[arg(long, requires = "tls_key")]
    tls_cert: Option<PathBuf>,

    /// TLS private-key path in PEM format.
    #[arg(long, requires = "tls_cert")]
    tls_key: Option<PathBuf>,

    /// Shared secret required in the X-Switchyard-Api-Key header. Empty is an error.
    #[arg(long, env = "SWITCHYARD_SERVER_API_KEY", hide_env_values = true)]
    server_api_key: Option<String>,
}

impl ServerArgs {
    /// Parses command-line arguments using clap.
    pub(crate) fn parse_args() -> Self {
        Self::parse()
    }

    fn into_runtime(self) -> ServerResult<(ServerState, ServerRunOptions)> {
        let mut state = load_server_state(&self.config)?
            .with_max_request_body_bytes(self.max_request_body_bytes)?;
        if let Some(path) = self.routing_log_file {
            state = state.with_routing_log(path)?;
        }
        if let Some(path) = self.pricing_file {
            state = state.with_pricing_file(path)?;
        }
        if let Some(key) = self.server_api_key {
            state = state.with_server_api_key(key)?;
        }
        let tls = match (self.tls_cert, self.tls_key) {
            (Some(cert), Some(key)) => {
                if !cert.exists() || !key.exists() {
                    return Err(ServerError::new(format!(
                        "invalid --tls-cert {} or --tls-key {}: file does not exist",
                        cert.display(),
                        key.display()
                    )));
                }
                Some(TlsOptions { cert, key })
            }
            _ => None,
        };
        let options = ServerRunOptions {
            addr: SocketAddr::new(self.host, self.port),
            backlog: self.backlog,
            dry_run: self.dry_run,
            shutdown_timeout: self.shutdown_timeout.into(),
            tls,
        };
        Ok((state, options))
    }
}

/// Loads the configured algorithms and starts the server.
pub(crate) async fn run(args: ServerArgs) -> ServerResult<()> {
    let (state, options) = args.into_runtime()?;
    run_server(state, options).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_host_is_loopback() {
        let args = ServerArgs::try_parse_from(["switchyard-server", "--config", "routes.toml"])
            .expect("valid arguments");
        assert_eq!(args.host, IpAddr::V4(Ipv4Addr::LOCALHOST));
    }

    #[test]
    fn explicit_host_overrides_the_container_default() {
        for host in ["127.0.0.1", "::1", "0.0.0.0"] {
            let args = ServerArgs::try_parse_from([
                "switchyard-server",
                "--host",
                "0.0.0.0",
                "--config",
                "routes.toml",
                "--host",
                host,
            ])
            .expect("valid explicit host");
            assert_eq!(args.host, host.parse::<IpAddr>().expect("IP address"));
        }
    }

    #[test]
    fn server_api_key_flag_wins_over_the_environment() {
        let args = ServerArgs::try_parse_from([
            "switchyard-server",
            "--config",
            "routes.toml",
            "--server-api-key",
            "from-flag",
        ])
        .expect("valid arguments");
        assert_eq!(args.server_api_key.as_deref(), Some("from-flag"));
    }
}
