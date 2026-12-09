# Server CLI Reference

`switchyard-server` runs the standalone Rust proxy for API clients and custom deployments.

Install the standalone binary with `cargo install --locked switchyard-server`.
It reads a native TOML deployment.

### Usage

```bash
switchyard-server --config <deployment.toml> [options]
```

| Option | Default | Purpose |
|---|---|---|
| `--config PATH` | Required | TOML file defining LLM clients, targets, and algorithm routes. |
| `--host HOST` | `127.0.0.1` | Address on which the server listens. Use `0.0.0.0` for remote clients. |
| `-p, --port PORT` | `4000` | Port on which the server listens. |
| `--max-request-body-bytes BYTES` | `33554432` (32 MiB) | Maximum buffered JSON request size, including inline base64 media; must be positive. |
| `--backlog BACKLOG` | `65535` | TCP listen backlog configured before accepting traffic. |
| `--shutdown-timeout SHUTDOWN_TIMEOUT` | `30s` | Maximum time active requests may drain during shutdown. |
| `--dry-run` | Off | Validate the deployment without binding a socket. |
| `--routing-log-file PATH` | None | Append durable per-request routing records to this JSONL file. |
| `--pricing-file PATH` | None | Replace bundled model prices with TOML or JSON rates in USD per million tokens. |
| `--pricing-overrides-file PATH` | None | Override selected models in the base price table, using the same format as `--pricing-file`. |
| `--tls-cert PATH` | None | PEM certificate path; requires `--tls-key`. |
| `--tls-key PATH` | None | PEM private-key path; requires `--tls-cert`. |
| `-h, --help` | — | Print command help. |
| `-V, --version` | — | Print the server version and build Git SHA. |

Saved routing records and cache-aware Stage estimates use bundled model prices by default.
`--pricing-file` replaces the entire bundled table, so include every model you want to price.
`--pricing-overrides-file` applies complete model entries on top of that file, or on top of
the bundled table when no replacement file is supplied. Unmentioned models keep their base
rates; new model IDs are added. Reported charges, including zero, take precedence over estimates.
See the [pricing example](../crates/switchyard-server/README.md#session-routing-log).

On Unix, `SIGHUP` reloads the deployment and both pricing files. An invalid reload leaves
the current configuration active. Saved call costs retain their original amounts.

Validate a deployment, then start the proxy:

```bash
switchyard-server --config routes.toml --dry-run
switchyard-server --config routes.toml \
  --host 127.0.0.1 --port 4000
```

## Related Documentation

- [Getting Started](getting_started.md): installation, configuration, and validation
- [`switchyard-server`](../crates/switchyard-server/README.md): complete TOML schema, TLS, and metrics
