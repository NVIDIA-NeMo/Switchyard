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
| `--pricing-file PATH` | None | Read model prices from a TOML or JSON file of USD rates per million tokens. |
| `--tls-cert PATH` | None | PEM certificate path; requires `--tls-key`. |
| `--tls-key PATH` | None | PEM private-key path; requires `--tls-cert`. |
| `--server-api-key KEY` | unset | Shared secret required in the `X-Switchyard-Api-Key` header. The flag wins over `SWITCHYARD_SERVER_API_KEY`. An empty value is a start error. Prefer the environment variable so the secret is not in process arguments. |
| `-h, --help` | - | Print command help. |
| `-V, --version` | - | Print the server version and build Git SHA. |

Saved routing records and Stage's
[cache-aware check](routing_algorithms/stage_router_routing.md#cache-aware-switches)
use bundled model prices by default. `--pricing-file` replaces the entire bundled
table, so include every model you want to price.

When `--server-api-key` or `SWITCHYARD_SERVER_API_KEY` is set, every standalone
route except `GET /health` requires a matching `X-Switchyard-Api-Key` header.
The server removes that header from every standalone request, including when
the check is off, so `forward_auth` cannot copy it upstream. `Authorization` stays the caller provider credential. `X-Api-Key`
stays the Anthropic provider credential on Anthropic `forward_auth` routes and
is not accepted as the server key. Until a server key is configured, the
check stays off. Loopback with provider keys and no server key is allowed.
A non-loopback listen (`0.0.0.0`, `::`, or any non-loopback address) with
`api_key_env` keys or credential extra headers and no server key is refused at
start, dry-run, bind, and reload. `SIGHUP` reloads TOML and pricing; it does not re-read the server key
or `--host`.

Validate a deployment, then start the proxy:

```bash
switchyard-server --config routes.toml --dry-run
switchyard-server --config routes.toml \
  --host 127.0.0.1 --port 4000
```

## Related Documentation

- [Getting Started](getting_started.md): installation, configuration, and validation
- [`switchyard-server`](../crates/switchyard-server/README.md): complete TOML schema, TLS, and metrics
