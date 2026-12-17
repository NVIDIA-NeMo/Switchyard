# Sub-Agent-Aware Routing

Sub-agent-aware routing leaves parent-agent traffic with its configured routing
algorithm while routing delegated sub-agent work separately. It is available on
`passthrough`, `stage_router`, and `composite` routes through the optional
`subagents` table.

```toml
schema_version = 1

[llm_clients.openrouter]
format = "openai_chat"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[targets.parent]
id = "anthropic/claude-sonnet-5"
llm_client = "openrouter"

[targets.classifier]
id = "openai/gpt-4.1-mini"
llm_client = "openrouter"

[targets.worker]
id = "openai/gpt-5.4-mini"
llm_client = "openrouter"

[targets.reviewer]
id = "anthropic/claude-opus-5"
llm_client = "openrouter"

[routes.agent]
id = "agent"
type = "passthrough"
target = "parent"
context_window = 400000
tool_calling = true
reasoning_levels = ["low", "medium", "high", "max"]

[routes.agent.subagents]
type = "llm_classifier"
mode = "custom"
models = { judge = ["classifier"], capable = ["reviewer"], efficient = ["worker"], any = ["worker", "reviewer"] }
default_target = "efficient"
classify_trigger = "new_session"
max_output_tokens = 64
prompt = """
Select exactly one target for the delegated task.

- Select "capable" for code review, critique, auditing, or correctness analysis.
- Select "efficient" for implementation, research, explanation, and other delegated work.

Return only JSON matching the response schema.
"""
response_schema = '''
{
  "type": "object",
  "properties": {
    "target": {"type": "string", "enum": ["capable", "efficient"]}
  },
  "required": ["target"],
  "additionalProperties": false
}
'''
policy = { type = "target_selector", selector = "/target" }
```

Set `OPENROUTER_API_KEY`, save the configuration as `routes.toml`, and validate it
before starting the server:

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."  # pragma: allowlist secret
switchyard-server --config routes.toml --dry-run
switchyard-server --config routes.toml --port 4000
```

The `subagents` table has its own model groups, separate from the parent
route's. A category name in the sub-agent table always means the sub-agent's own
models, even when the parent route uses that category too, and the parent never
falls back onto a model only the sub-agents were given.

The parent always uses `parent`. For a delegated request, the classifier sees
the prompt supplied by the parent and selects one configured target. With
`classify_trigger = "new_session"`, Switchyard reuses that decision for later
requests from the same `session + agent` identity. Use `every_request` to
classify each delegated request. `user_turn` is not supported for sub-agent
routing. Harness-maintenance requests continue through the parent route.

To use Stage Router for parent traffic, replace the `[routes.agent]` table in the
example with the following. The nested `[routes.agent.subagents]` classifier is
unchanged.

```toml
[routes.agent]
id = "agent"
type = "stage_router"
capable_target = "reviewer"
efficient_target = "worker"
picker = "efficient_first"
confidence_threshold = 0.7
context_window = 400000
tool_calling = true
reasoning_levels = ["low", "high", "max"]
```

The parent stage route may also declare `[routes.agent.tool_semantics]` to map
domain-specific tools; delegated sub-agent policy configuration is unaffected.

Clients must still request the route ID (`agent` above). An explicit model name
that is not registered as a route is rejected before sub-agent classification.
`message_hash_fallback` is not supported for sub-agent routing because affinity
requires harness-provided child identity.

Claude Code sends child identity (`x-claude-code-agent-id`) starting with version
2.1.139. Older builds send only the session id, so Switchyard cannot tell a
sub-agent request from the parent's and routes it through the parent route.
When a route with a `subagents` table sees an older Claude Code, Switchyard logs
one warning that a harness upgrade may be required. Upgrade Claude Code to
2.1.139 or later.

To send every delegated sub-agent request to one fixed target without calling a
classifier, replace the `subagents` table above with:

```toml
[routes.agent.subagents]
type = "passthrough"
target = "worker"
```

## Route by role

A harness can choose when to delegate and what context to send. Switchyard can
map each role to a target without a classifier call. Keep the parent route and
targets from the first example and replace its `subagents` table with this one.

```toml
[routes.agent.subagents]
type = "role"
default_target = "worker"

[routes.agent.subagents.targets]
research = "worker"

[routes.agent.subagents.targets.review]
target = "reviewer"
description = "Check a proposed change for bugs."
when = "A patch and its tests are ready."
reason = "Get a second opinion before merging."
review = "Verify each finding against the patch."
```

Use the same model ID, `agent`, for the lead and every worker. Send both headers
on each delegated request, including tool results. A role alone leaves the
request on the parent route.

```sh
curl -sS http://127.0.0.1:4000/v1/decision \
  -H 'Content-Type: application/json' \
  -H 'x-switchyard-is-subagent: true' \
  -H 'x-switchyard-agent-role: review' \
  -d '{"input_format":"openai_chat","request":{"model":"agent","messages":[{"role":"user","content":"Check the sources"}]}}'
```

This returns `reviewer` in `selected.target` without calling a provider.
For inference, use the same headers on the usual model endpoint. The selected
model receives the context the harness sends.

Role names match exactly. Use printable ASCII without leading or trailing
spaces so each name can travel in an HTTP header. Missing or unknown roles
use `default_target`.
A failed request does not fall back to a different role. Keep a separate
response chain for each agent when using `previous_response_id`.

### Keep the lead's role choices in sync

A Python harness can build the role parameter of its existing delegation tool
from the same configuration that routes worker calls. Load the edited
`routes.toml` once and reuse the configured route.

```python
import json
from pathlib import Path

from switchyard.libsy import AlgorithmFactory

source = Path("routes.toml").read_text()
agent = AlgorithmFactory.from_toml(source).build_configured()["agent"]
roles = agent.subagent_roles()
role_parameter = {
    "type": "string",
    "enum": sorted(roles),
    "description": "Choose a worker role. " + json.dumps(roles),
}


def worker_steps(request, role):
    if role not in roles:
        raise ValueError(f"Unknown role {role!r}")
    headers = {
        "x-switchyard-is-subagent": "true",
        "x-switchyard-agent-role": role,
    }
    return agent.run_stream(request, headers=headers)
```

`subagent_roles()` returns only the guidance fields supplied for each role.
Here `research` maps to `{}` and `review` maps to four strings. Target names
stay out of the role parameter. The harness decides how to present the guidance,
start workers and verify their results. Only include guidance suitable for the
lead model. Keep private worker instructions in the harness.
