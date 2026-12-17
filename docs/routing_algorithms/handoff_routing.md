# Handoff routing

The `handoff` policy starts a coding task on the capable model. After each
completed tool call, a decision model judges whether the task is ready to hand
off. When its READY probability exceeds the threshold, the efficient model takes
over for the rest of that task.

The decision model can be any model served through a System One endpoint
(`/v1/systemone`). Switchyard asks it one Boolean question named `handoff`. True
means READY: the efficient model can finish the remaining work. False means
NOT_READY. The question carries fixed instructions. The input holds the original
task, every tool call and result in order, and the earlier NOT_READY judgments.

## Configuration

Define the capable and efficient completion targets as usual, then add:

```toml
[decision_clients.decisions]
format = "system_one"
endpoint = "http://127.0.0.1:8001/v1/systemone"
api_key_env = "DECISION_API_KEY"
timeout_ms = 30000

[decision_targets.handoff_judge]
id = "my-handoff-decision-model"
decision_client = "decisions"

[routes.handoff]
id = "switchyard/handoff"
type = "handoff"
capable_target = "capable"
efficient_target = "efficient"
judge_target = "handoff_judge"
ready_threshold = 0.5
```

`judge_target` must name a decision target. `ready_threshold` defaults to 0.5,
and a probability equal to the threshold stays on capable.

`state_format` sets how the history reaches the decision model:

- `"json_string"` (default) sends the history as one JSON text string.
- `"json_object"` sends the history as a JSON object. The endpoint serializes it.

Use the format your decision model was trained with. The model ID is the name the
endpoint serves; Switchyard does not download or serve model weights. The endpoint
must reject overlong inputs rather than truncate them. The decision client sends the
API key and the task's tool history, so use an `https://` endpoint unless the decision
model runs on the same host. See the
[decision client reference](../reference/toml_schema.md#decision_clientsname) and
[decision protocols](../protocols/decisions.md) for the endpoint settings.

Use a stable session ID, and distinct task and agent IDs where a session contains
multiple tasks or agents. SDK callers without a session must carry the returned
routing state into later calls. Send complete conversation history on each request.

When a request has no session ID, the router uses the request body's
`prompt_cache_key` as the session ID. Codex sets this field to its conversation
ID. Some relays resend Codex requests without its session headers but keep the
body, so the handoff state still carries over between turns. Without a session ID
or `prompt_cache_key`, the router keeps no state. Each request then judges the full
history again, which adds one judge call per tool turn.

## Context and fallback

The judge has no recent-message window. Its input keeps every tool observation.
The actor receives the full original request, including its instructions and tools.
The judge does not see assistant commentary or reasoning.
Tool arguments use the normalized protocol's JSON representation.

Switchyard waits for all outstanding tool calls to have results before handoff.
Repeated requests reuse earlier judgments. After 30 seconds of judge calls, a request
starts no new call and goes to capable. Later requests judge the remaining tool turns.
A READY decision is kept for the rest of the task; the router does not switch the task
back to capable.

Judge errors, invalid scores, incomplete history, and detected history changes
keep the request on capable. Failed judgments do not become synthetic NOT_READY
labels. If the efficient endpoint rejects the full context, the existing completion
fallback retries the unchanged request on capable. Ordinary transport fallback
does not change the retained handoff phase. If neither endpoint can accept the
request, the error is returned without shortening history.

This first version handles a single coding task with text tool observations.
User follow-ups after tool execution and unsupported content keep the request on capable.

## Before using it in a benchmark

Check that the endpoint returns the same probabilities as the decision model gives
offline on the same inputs, including long ones. Confirm that true still means READY
and that overlong inputs are rejected. Choose any other threshold on development
data only.

Measure completed-task success, judge latency and cost, successor input cost,
handoff timing, and fallback counts. Offline agreement with readiness labels does
not establish online task success or savings.
