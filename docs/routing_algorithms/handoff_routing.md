# Handoff routing

The `handoff` policy starts a coding task on the capable model. A decision model
checks each completed tool observation. When its READY probability exceeds the
threshold, the efficient model takes over for the rest of that task.

This policy supports the d3-nano and Nemotron Decide AgentBaton adapters. Its question contains
the frozen training rubric. Its state contains the original task, all tool calls
and results in order, and earlier valid NOT_READY judgments. It uses Switchyard's
existing native decision transport.

## Configuration

Define the capable and efficient completion targets as usual, then add:

```toml
[decision_clients.d3]
format = "system_one"
endpoint = "http://127.0.0.1:8001/v1/systemone"
api_key_env = "D3_API_KEY"
timeout_ms = 30000

[decision_targets.d3_handoff]
id = "d3-nano-lora-checkpoint-400"
decision_client = "d3"

[routes.handoff]
id = "switchyard/handoff"
type = "handoff"
capable_target = "capable"
efficient_target = "efficient"
judge_target = "d3_handoff"
ready_threshold = 0.5
```

For Nemotron Decide, select its decision target and add `state_format = "json_object"`
to the route. Its native formatter serializes the history object. The default,
`"json_string"`, sends the JSON text used by d3. Both use the same frozen training
question and false/true meanings; selecting a model ID alone does not change the format.
A complete Sol/Luna example is in
`benchmark/routing-profiles/tb21-nemotron-handoff-sol-luna.toml`.

The endpoint must serve the trained adapter with the model's native formatter, attention,
and readout. It must reject overlong inputs rather than truncate them. The model ID
above is a deployment name; the router does not download or serve its weights.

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

The judge has no recent-message window. Its input retains every tool observation;
the actor receives the full original request, including its instructions and tools.
Assistant commentary and private reasoning are not part of the trained judge view.
Tool arguments use the normalized protocol's JSON representation.

Switchyard waits for all outstanding tool calls to have results before handoff.
Repeated requests reuse earlier judgments. A valid READY decision is retained;
there is no ongoing quality judge that switches the task back to capable.

Judge errors, invalid scores, incomplete history, and detected history changes
keep the request on capable. Failed judgments do not become synthetic NOT_READY
labels. If the efficient endpoint rejects the full context, the existing completion
fallback retries the unchanged request on capable. Ordinary transport fallback
does not change the retained handoff phase. If neither endpoint can accept the
request, the error is returned without shortening history.

This first version handles a single coding task with text tool observations.
User follow-ups after tool execution and unsupported content stay on capable,
rather than being silently omitted from the judge's evidence.

## Before using it in a benchmark

Check the serving endpoint's probabilities against the offline checkpoint on the
same inputs, including long examples. Confirm that the adapter is loaded, the
false/true options keep their trained meanings, and context overflow is rejected.
Choose any alternative threshold on development data only.

Measure completed-task success, judge latency and cost, successor input cost,
handoff timing, and fallback counts. Offline agreement with readiness labels does
not establish online task success or savings.
