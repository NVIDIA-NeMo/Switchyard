# LLM Classifier Routing

**Task** routing uses the LLM classifier's `capability` mode to judge whether
an efficient model can handle the task or a capable model is needed. Configure
it with `type = "llm_classifier"` and `mode = "capability"`.

The same classifier also supports [escalation](escalation_router_routing.md),
[custom routing](#custom-multi-target-routing) across two or more targets, and
[direct selection](#direct-selection) by an external decision service.

For a task-level decision-model example with detailed instructions, see the
[Jev routing profile](../../benchmark/routing-profiles/tb21-jev-opus-glm.toml).

## Configure a classifier route

This example uses the packaged classifier prompt as intended: it estimates
whether the weak target can complete the task, and keeps the first routing
decision for later requests in the same conversation.

```toml
schema_version = 1

[llm_clients.openrouter]
format = "openai_chat"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[targets.classifier]
id = "openai/gpt-4o-mini"
llm_client = "openrouter"

[targets.strong]
id = "openai/gpt-4o"
llm_client = "openrouter"

[targets.weak]
id = "z-ai/glm-5.2"
llm_client = "openrouter"

[routes.smart]
id = "smart"
type = "llm_classifier"
mode = "capability"
classifier_target = "classifier"
strong_target = "strong"
weak_target = "weak"
base_threshold = 0.5
threshold_step = 0.1
classify_trigger = "new_session"
message_hash_fallback = true
```

`message_hash_fallback` is best-effort: independent sessions with the same
first user message share an affinity key. Prefer an explicit
`x-switchyard-session-id` when repeated opening prompts are possible.

The target table names are local references. Their `id` values are the model
identifiers sent to the upstream provider. The route's `id`, `smart`, is the
model name clients send to Switchyard.

## How the decision works

The classifier target returns a structured verdict containing:

- `p_solve`: the estimated probability that the weak model completes the task.
- `capability_boundary`: `supported`, `uncertain`, `unsupported`, or `unmatched`.
- `primary_rule`: the capability-card rule that determines the boundary.
- `crux`: the hardest material requirement for whole-task success.

For a usable verdict, Switchyard routes to `weak_target` when `p_solve` is
greater than or equal to the applicable threshold. Otherwise it routes to
`strong_target`:

- `supported` uses `base_threshold`.
- `uncertain` uses `base_threshold + threshold_step`.
- `unmatched` uses `base_threshold + unmatched_steps * threshold_step` (`unmatched_steps` defaults to `1`).
- `unsupported` uses `base_threshold + 2 * threshold_step`.

An invalid, inconsistent, or unparseable verdict routes to
`strong_target`. Raising either knob sends more traffic to the strong model.

To stop waiting for a judge that accepts the request but never finishes its
response, set `timeout_ms` on the judge's `[llm_clients]` entry
(see the [TOML schema](../reference/toml_schema.md)); it covers the judge's
retries and the complete verdict body. With `fail_open = true` (the default),
judge timeouts and other HTTP client failures after retries fall back to
`strong_target`. With `fail_open = false`, these failures stop routing without
calling `strong_target` or `weak_target`: the Rust server returns `504` for a
timeout and propagates other HTTP client errors. The deadline applies to every call
through that client. Give the judge its own entry if the answering models need a
different deadline, even when they use the same provider. Without a deadline,
the request can wait indefinitely for the judge.

## Judge model compatibility

The judge must return complete, schema-valid JSON in normal assistant `content`.
Switchyard does not parse provider-specific reasoning fields such as
`reasoning_content`. If `content` is empty or unparseable, the route falls back
to `strong_target` even when the judge request returned HTTP 200. With session
affinity, that fallback can be reused without another judge call.

Capability and escalation routes use JSON Schema structured output by default.
For a provider that supports JSON Object mode but not JSON Schema, set
`response_format_type = "json_object"` on the route. Switchyard then adds the
verdict schema to the judge prompt and validates the returned object locally.

When a vLLM-compatible provider supports `enable_thinking`, configure it on the
judge target through `extra_body`:

```toml
[targets.classifier]
extra_body = { chat_template_kwargs = { enable_thinking = false } }
```

`enable_thinking` is a provider-specific vLLM option, not a general requirement
for reasoning models. Other model/provider pairs may work with reasoning enabled
or use a different control. Verify the judge response shape before deployment.
If reasoning remains enabled, set `max_output_tokens` high enough for both the
reasoning and final JSON. A truncated verdict has the same fail-open result. See
the [target-level `extra_body` reference](../../crates/switchyard-server/CONFIGURATION.md#add-an-llm-client-and-target)
for the server merge behavior.

## Tuning options

| Key | Default | Meaning |
|---|---|---|
| `base_threshold` | required | Lowest `p_solve` that routes a supported task to `weak_target`. Must be between `0` and `1`. |
| `threshold_step` | `0.0` | Amount added for each boundary step. Must be finite and non-negative, and `base_threshold + 2 * threshold_step` must not exceed `1`. |
| `unmatched_steps` | `1` | Boundary steps applied to an `unmatched` verdict. `0`, `1`, or `2`; `2` requires the same confidence as an `unsupported` verdict. |
| `task_anchor` | `opening_task` | Capability and custom modes only. Which user message anchors the judge's task: `opening_task` (the conversation's opening ordinary user message) or `latest_user_turn` (the newest ordinary user message). Escalation and direct modes reject this setting. |
| `recent_turn_window` | unset | With `task_anchor = "opening_task"`, unset sends the opening user task and the latest user message when they differ, `N` sends the opening task plus the last `N` messages after it, and `0` keeps only the opening task. With `task_anchor = "latest_user_turn"`, unset sends the latest ordinary user message alone, `N` sends the `N` messages before it (keeping tool call/result pairs whole) followed by that message last, and `0` keeps only that message, plus any inline system or developer instructions before it. |
| `judge_max_images` | unset | Capability and custom modes only. Limits images attached to the latest user instruction message: `0` omits them from the judge input; `N` rejects requests with more than `N` in that message. See [Control images shown to the judge](#control-images-shown-to-the-judge). |
| `classify_trigger` | `every_request` | When the judge runs. `every_request` judges every request, tool continuations included. `user_turn` judges each new user message and holds that target across the tool calls between. `new_session` judges once and reuses that target for the session. |
| `message_hash_fallback` | `false` | When session metadata is absent, keys affinity from the first user-message text. Requires `classify_trigger = "new_session"` or `"user_turn"`. |
| `prompt` | packaged capability prompt | Replaces the classifier's system prompt. The packaged verdict schema and routing policy remain active. |
| `response_format_type` | `json_schema` | Structured-output mode for capability and escalation judges. Use `json_object` for providers without JSON Schema support. |
| `max_output_tokens` | `4096` | Maximum completion tokens available to the classifier verdict. Must be at least `1`. |
| `judge_deadline_ms` | unset | Bounds the whole judge consultation in milliseconds, the model call and the response drain included. On expiry the judge is treated as unavailable and follows `fail_open`: the route either falls back to the capable tier (default) or stops with a 504. Must be at least `1`. Unset leaves the consultation unbounded. |

To compare candidate values on your workload, see [Tuning](../tuning/index.md).

### Control images shown to the judge

Capability and custom classifiers forward images from the selected messages.
Set `judge_max_images` on the route to limit images attached to the latest user
instruction message:

- Unset: keep its images.
- `0`: replace its images with text markers in the judge input.
- A positive number: reject requests when that message exceeds the limit (HTTP 400), even when `fail_open` is enabled.

Earlier messages and tool screenshots are unchanged and do not count toward the
limit. Tool-result-only messages are not user instructions. The setting does not
change which messages the judge sees or modify the answer request. It does not
pick, resize, or reorder images. Escalation and direct modes reject this setting.

Video blocks are separate. For a text-only judge receiving image or video requests,
configure its target:

```toml
[targets.judge.media]
max_images = 0
video = "omit"
```

For a vision judge, the same table can resize images or extract video frames.
Its `max_images` also counts the frames requested by `video_max_frames`. See the
[media settings](../../crates/libsy-llm-client/MEDIA.md) for a judge/answer example.

Use `classify_trigger = "every_request"` for independent image requests. The
optional message-hash affinity key uses only text, so identical questions about
different images must not share that key.

### Override the classifier prompt

Set `prompt` on the route when the packaged capability rubric does not describe
your weak model. Do not copy the response schema into the prompt: Switchyard
supplies it according to `response_format_type`.

```toml
[routes.smart]
id = "smart"
type = "llm_classifier"
mode = "capability"
classifier_target = "classifier"
strong_target = "strong"
weak_target = "weak"
base_threshold = 0.5
prompt = """
Estimate whether the weak target can complete the request.
Return exactly one JSON object matching the response schema supplied with the request.
"""
```

The override changes the instructions only. The judge must still return the
packaged `crux`, `primary_rule`, `capability_boundary`, and `p_solve` fields.

## Custom multi-target routing

Custom mode accepts an inner JSON Schema and a policy that reads the validated
verdict. The policy selects one of the route's model groups, and you name those
groups yourself, so a route can choose between as many models as you like.

```toml
[routes.smart]
id = "smart"
type = "llm_classifier"
mode = "custom"
default_target = "premium"
prompt = """
Choose the best group for this request.
Return JSON matching the response schema supplied with the request.
"""
response_schema = '''
{
  "type": "object",
  "properties": {
    "decision": {
      "type": "object",
      "properties": {
        "target": {
          "type": "string",
          "enum": ["fast", "balanced", "reasoning", "premium"]
        }
      },
      "required": ["target"],
      "additionalProperties": false
    }
  },
  "required": ["decision"],
  "additionalProperties": false
}
'''

[routes.smart.models]
judge = ["classifier"]
fast = ["fast"]
balanced = ["balanced"]
reasoning = ["reasoning", "premium"]
premium = ["premium"]
any = ["fast", "balanced", "reasoning", "premium"]

[routes.smart.policy]
type = "target_selector"
selector = "/decision/target"
```

The names in `models` reference existing target tables. Switchyard passes the
schema to the provider in a strict structured-output wrapper and validates the
returned JSON again. `jsonptr` resolves the selector against that verdict. A
missing, non-string, or unconfigured label falls back to `default_target`, and
`judge` is never routable.

A verdict names a group, and the **first** model in that group serves the turn.
Later entries are that group's own fallbacks: if the serving call fails, the
client falls through the rest of the chosen group first — `reasoning` retries on
`premium` above — and then through whatever `models.any` adds. Every group's
targets must also appear in `models.any`; one that does not is rejected when the
configuration loads. `models.judge` supplies the judge call's own candidates in
order and is not a completion destination.

The native Rust host attempts only the first `models.judge` candidate. After
that target's configured retries, a failure follows the route's `fail_open`
policy; the host does not try the next judge. A custom host can implement ordered
judge fallback when serving `CallModel`. This is separate from the answering-group
fallback above. See the [native execution policy](../../crates/libsy-llm-client/README.md#headers--auth).

`capable` and `efficient` are reserved names. Use them when you want a group to
carry the tier meaning the stage and composite routers give it; otherwise any
name works.

This separation applies to every classifier mode. Prompts containing the legacy
`{{RESPONSE_SCHEMA}}` placeholder are rejected during configuration validation.

### Forecast and policy assumptions

The packaged prompt forecasts whole-task success for a generic efficient agent.
It produces a probability and capability boundary but does not choose a route.
The deterministic policy applies `base_threshold` and `threshold_step` after
generation.

Without affinity, the runtime judges every request. By default, it sends the
opening task and the latest user follow-up when they differ, excluding tool calls,
tool results, and reasoning. It keeps ordinary user content from messages that
also contain tool results. Set `recent_turn_window` when intervening conversation
context affects the forecast. The window still excludes reasoning, and a turn that
held only reasoning is left out.
If a client sends only a follow-up fragment without the opening task, enable
affinity or include the task history. Threshold tuning changes routing policy;
it cannot recover missing task context.

## Direct selection

Direct mode asks a decision target to select one of the route's model groups,
then serves the first model in that group. The decision service owns the
routing policy.

```toml
[decision_clients.router]
format = "openai_decisions"
endpoint = "https://router.example.com/v1/decisions"
api_key_env = "ROUTER_API_KEY"
timeout_ms = 10000

[decision_targets.router]
id = "router-model"
decision_client = "router"

[routes.direct]
id = "direct"
type = "llm_classifier"
mode = "direct"
default_target = "balanced"

[routes.direct.models]
judge = ["router"]
fast = ["fast"]
balanced = ["balanced"]
premium = ["premium"]
any = ["balanced", "fast", "premium"]
```

Every non-empty group except `judge` and `any` is an option, and its name is the
option ID, so name each group with an ID the decision service returns. Options
are sent in group-name order. A route needs at least two options. `models.judge`
must name a decision target.

The request `input` holds the conversation messages. `recent_turn_window` sets
how many trailing turns it carries after the opening task. The default is 10.

Switchyard routes on the selected option and ignores the probabilities. When
the decision call fails, times out, or returns a choice that is not an option,
the route uses `default_target`. Set `fail_open = false` to stop the request
instead. The decision client's `timeout_ms` sets how long the call may take.

Direct mode is available only on standalone `llm_classifier` routes.

## When the judge runs

`classify_trigger` sets how often the target is re-decided.

`every_request`, the default, judges every request. In an agentic session that
includes every tool continuation, so twenty tool steps means twenty-one
classifications of one task, and the target can change between any two of them.

`user_turn` judges each new user message and holds that target through the tool
calls that follow:

```toml
[routes.smart]
classify_trigger = "user_turn"
task_anchor = "latest_user_turn"   # optional; default is "opening_task"
recent_turn_window = 4             # optional; precedes the latest user message
```

By default (`task_anchor = "opening_task"`), the judge keeps the conversation's
first user message as the task and treats later user messages as follow-ups. In
long interactive sessions where each user message starts a new job, set
`task_anchor = "latest_user_turn"` on capability or custom routes so the judge
scores the newest ordinary user message as the task instead. When
`recent_turn_window = N` is also set, the judge receives the `N` messages before
that user message (keeping tool call and result pairs whole), then that user
message last (LLM judges also append the trailing routing instruction).

Tool results continue the current user turn and reuse its selected target.
A new user message runs the judge again and applies the route's failure policy.
`x-initiator` overrides message-based detection: `user` starts a new turn even
for tool results; `agent` can reuse the prior target even for a user-role message.

If a standalone `llm_classifier` route falls back after an unusable verdict or
judge failure, the fallback replaces the previous selection and is retained for
the new turn's continuations. This also applies when no target has been selected
yet.

For capability routes, the fallback is `strong_target`. With `fail_open = true`
(the default), a judge client failure can therefore replace a previous
`weak_target` selection. With `fail_open = false`, errors returned by the judge
call stop the request. If a host delivers a judge stream that later fails while
libsy reads it, the failure becomes an unusable verdict and can still select
`strong_target`. Custom and direct routes use `default_target` when falling back.

`new_session` judges once and reuses that target for the rest of the session,
including `strong_target` when it was selected as the fallback for an unusable
verdict. There is no warmup period, and later requests skip the judge entirely.

The selection is held in per-session state, so requests without a session
identity are judged every time. Clients can send `x-switchyard-session-id`, or
enable `message_hash_fallback` to key on the first user-message text under
`new_session`.

### Responses continuations by ID

A Responses API client can continue without resending the conversation history.
Switchyard handles state differently depending on the target API:

- **Native Responses targets:** The provider stores the conversation. When answer
  targets use different `[llm_clients]` entries, Switchyard records response and
  conversation IDs with the model that served them, but no transcript. Classifier-only
  clients do not count. When answer targets share one client, no local record is needed.
  The provider's `store` value takes precedence over the request value. If it is
  `false`, Switchyard skips the response ID but still records the conversation ID.
- **Chat Completions or Anthropic Messages targets:** For incoming Responses
  requests, Switchyard retains request and reply messages in memory under the
  response ID. It restores that history on a later `previous_response_id` request.
  This also applies when answer targets share one client. Request `store: false`
  prevents retaining the new response and history, but does not delete earlier
  records. This path supports `previous_response_id`, not provider conversation IDs.

A request with a recorded ID returns to the model that served it without a judge
call or fallback to another provider. This applies to every `classify_trigger`
and to `stage_router` and `composite` routes. Tracking covers buffered replies and
completed streams, including answers returned by `/v1/decision`. Ordinary Chat
Completions and Anthropic Messages requests do not create Responses history.

Each route keeps up to 65,536 distinct ID-to-model records per process. This
limit counts response and conversation IDs recorded over the process's lifetime,
not tokens or simultaneous requests. Records do not expire, and Switchyard does
not remove older records to make room. Cross-format records also retain message
history, so this ID limit is not a memory limit. Memory use depends on the retained
messages as well as the number of IDs.

At capacity, Switchyard logs a warning and returns the reply without retaining
new IDs or history. Existing records remain usable, but a later continuation from
an unrecorded ID may fail. Conflicting native Responses IDs return HTTP 409 with
code `response_state_conflict`. If streaming headers have already been sent, the
stream emits an error instead of changing the HTTP status.

A restart removes all local records and history, and each replica has its own
state. Unknown IDs use normal routing and can still fail at the selected provider.
Send the full history instead of an ID to avoid relying on local continuation
state and to keep dynamic routing across turns.

## Run the route

After [installing the Rust server](../operations/local_evaluation.md#install-the-server), export
the provider credential, validate the configuration, and start the release
binary:

```bash
export OPENROUTER_API_KEY="your-openrouter-key"  # pragma: allowlist secret
switchyard-server --config routes.toml --dry-run
switchyard-server --config routes.toml \
  --host 127.0.0.1 --port 4000
```

Send a request using the route ID:

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"smart","messages":[{"role":"user","content":"Explain why the sky appears blue."}]}'
```

Treat the selected target as model-dependent output, not a fixed test result.
