# Composite Routing

Routing algorithms composed together. One sets the configuration of another and
hands off, so each algorithm runs where its evidence is strongest. The composition
is not restricted to a tree: sequential, conditional, and turn-boundary shapes all
fit the same route type.

## What exists today

One pairing: a classifier selects the stage router's starting policy.
By default, an efficient classification selects efficient-first with `efficient_first_threshold`
(default `0.4`).
A capable classification defaults to capable-first with `capable_first_threshold`
(default `0.0`). Both thresholds are configurable from `0.0` to `1.0`.
Tool signals can still change the tier
during execution. Both algorithms and the
relationship between them are fixed, and the configuration below names them
directly rather than composing arbitrary algorithms.

Under capable-first, `stage.efficient_sticky` defaults to `true`: after switching
to efficient, it stays there until the next user-turn reset or session reset.
Efficient-first defaults to `false`. Set `stage.efficient_sticky` or
`stage.capable_sticky` explicitly to override either default. `stage.hold_turns`
controls finite holds after a switch (`0` disables them).

The capable-first profile adds a planning prompt and defaults to no capable hold.
The efficient-first profile holds model choices for two requests after escalation.
Both profiles use three recent tool results. Explicit shared and profile settings
override these defaults. Set `capable_system_prompt = ""` to disable the planning prompt.

The classifier can use an LLM judge or a decision model. A decision
model is configured through a decision client and target, separately from the
capable and efficient completion targets.

The general form, where any algorithm can target another and set its
configuration, is the direction rather than the current behaviour. Expect this
route's configuration to change as more pairings are added.

## Configuration

```toml
[routes.switchyard]
id = "switchyard"
type = "composite"

[routes.switchyard.classifier]
target = "judge"
base_threshold = 0.5
classify_trigger = "user_turn"

[routes.switchyard.stage]
capable_target = "strong"
efficient_target = "weak"
efficient_first_threshold = 0.4
capable_first_threshold = 0.0

[routes.switchyard.stage.tool_semantics]
observe = ["lookup_customer"]
mutate = ["update_inventory"]
plan = ["create_research_plan"]
new = ["send_message"]
```

`[routes.switchyard.classifier]` is required and takes the `stage_router` classifier fields.
`classify_trigger` sets how often the judge runs: `user_turn` re-picks the tier
whenever the user speaks, `new_session` picks once and holds it.
Compaction continuations keep the selected profile. Translation recognizes native
signals and known summary wrappers, then sets `is_compaction` in the IR. Stage reads
`has_compaction` for its existing history check. Direct IR callers can set these flags.
`[routes.switchyard.stage]` takes the stage settings, but accepts neither `picker`
nor a second `classifier`. The outer classifier supplies the default tier.
The stage table and both profiles also reject `cache_aware` and `max_cache_penalty`.
The [cache-aware check](stage_router_routing.md#cache-aware-switches) runs only on
a standalone `stage_router` route.
`confidence_threshold` remains an alias for `efficient_first_threshold`.
Custom `tool_semantics` remain stage-local and have the same additive behavior as
on a standalone stage route. You can also add an optional
`[routes.switchyard.stage.pool]` table (`targets` and optional `positions`) so
both stage profiles score across more than two targets. `stage.pool` cannot be
combined with per-profile `capable_target` or `efficient_target` overrides.

### Independent stage profiles

Profiles inherit targets from `stage`. Override either target to use its configured client for that tier.
Completion fallbacks stay within the selected profile's target pair.

```toml
[routes.switchyard.efficient]
picker = "efficient_first"
confidence_threshold = 0.5
efficient_sticky = false
capable_system_prompt = "Resolve the difficult step."
efficient_system_prompt = "Carry out the next concrete step."

[routes.switchyard.capable]
capable_target = "alternate_strong"
efficient_target = "alternate_weak"
picker = "capable_first"
confidence_threshold = 0.2
efficient_sticky = true
capable_system_prompt = "Plan the work and resolve uncertain steps."
efficient_system_prompt = "Continue implementing the plan."
```

Both profiles use the [stage tuning and prompt settings](stage_router_routing.md#knob-reference).
The judge's verdict selects `efficient` or `capable`. Their pickers default to
efficient-first and capable-first respectively. Override `picker` to use either
mode in either profile, including capable-first in both.
Each profile can also define its own `classifier` table, using the standalone
stage classifier settings and target. It runs only when stage signals abstain.
On model fallback, each candidate receives the active profile's prompt for its tier.
Omitted settings inherit from `stage`, including the corresponding threshold.
A supplied `tool_semantics` or `handoff_notes` table replaces the shared table.

With `user_turn`, each new user message resets holds and tool signals and starts
on the selected profile's initial tier. Its classifier runs only on tool continuations.
Signals use only the current user turn. `new_session` retains session-wide state.

## Custom LLM classifier

To select a tier directly with your own prompt, keep the stage block and use:

```toml
[routes.switchyard.classifier]
mode = "custom"
target = "judge"
classify_trigger = "user_turn"
max_output_tokens = 64
prompt = 'Choose efficient unless capable offers a concrete advantage for this task. Return JSON with decision.target set to efficient or capable.'
response_schema = '''
{"type":"object","properties":{"decision":{"type":"object","properties":{"target":{"type":"string","enum":["efficient","capable"]}},"required":["target"],"additionalProperties":false}},"required":["decision"],"additionalProperties":false}
'''
policy = { type = "target_selector", selector = "/decision/target" }
```

The schema is validated locally. The selector names a tier, and the existing
stage targets supply its model. Custom classifiers always fall open: a missing
or invalid verdict or a client failure retains the previous tier, or uses the
configured stage default for a new session. A failed `new_session` judgment retains
that fallback so tool continuations do not call the judge again.
`fail_open = false` is rejected for custom classifiers. Capability thresholds and
decision-model settings cannot be combined with `mode = "custom"`.

## Decision model classifier

Use a decision target as the classifier. Keep the stage block above
and replace its LLM classifier settings with:

```toml
[decision_clients.decisions]
format = "system_one"
endpoint = "https://openrouter.ai/api/alpha/decisions"
api_key_env = "OPENROUTER_API_KEY"
timeout_ms = 5000

[decision_targets.judge]
id = "inception/mercury-decide:free"
decision_client = "decisions"

[routes.switchyard.classifier]
target = "judge"
classify_trigger = "user_turn"
```

The judge must be a decision target. Switchyard then uses the default decision
settings. Add a `[routes.switchyard.classifier.decision]` table to change them.
See the [decision client reference](../reference/toml_schema.md#decision_clientsname)
for OpenAI Decisions configuration.

The judge receives the opening task, the recent conversation window, and one choice
question. Composite excludes inline system and developer messages from this input.
The default choices are `capable` (start with the capable model) and `efficient`
(start with the efficient model). The classifier selects capable when
`probabilities.capable` is above `cutoff`. The Composite default cutoff is `0.92`.
Calibrate the cutoff for your tasks and models. Omit LLM-only settings such as
`base_threshold`, `threshold_step` and `prompt` when using a decision model.
On judge failure, the default is to retain the last classified tier or use
efficient for a new session. Set `classifier.fail_open = false` to return the error.

To ask a custom question, set `instructions`, `choices`, and `apply_cutoff_to`
in the decision block. The probability of the `apply_cutoff_to` choice must be
above `cutoff` to select the capable tier. Any other result selects the
efficient tier. This also works in standalone and Stage decision judges.

```toml
[routes.switchyard.classifier.decision]
cutoff = 0.92
instructions = "Choose the Stage profile best suited to the task."
apply_cutoff_to = "capable_first"
choices = [
  { id = "capable_first", description = "Start capable" },
  { id = "efficient_first", description = "Start efficient" },
]
```

## Sessions

The tier is retained per session, so send `x-switchyard-session-id` and each
conversation keeps its own. A client that sends no session ID can set
`classifier.message_hash_fallback = true`, which keys on the first user message
instead. Conversations that open with the same text then share a tier.

Rust hosts can pass saved state to `Algorithm::run_stream_with_host_state`.
Python hosts can pass `state` to `run_stream`, saving `outcome.state` after
non-final keyed turns. With caller-managed state, the router uses the supplied
tier even when the request has a session ID. See
[Store routing state in your application](../reference/host_integration.md#store-routing-state-in-your-application).

Rust code that calls `Algorithm::run_stream` without a session ID can also pass
`State` directly; with a session ID, `run_stream` uses in-memory storage.
`switchyard-server` starts each request with an empty `State`, so server clients
still send `x-switchyard-session-id`.

## Example use

An interactive coding agent in auto-mode. The classifier reads the user turn and
picks the tier. The stage router runs the tool execution loop on its own signals
until the next user turn.
