# Stage Router

**Execution** routing uses the stage router to choose a model from tool results
and agent progress. Configure it with `type = "stage_router"`.

Stage-router routing sends each request to either a **capable** model or a
typically cheaper **efficient** one, depending on where the agent is in its run.
You can also add optional intermediate targets with a `[routes.<name>.pool]`
table. The goal is to spend the capable model on turns that need exploration or
error recovery and let the efficient model carry routine, mechanical work.
Choose a required `picker` for ambiguous turns, tune the split with
`confidence_threshold`, and optionally add an LLM classifier.

Model-call fallback happens after the routing decision. Eligible context-window
or availability failures can try the route's other completion target. See
[Context-Window Handling](../operations/context_window.md).

## Retrying a discarded answer in an embedded client

A discarded answer adds no tool results. Running Stage again on the same
history can select the same model. Rust clients that run two-tier Stage or
Composite can call `switchyard_libsy::retry_tier` instead. Pass the tier that
served the answer, the reason you discarded it, and the number of consecutive
rejections for this request, including this one.

- `RejectedOutput::OutputLimit` switches from efficient to capable on the
  first confirmed token limit. Keep the caller's limit. If the capable retry
  also hits it, stop and report the limit.
- `RejectedOutput::Unusable` allows one retry on the same tier for an empty
  answer or malformed tool call. A second rejection switches from efficient
  to capable. A third rejection stops retries, even if the reason changed.

Retry only when the deadline and budget allow another paid call. Discard the
whole rejected answer before running any tools. Keep the original task and
accepted history. After a switch, keep the capable model until the next user
turn, without another judge call. Count rejections separately for each agent
and reset the count after an accepted answer.

The server does not replay a response that it has already sent. Clients must
not report a network interruption, missing usage, or a tool error as an output
limit.

## How it works

A tool-using agent's run moves through stages that call for different amounts of
model capability. The built-in vocabulary is calibrated for coding agents: it
recognizes file observation, mutation, planning, shell activity, and test results.

For each LLM call without an active hold, stage-router estimates the agent's state from the
conversation's **tool-result history**, scoring signals in two directions:

- **RECOVERY → capable**: `severity` (windowed error severity), `spinning` (deep
  churn with no reads or writes), and `exploring` (reading or planning without
  producing) push toward the capable tier.
- **PROGRESS → efficient**: `production_intensity` (the share of recent
  recognized operations that are writes or edits) pushes toward the efficient
  tier with 1.5 times the weight of one signal. Production with no error in the
  recent window adds 1.2 more signals toward efficient, so clean production
  resolves a turn to the efficient tier on its own, even when writes are a small
  share of recent operations.

The axes are **corroborative**: the signed score is `tanh`-squashed to a
confidence in `[0, 1]`. One maxed scoring dimension produces about `0.46`;
corroborating evidence pushes confidence decisively past a `0.5` threshold.
Repeated failures, critical-error severity, and context compaction are hard
overrides to the capable tier. Set `compaction_override = false` to disable the
compaction override in either picker. Active holds bypass signal extraction and scoring.
Severity and test results come from tool output that ran something. The contents
returned by the built-in read and search tools do not count, unless the tool
reports a failure. Reading a missing file does not add error severity, even
when the tool marks the result as an error.

`confidence_threshold` sets how sure that estimate must be before the router acts
on the signal alone. Scores inside the ambiguous band go to the optional
classifier and then, if it cannot decide, to the picker's default tier. A turn
with no tool-result history follows the same fallback path.

The routing decision for one turn:

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 36, "rankSpacing": 38}}}%%
flowchart TB
    start(["New turn"])
    hold{"Active hold?"}
    heldRoute(["Route to held tier<br/>confidence = 1.0"])
    history[/"Read tool-result history"/]
    recovery{"Hard recovery signal?"}
    scorer["Compute signed tool-signal score"]
    band{"Outside the<br/>ambiguous band?"}
    classifier{"Usable classifier verdict?"}
    capable(["Route to CAPABLE"])
    signalRoute(["Route by score sign<br/>negative → efficient · positive → capable"])
    classifierRoute(["Route by classifier verdict"])
    defaultRoute(["Route to picker default"])

    start --> hold
    hold -->|Yes| heldRoute
    hold -->|No| history
    history --> recovery
    recovery -->|Yes| capable
    recovery -->|No| scorer
    scorer --> band
    band -->|Yes| signalRoute
    band -->|No · ambiguous| classifier
    classifier -->|Yes| classifierRoute
    classifier -->|No · absent or invalid| defaultRoute

    classDef input fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e,stroke-width:2px;
    classDef process fill:#f8fafc,stroke:#64748b,color:#1e293b,stroke-width:1.5px;
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px;
    classDef capable fill:#ede9fe,stroke:#7c3aed,color:#4c1d95,stroke-width:3px;
    classDef outcome fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px;

    class start,history input;
    class scorer process;
    class hold,recovery,band,classifier decision;
    class capable capable;
    class heldRoute,signalRoute,classifierRoute,defaultRoute outcome;
```

Both pickers support `hold_turns` (default `2`), plus `capable_sticky` (default
`false`) and `efficient_sticky` (default `false` on standalone routes; `true` on
composite's capable-first profile). A positive `hold_turns` value holds the newly selected tier for that
many requests after a switch, excluding the switch request. That applies to
capable, efficient, and each intermediate tier in a target pool. Held requests
do not restart the counter. A finite capable hold also starts or restarts on a
signal-driven capable decision. Active endpoint holds return the selected tier
at confidence `1.0` before extracting tool signals or scoring, skipping the
fallback judge. Intermediate pool holds still check hard overrides so critical
failures, repeated failures, and enabled compaction escalate to capable
immediately. Passing tests do not end holds early, and held requests receive no
handoff notes.

Set `hold_turns = 0` to disable finite holds. Set `capable_sticky = true` or
`efficient_sticky = true` to pin to that tier after switching into it. The
initial selection does not activate a pin. Sticky pins override later signals,
including passing tests and critical errors, and skip the fallback judge. If
both are `true`, the first tier switch pins its destination. Switches chosen by
signals, the fallback judge, or the picker default all count.

Holds use the existing session state and are separate for each agent ID. Supply
a stable session ID across requests. A pin ends when that session state is
cleared (including session completion, expiry, or a server restart). Negative
`hold_turns` values (including `-1`) and values above `4294967295` are rejected.

## Pickers

The picker name says which tier is the **default**: the tier used when the
signals are ambiguous and no classifier verdict is available.

- **`efficient_first`**: efficient is the default; escalate to capable only when
  the signals (or the classifier) clearly say so. Cost-first.
- **`capable_first`** *(experimental)*: capable is the default; drop to efficient
  only when the signals (or the classifier) clearly say so. Quality-first.

Both pickers read the same signals; only the default tier differs.

!!! warning "`capable_first` is experimental"

    The [SWE-Atlas-QnA results](../benchmarks.md#swe-atlas-qna) report accuracy and cost
    savings for `capable_first`. It has no calibrated threshold. The server logs a
    warning at startup when a route selects it. Use `efficient_first` unless you
    are running your own calibration. See
    [Reachable scores per picker](#reachable-scores-per-picker) for what a
    threshold can and cannot do with each picker.

## Tuning `confidence_threshold`

The tool-signal scorer gives each turn a signed score in `(-1, 1)`: negative
scores point to the efficient tier, positive scores point to the capable tier,
and the absolute value is the confidence. `confidence_threshold` creates a
closed **ambiguous band** from `-threshold` to `+threshold`. Scores outside the
band make a signal-based decision; scores inside it go to the optional
classifier or fall back to the picker's default tier.

The TOML schema requires you to choose `picker` explicitly; there is no implicit
default.

**Set `0.5` explicitly.** `confidence_threshold` is required by the TOML schema;
`0.5` is the recommended starting point, derived from many coding benchmarks,
and what the example below uses.

### Reachable scores

The scorer adds a few signals from the recent tool results. Error severity and
stalls count toward the capable tier. Writes count toward the efficient tier.
Each signal is bounded, so a turn's confidence can only reach a few values.
These are the ones that matter when you choose a threshold:

| Situation in the recent window | Confidence | Direction |
|---|---|---|
| A soft error alone | 0.21 | Capable |
| A hard error alone, or a stall alone | 0.46 | Capable |
| Every operation is a write, with a soft error | 0.49 | Efficient |
| One write among three operations and no error, the smallest clean-production score at the default window | 0.69 | Efficient |
| A hard error plus a stall | 0.76 | Capable. The most the signals reach in this direction (0.7616). |
| Every operation is a write and no error | 0.87 | Efficient. The most the signals reach in this direction (0.8741). |

Production turns the stall signals off, so with any production in the window
the capable side stays below 0.46. An error in the window removes the
clean-production bonus, so with a hard error the efficient side reaches at most
0.24. The unit test `scorer_ceilings_match_the_documented_values` in
[`crates/libsy/src/algorithms/util/stage.rs`](../../crates/libsy/src/algorithms/util/stage.rs)
pins these values, so a change to the scorer fails CI until this table is
updated.

### Reachable scores per picker

Both pickers use the same score. The picker only sets which direction the
signals must prove.

| Picker | The signals move a turn to | Reachable confidence | What a threshold means |
|---|---|---|---|
| `efficient_first` | Capable (escalation) | Up to 0.7616 | At `0.5`, a hard error alone (0.46) stays in the band, so an escalation needs a second signal, a hard override, or the classifier. Below 0.46, a hard error alone escalates. At `0.77` and above, the signals never escalate; only overrides, capable holds, and the classifier can. |
| `capable_first` | Efficient (offload) | Up to 0.8741, and at most 0.49 when an error is in the window | At `0.5`, clean production offloads (0.69 and up at the default window) and nothing else does. Below 0.49, production with a soft error in the window also offloads. At `0.88` and above, the signals never offload. |

Lower the threshold to let the signals decide more turns. Raise it to keep more
turns on the picker's default tier. Hard overrides, capable holds, and the
classifier do not use the threshold. The server warns at startup that
`capable_first` has no calibrated threshold.

### What `0.5` means with `efficient_first`

![Illustrative Stage score distribution with an ambiguous band from -0.5 to 0.5. Scores below -0.5 route efficient, scores in the band fall back to efficient, and scores above 0.5 route capable. Dotted markers show the most the signals can reach: +0.76 toward capable and -0.87 toward efficient.](../assets/stage-router-threshold.svg)

With `picker = "efficient_first"`, no classifier, and a threshold of `0.5`:

- scores below `-0.5` route to efficient from the tool signals;
- scores from `-0.5` through `+0.5` are ambiguous and fall back to efficient;
- scores above `+0.5` route to capable from the tool signals.

Hard overrides and capable-hold state can still select capable independently of
this score. Lowering the threshold narrows the ambiguous band, so more turns are
decided directly by the scorer. Raising it widens the band, so more turns use the
picker default (or the classifier, when configured). That movement changes the
efficient/capable routing split.

| `confidence_threshold` | Behavior | Typical use |
|---|---|---|
| `0.0` | Every non-zero score makes a signal-based decision. A neutral score or missing tool history still falls through. | Maximize decisions by the tool-signal scorer. |
| `0.5` | Scores from `-0.5` through `+0.5` are ambiguous. | Recommended starting point, derived from many coding benchmarks. |
| `1.0` | Every ordinary score is ambiguous; hard overrides and capable holds still apply. | Classifier-driven when a classifier is configured; picker-driven otherwise. |

A route with a `1.0` threshold remains valid without a classifier. In that case,
ordinary sub-threshold turns fall back to the picker's default tier; hard
overrides and capable-hold behavior still apply.

The signal-vs-classifier split is dataset-dependent. Measure it in production:
`/v1/stats` reports decision counts by source and selected target, plus aggregate
scorer metrics. Response headers and structured decision logs explain individual
selections.

### Calibrating the threshold from run data

Use about 10% of your representative tasks. Replay their agent histories through
the Stage tool-signal scorer and collect the unthresholded signed score for each
ordinary turn. Track hard overrides and capable holds separately because changing
the threshold does not affect them. Plot the score distribution, then overlay
candidate ambiguous bands.

For `efficient_first`, count how many turns fall below the band, inside it, and
above it. Without a classifier, those regions map to signal-selected efficient,
default-efficient, and signal-selected capable decisions. Choose the threshold
that gives the routing split you want, then validate it on the same sample before
running the full task set.

## Cache-aware switches

In a long conversation, the model that just answered already has most of the
prompt in its provider's prompt cache, where cached tokens cost a fraction of
fresh input tokens. Another model that has not served the conversation recently
has a colder cache, so switching to it means paying full input rates to
re-process tokens the current model could read from cache.

With `cache_aware = true`, Stage checks that cold-cache cost before a
discretionary switch. If losing cache makes the switch too expensive, Stage
blocks the switch and keeps the agent on its current model.

The check is off by default. Turn it on for a `stage_router` route:

```toml
[routes.stage]
type = "stage_router"
# ... the route's other keys ...
cache_aware = true
max_cache_penalty = 2.5   # optional, defaults to 2.5
```

**Intuition for `max_cache_penalty`:** It is the maximum **cold-cache cost
multiplier** you will pay when switching to a pricier model.

- `max_cache_penalty = 2.5` means: *"Allow the switch unless losing cache makes
  the destination call cost more than **2.5×** what it would cost at the
  destination's rates with the current model's warm cache."*
- It does **not** penalize a model for being more expensive than the current
  model. If your capable model costs 100× more than your efficient model,
  switching to it with a warm cache still has a cache penalty of `1.0` and goes
  through.
- Moving to a cheaper model that costs no more than staying (for example,
  dropping from capable back to efficient) **always goes through**, no matter
  how cold its cache is.

The check is meant for long sessions with large prompts. It does nothing until
the session has enough calls on both models to estimate their costs. See
[How the check estimates cost](#how-the-check-estimates-cost).

### Set up the check

Only a standalone `stage_router` route accepts `cache_aware` and
`max_cache_penalty`. `composite` and `auto` routes reject both keys when the
config loads.

The check also needs everything in this list. When an item is missing, the
check does nothing and Stage's pick stands. Switchyard logs no warning, and
`--dry-run` still passes.

- **A server that makes the model calls.** `switchyard-server` records each
  completed call. A program that makes the calls through `run_stream`, such as
  the Python bindings, records none.
- **A session ID.** Send the same ID with every request of a session, and a
  different ID for each session. Codex and Claude Code send a session ID that
  Switchyard reads. For other clients, set the `x-switchyard-session-id`
  header.
- **A price for every model on the route.** Switchyard looks up each price by
  the exact `id` of the target. The bundled price table has separate entries
  for `gpt-6-luna` and `openai/gpt-6-luna`, and an `id` that it does not list
  has no price. A switch to or from a model without a price is not checked.
  To add or change prices, pass `--pricing-file`. That file replaces the whole
  bundled table, so list every model in it. On a route with a `pool`, list
  each pool target.
- **Cache-read token counts from the provider.** The check learns each
  model's cache use from the counts that the provider reports. A call without
  a cache-read count adds no cache sample.

#### Example route

This route turns the check on for two models that the bundled price table
lists. Save it as `routes.toml`:

```toml
schema_version = 1

[llm_clients.openrouter]
format = "openai_chat"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[targets.capable]
id = "openai/gpt-6-astra"
llm_client = "openrouter"

[targets.efficient]
id = "openai/gpt-6-luna"
llm_client = "openrouter"

[routes.stage]
id = "switchyard/stage"
type = "stage_router"
capable_target = "capable"
efficient_target = "efficient"
picker = "efficient_first"
confidence_threshold = 0.5
cache_aware = true
max_cache_penalty = 2.5         # optional, defaults to 2.5
```

To use your own rates, or a model that the bundled table does not list, save
the prices as `prices.toml`. Rates are in USD per million tokens. The rates
below are examples:

```toml
[[prices]]
models = ["openai/gpt-6-astra"]
input = 10
output = 50
cache_read = 1
cache_write = 12.5

[[prices]]
models = ["openai/gpt-6-luna"]
input = 0.1
output = 0.5
cache_read = 0.01
cache_write = 0.125
```

Validate the config, then start the server:

```bash
switchyard-server --config routes.toml --pricing-file prices.toml --dry-run
switchyard-server --config routes.toml --pricing-file prices.toml --port 4000
```

Leave out `--pricing-file` to use the bundled table.

### How the check decides

The check runs after Stage picks a model and before Switchyard sends the
request. It only evaluates discretionary switches:

| What Stage picked | What the check does |
|---|---|
| The current model (model that served the agent's last call) | Nothing. The agent stays on the current model. |
| A model chosen by a hard override or a hold | Nothing. Hard overrides and holds always take precedence. |
| A different model, for any other reason | Runs the cost check below. Blocked switches log and count `decision = "cache_stay"`. |

For a proposed switch, Switchyard estimates three dollar bills for the next
call:

- **`stay_cost`**: staying on the current model, at the current model's rates.
- **`switch_cost`**: moving to the destination model, at the destination's
  rates and predicted (colder) cache.
- **`same_usage_cost`**: the baseline bill if the destination model had the
  **current model's** predicted cache hits, cache writes, and reply size,
  priced at the **destination's** rates.

The cache penalty is the ratio of the destination's expected bill to that
warm-cache baseline:

```text
cache_penalty = switch_cost / same_usage_cost
```

Because both `switch_cost` and `same_usage_cost` use the destination's rates,
the price difference between the two models cancels out. The penalty is `1.0`
when the destination uses the same tokens as the current model, and rises when
the destination reads less from cache, writes more to cache, counts more prompt
tokens, or writes a longer reply.

Stage **blocks the switch** (and keeps the current model) only when **both**
conditions hold:

1. `switch_cost > stay_cost` — switching actually costs more than staying.
2. `cache_penalty > max_cache_penalty` — the cold-cache multiplier exceeds your
   limit.

In every other case, the switch goes through:

- A switch with `cache_penalty == max_cache_penalty` goes through.
- A switch with `switch_cost <= stay_cost` goes through, whatever its penalty.
- If `same_usage_cost` is zero, the log records `cache_penalty` as `null`, and
  Stage blocks the switch whenever `switch_cost > stay_cost`.

#### Concrete example

Suppose the current model reads all 100,000 prompt tokens from its cache. The
destination charges **$10 / 1M** for fresh input and **$1 / 1M** for cache
reads (a 10× cache discount). Ignoring cache writes and output:

- If the destination also read 100% of the prompt from cache, the call would
  cost **`$0.10`** (`same_usage_cost`).
- As the destination's cache gets colder, `switch_cost` and `cache_penalty`
  rise:

| Destination cache hit | `switch_cost` | `cache_penalty` (`switch_cost / $0.10`) | Decision at default `2.5` (if `switch_cost > stay_cost`) |
|---|---:|---:|---|
| 100% (warm cache) | $0.10 | `1.0` | Allow |
| 83% | $0.253 | `2.53` | Block (`2.53 > 2.5`) |
| 50% | $0.55 | `5.5` | Block (`5.5 > 2.5`) |
| 0% (cold cache) | $1.00 | `10.0` | Block (`10.0 > 2.5`) |

Stage's [handoff note](#optional-handoff-notes) and capable hold follow the
model that actually serves the request. When the check blocks an escalation and
keeps the efficient model, Switchyard does not attach an escalation note and
does not start a capable hold.

### Choosing a limit

`max_cache_penalty` must be a finite number, `1` or greater. The default is
`2.5`.

| Setting | Behavior on switches to a pricier model |
|---|---|
| `1` (strictest) | Blocks any switch where a colder cache (or extra tokens) adds any cost above the destination's warm-cache bill. |
| `2.5` (default) | Allows switches up to 2.5× the destination's warm-cache bill; blocks heavier cache misses. |
| Higher (`5`, `10`, …) | Allows more switches through. Once the limit reaches the destination's `input rate / cache-read rate`, cache misses alone can no longer trigger a block. |

**Check your model's cache discount first.** Divide the destination's fresh
input rate by its cache-read rate to see the range where cache misses matter:

- **10× cache discount** (e.g., $10 input / $1 cache read): input cache misses
  alone produce penalties from `1` to `10`. The default `2.5` sits near the
  lower end of that range.
- **2× cache discount** (e.g., $10 input / $5 cache read): input cache misses
  alone stay between `1` and `2`, so `2.5` rarely blocks unless cache writes or
  longer replies add cost. Try a value between `1` and `2` instead.

The default `2.5` is a starting value, not tuned for every workload. To tune it
on your own tasks:

1. Run a sample of long-session tasks with `cache_aware = false`, then again
   with `cache_aware = true` and `max_cache_penalty = 2.5`. Include tasks that
   the efficient model fails on its own. Those tasks show whether a blocked
   switch to the capable model costs a pass.
2. Compare task success and total cost between the two runs.
3. Inspect what the check did:
    - `/metrics` counts blocked switches in
      `switchyard_cache_aware_decisions_total`. The counter has no entry for
      an allowed switch, so a count of zero does not show that the check ran.
    - The `cache-aware check` log line prints `cache_penalty` and the decision
      for each priced switch (blocked switches log at `info`; allowed switches
      log at `debug`, visible with `RUST_LOG=debug`).
    - If debug logs show no `cache-aware check` lines for a session, the check
      priced no switch in that session. Either the session did not accumulate
      enough history on both models, or an item under
      [Set up the check](#set-up-the-check) is missing.
4. Adjust and re-test:
    - **Raise** `max_cache_penalty` if task success drops; set it at or above
      the `cache_penalty` of the blocked switches you want to allow.
    - **Lower** `max_cache_penalty` (down to `1`) if task success holds and you
      want to block more expensive switches.
    - If no value improves on `cache_aware = false`, leave `cache_aware` off.

Keep these points in mind when tuning:

- **Blocking can persist across turns.** When the check blocks an escalation,
  the agent stays on the efficient model, so the capable model's return-cache
  history does not change. Subsequent escalations will usually see a similar
  penalty and stay blocked until a hard override fires or Stage stops
  escalating. Watch task success when lowering the limit.
- **The limit does not cap model price.** Because `cache_penalty` uses the
  destination's rates in both numerator and denominator, a warm switch to a
  100× pricier model still has a penalty of `1.0` and passes. To exclude an
  expensive model, remove it from the route's targets.
- **Prices and cache counts are required.** Switchyard uses its bundled price
  table or `--pricing-file`, and relies on provider-reported cache-read token
  counts. If either model lacks a price or cache-read counts, the check does
  nothing and Stage's pick stands.

### How the check estimates cost

The check reads the session's routing history. For every completed call, the
history records the model that served it, the call's agent ID and its turn ID.
From that history, Switchyard estimates the tokens of the next call on each
model and prices them. The check builds its three costs in these steps:

1. Prompt tokens. For each model, the check multiplies the size of the
   incoming prompt in bytes by the model's usual number of tokens per byte.
   The usual number is the median of the model's 32 most recent measured
   prompts in the session.
2. Output tokens. The check uses the median of the 32 most recent output
   token counts that the model reported in the session. It needs at least
   three counts.
3. Cache reads and writes. The check divides the cache reads on some of the
   agent's earlier calls by the prompt tokens of those calls. It applies that
   share to the expected prompt. It does the same for cache writes. The
   earlier calls are up to eight of the agent's most recent calls of the
   same kind as the next call:
    - For the current model, they are the calls that stayed on it.
    - For the destination, they are the calls that returned to it after
      another model had served the agent.
4. Cost. Switchyard prices the input that is not read from the cache, the
   cache reads, the cache writes, and the output at each model's rates.
5. The cost of moving without a change in tokens. Switchyard prices the
   current model's expected tokens again, at the destination's rates. A
   price table can have a separate rate for cache writes that last one hour.
   When the destination has no such rate, the check prices the current
   model's one-hour cache writes at the destination's ordinary cache-write
   rate.

The check does nothing, and Stage's pick stands, when it lacks a token
estimate or a price for one of the two models. For a token estimate, the
check needs all of these:

- three measured prompts on each model,
- two earlier stays on the current model,
- two earlier returns to the destination.

When one of the models has fewer than three output token counts, the check
compares input cost only, for both models.

### Logs and metrics

The `cache-aware check` log line has both token estimates, the three costs,
the cache penalty, and the decision. Switchyard logs a stopped move at info
level and an allowed move at debug level.

`/metrics` counts stopped moves in `switchyard_cache_aware_decisions_total`.
The counter has two labels. `decision` is `cache_stay` for a stopped move.
`target_name` is the model that the agent stayed on.

Stage's own `decision_source` label records Stage's pick before the check.
See [Decision sources](#decision-sources).

### Limits of the check

- Send the same session ID with every request of a session, and a different
  ID for each session. The check reads only the calls of the current session,
  so each session starts with no history.
- Switchyard keeps the history in the memory of one process, with the
  session's other routing state. The history is lost after the session's
  final request, after an hour without a request, after a config reload, and
  after a restart. When several Switchyard processes serve one session, each
  process has only the calls that it served.
- The session keeps one record per completed call. The record has the call's
  IDs, the model that served it, its token counts (if reported), and its
  measured prompt size (if available). It has no prompt text and no request
  headers. The 32-sample and 8-sample limits apply to each estimate. They do
  not limit memory use: the history grows for as long as the session stays
  active.
- A successful call without reported token counts still shows which model
  served the agent last. The check uses it to tell a stay from a return. It
  adds no token sample.
- The check uses the same incoming instructions, messages and tools for both
  estimates. Routing can add instructions and a handoff note to the request.
  The check assumes that these additions are small compared with the incoming
  prompt. The history records the size in bytes of the prompt that Switchyard
  sent, which includes these additions.
- The check does not measure time. A provider deletes a cache that has not
  been used for some time. After a long pause, the check still expects the
  cache reads that earlier calls of the same kind had.
- The check does not count how long the agent has stayed on one model. During
  a stay the conversation grows, and the other model has none of the new part
  in its cache. The check still expects the share of cache reads that earlier
  returns had.
- Switchyard records a call only when Switchyard makes the model call, as the
  server does. A program that makes the calls through `run_stream`, such as
  the Python bindings, records none, so the check has no effect there.

## Route configuration

### Knob reference

Every key a `stage_router` route accepts. The `handoff_notes` and `classifier`
tables are optional. The
[TOML schema](../reference/toml_schema.md#stage_router) has the full table with
required columns.

| Key | Default | Meaning |
|---|---|---|
| `capable_target` | required | Capable tier. |
| `efficient_target` | required | Efficient tier. |
| `picker` | required | `efficient_first` or `capable_first` (experimental). Tier used when the signals are not confident. |
| `pool` | unset | Optional score pool table for routing across two or more ordered targets. Keys below. |
| `pool.targets` | required in the table | Completion target names ordered from `efficient_target` (`0.0`) to `capable_target` (`1.0`). At least two unique targets. |
| `pool.positions` | even spacing | Optional anchor positions in `[0.0, 1.0]`, starting at `0.0`, ending at `1.0`, and strictly increasing with distinct midpoints. |
| `confidence_threshold` | required | Corroboration a decisive pick needs, `0` to `1`. Alias `efficient_first_threshold`. |
| `cache_aware` | `false` | Checks proposed switches against the estimated cost of the agent's next call. Holds and hard overrides take precedence. See [Cache-aware switches](#cache-aware-switches). |
| `max_cache_penalty` | `2.5` | Maximum cold-cache cost multiplier allowed on a switch to a pricier model (used with `cache_aware = true`). For example, `2.5` blocks a switch when losing cache makes the destination call cost more than 2.5× its warm-cache bill at the destination's rates. Switches that cost no more than staying, or whose penalty equals the limit, always go through. Finite number, `1` or greater. See [Choosing a limit](#choosing-a-limit). |
| `capable_first_threshold` | `0.0` | Used only after an outer `composite` classifier selects the capable tier. No effect on a standalone route. |
| `capable_system_prompt` | unset | System prompt prepended for capable requests. |
| `efficient_system_prompt` | unset | System prompt prepended for efficient requests. |
| `recent_turn_window` | `3` | Trailing tool results the signals are computed over. |
| `compaction_override` | `true` | Context compaction forces capable. Set `false` to use the other signals and picker normally. |
| `hold_turns` | `2` | Requests kept on a tier (capable, efficient, or an intermediate pool target) after switching to it; signal-driven capable decisions also start finite holds. `0` disables. |
| `capable_sticky` | `false` | When `true`, pins to capable after switching to it until the session resets. |
| `efficient_sticky` | `true` with `handoff_on`, otherwise `false` | When `true`, pins to efficient after switching to it until the session resets. |
| `handoff_on` | unset | Switch to efficient when `tool` returns exactly `output`. Requires standalone `capable_first` without a pool or judge. Disables cross-tier retries. |
| `tool_semantics.observe` | `[]` | Domain tool names that count as investigation. |
| `tool_semantics.mutate` | `[]` | Domain tool names that count as production. |
| `tool_semantics.plan` | `[]` | Domain tool names that count as planning. |
| `tool_semantics.new` | `[]` | Domain tool names that count as neutral forward activity. |
| `handoff_notes.escalation_note` | required in the table | Note handed to the capable tier when the signals or a hard override escalate. |
| `handoff_notes.deescalation_note` | unset | Note handed to the efficient tier whenever the signals select it, with or without a capable turn before. |
| `handoff_notes.only_on_wrong_signal_escalation` | `true` | When `true`, restricts escalation notes to signal-driven capable decisions. Held turns receive no notes with either setting. |
| `classifier.target` | required in the table | Judge target. Not a routing destination. |
| `classifier.base_threshold` | required for two-target LLM judges | Lowest `p_solve` that still routes efficient. Rejected when `pool.targets` has more than two targets. |
| `classifier.threshold_step` | `0.0` | Added once for uncertain or unmatched verdicts, twice for unsupported. |
| `classifier.fail_open` | `true` | On judge failure, fall open to the picker default instead of failing the request. |
| `classifier.decision` | unset | Use a decision model instead of an LLM judge. Excludes the LLM judge keys below. |
| `classifier.classify_trigger` | `every_request` | Only the default is accepted. The judge runs on every ambiguous turn. |
| `classifier.message_hash_fallback` | `false` | Rejected at load. The judge retains no verdict. |
| `classifier.recent_turn_window` | unset | Trailing messages the judge sees after the opening task. A different unit from the route's `recent_turn_window`, which counts tool results. |
| `classifier.judge_max_images` | unset | Limits images attached to the latest user instruction message. Unset keeps them; `0` omits them from the judge input; a positive limit rejects excess. Earlier messages, tool screenshots, and the answer request are unchanged. |
| `classifier.prompt` | packaged | Replaces the judge prompt. |
| `classifier.response_format_type` | `json_schema` | `json_object` for providers without JSON Schema. |
| `classifier.max_output_tokens` | `4096` | Token budget for the verdict. |
| `classifier.judge_deadline_ms` | unset | Whole-consultation bound in milliseconds on the judge call, response drain included. On expiry the judge counts as failed and `classifier.fail_open` applies. Must be at least `1`. |
| `subagents` | unset | Separate policy for delegated sub-agent work. |

`classifier.response_schema`, `classifier.policy`, and any `classifier.mode`
other than `capability` belong to
[composite](composite_routing.md#custom-llm-classifier) routes and are rejected
here. `classifier.mode = "capability"` is accepted and changes nothing.

### Minimal route

```toml
schema_version = 1

[llm_clients.openrouter]
format = "openai_chat"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"

[targets.capable]
id = "openai/gpt-4o"
llm_client = "openrouter"
# system_prompt = "diagnose before you edit"  # optional

[targets.efficient]
id = "openai/gpt-4o-mini"
llm_client = "openrouter"
# system_prompt = "follow the settled plan"  # optional

[routes.stage]
id = "switchyard/stage"
type = "stage_router"
capable_target = "capable"
efficient_target = "efficient"
picker = "efficient_first"
confidence_threshold = 0.5
recent_turn_window = 3          # optional, defaults to 3
hold_turns = 2                  # optional, defaults to 2
```

Save as `routes.toml` and start the server:

```bash
switchyard-server --config routes.toml --port 4000
```

This is the recommended default: routing on tool signals alone, no classifier.

### Plan and execute

To start with the capable model and keep using the efficient model after a
switch, add this route to the [minimal configuration](#minimal-route):

```toml
[routes.plan_execute]
id = "switchyard/plan-execute"
type = "stage_router"
capable_target = "capable"
efficient_target = "efficient"
picker = "capable_first"
confidence_threshold = 0.0
hold_turns = 0
efficient_sticky = true
capable_system_prompt = "Inspect the task and plan before modifying files."
```

With no tool history, Stage selects capable and adds the planning prompt.
After successful writes, Stage can select efficient; critical failures can keep
capable selected. A switch from capable to efficient starts a hold that keeps
selecting efficient while the session state remains. Later tool errors do not
end it. Only capable requests receive the planning prompt. See
[How it works](#how-it-works) for scoring and hold behavior.

Send requests to `switchyard/plan-execute` with the same
`x-switchyard-session-id` from the first planning request onward. Include the
full conversation, including the plan, tool calls, and results. For the Responses
API, send that history in `input` and omit both `previous_response_id` and
`conversation`. Known continuation IDs bypass Stage even with full input
history. Send `x-switchyard-session-final: true` when the shared session ends to
clear all of its agents' state.

When migrating from the removed `plan_execute` type, use this recipe and replace
`planning_prompt` with `capable_system_prompt`. Stage has no exact equivalent
for the old judged handoff or reasoning-to-text conversion; keep the plan in
ordinary conversation text so the executor receives it.

#### Hand off on a tool result

Add this line to the Plan and execute route to choose the exact handoff point.

```toml
handoff_on = { tool = "validate_plan", output = "READY" }
```

The capable model stays in charge until `validate_plan` returns `READY`.
This condition replaces scoring and overrides. Call the tool alone and
send the assistant call and its result as the last two messages. Stage
checks the full tool name, matching call IDs and exact result text.
An error flag or extra output blocks the switch. Use trusted tool results.

Stage accepts a separate Codex timing header. For Codex `exec_command`,
Stage requires exit code zero and matches the output after the header.
A checkpoint prompt may follow the result on a Codex compaction request.

Use a standalone `capable_first` route without a pool or judge. The efficient
model stays selected for the session by default. Set `efficient_sticky = false`
to use `hold_turns` instead. Provider failures cannot retry on the other tier.

### Optional: more than two targets

Add a `[routes.<name>.pool]` table to route across two or more ordered targets
using the same tool-signal score:

```toml
[routes.stage]
id = "switchyard/stage"
type = "stage_router"
efficient_target = "small"
capable_target = "large"
picker = "efficient_first"
confidence_threshold = 0.5

[routes.stage.pool]
targets = ["small", "medium", "large"]
positions = [0.0, 0.4, 1.0]   # optional; omit for even spacing
```

`pool.targets` must list at least two distinct targets, starting with
`efficient_target` and ending with `capable_target`. When `positions` is
omitted, `[0.0, 1.0]` is split into `N` equal cells of width `1 / N` so every
target has the same clear band width `(1 - confidence_threshold) / N`.
When `positions` is set, Stage places boundaries at the midpoints between
adjacent anchors. Boundary ties resolve to the lower target.

Around each interior boundary `m` between adjacent target anchors `a` and `b`,
the closed ambiguity band is `[m - confidence_threshold * (m - a), m + confidence_threshold * (b - m)]`.
Scores inside any band abstain and go to the optional classifier, then to the
`picker` default. At `confidence_threshold = 1.0`, every score is ambiguous.

Worked example for `positions = [0.0, 0.4, 1.0]` and `confidence_threshold = 0.5`:

| Interval | Midpoint | Ambiguity band | Clear scores route to |
|---|---|---|---|
| `small` (`0.0`) to `medium` (`0.4`) | `0.2` | `[0.1, 0.3]` | `< 0.1` -> `small`; `(0.3, 0.55)` -> `medium` |
| `medium` (`0.4`) to `large` (`1.0`) | `0.7` | `[0.55, 0.85]` | `(0.3, 0.55)` -> `medium`; `> 0.85` -> `large` |

A neutral tool signal scores `0.5`. In an evenly spaced three-target pool, `0.5`
lands on the middle anchor, so neutral turns resolve straight to the middle
target. Reaching the efficient target requires a clearly low score, and the
fallback classifier and `picker` default see fewer turns. Shift `positions` if
you want `0.5` to land inside an ambiguity band instead.

Holds, hard overrides, handoff notes, endpoint system prompts, and the fall-open
picker keep working on the two endpoints. Intermediate targets receive no hold
and no endpoint prompt. Moving to an intermediate target clears active holds;
switching from an intermediate target to an endpoint arms that endpoint's hold.

When `pool.targets` has more than two targets and a `[routes.<name>.classifier]`
table is present, Stage generates an N-choice JSON Schema judge over the pool
targets. Set `classifier.target` and optionally `classifier.prompt`,
`classifier.recent_turn_window`, `classifier.judge_max_images`,
`classifier.max_output_tokens`, `classifier.judge_deadline_ms`, and
`classifier.fail_open`. Binary settings (`base_threshold`, `threshold_step`,
`decision`), `response_format_type = "json_object"`, and custom schema fields
are rejected at load time.

### Optional: custom tool semantics

Extend the built-in coding vocabulary when an agent uses domain-specific tool
names. Mappings are route-scoped, additive, and matched by exact name without
regard to ASCII case:

```toml
[routes.stage.tool_semantics]
observe = ["KB_search", "get_customer_by_phone"]
mutate = ["send_payment_request", "update_inventory"]
plan = ["create_research_plan"]
new = ["start_conversation", "send_message_to_user"]
```

The categories affect existing stage signals:

- `observe` counts as investigation, like the built-in read and search tools.
- `mutate` counts as production, like the built-in write and edit tools.
- `plan` counts as investigation, like the built-in planning tools.
- `new` records forward activity that suppresses false `spinning` and
  `exploring` signals, but does not otherwise favor either tier.
- Unmatched tools remain `unknown`; there is no `unknown` configuration key.

Configuration cannot reclassify a built-in tool. Empty names, duplicate names
across categories, and unknown category keys are rejected when the route is
loaded. Argument-aware wrapper tools, inferred semantics, and learned routing
rules are outside this exact-name configuration.

MCP tools match by their bare tool name or by their full name. Claude Code sends
an MCP tool as `mcp__<server>__<tool>`, and Codex sends it with a separate
`namespace`. For both, `send_payment_request` matches the `send_payment_request`
tool on the `billing` MCP server, and so does
`mcp__billing__send_payment_request`. A server name that contains `__` needs the
full name.

### Optional: handoff notes

Add a `[routes.stage.handoff_notes]` section to append contextual guidance to a
request when tool signals decide its tier. Notes exist only in the forwarded
request; they do not accumulate in the caller's conversation. The escalation
note accompanies a signal-driven capable decision, and the optional de-escalation
note accompanies a signal-driven efficient decision.

```toml
[routes.stage.handoff_notes]
escalation_note = "the previous model was stalling; pick up the diagnosis"
# deescalation_note = "..."          # optional
# only_on_wrong_signal_escalation = true  # default; held turns never receive notes
```

Classifier and picker-default decisions do not add handoff notes.

### Optional: LLM classifier fallback

The block is optional. Without it, an ambiguous turn goes directly to the
`picker` tier.

To judge ambiguous turns with a model call, add the block. The classifier runs
when the scorer has no tool history or produces a score inside the closed
ambiguous band:

```toml
[targets.stage_judge]
id = "openai/gpt-4o-mini"
llm_client = "openrouter"

[routes.stage.classifier]
target = "stage_judge"     # judge-only; never a completion destination
base_threshold = 0.5       # p_solve floor to route efficient; below this → capable
threshold_step = 0.1       # +0.1 for uncertain/unmatched; +0.2 for unsupported
recent_turn_window = 3     # trailing turns added to the opening task
prompt = "Estimate whether the efficient target can complete this request."
response_format_type = "json_object"  # optional; default is "json_schema"
```

`prompt` replaces the packaged capability-classifier prompt. In the default
`json_schema` mode, Switchyard sends the verdict schema through the
structured-output request. Set `response_format_type = "json_object"` for
providers that only support JSON Object mode; Switchyard then adds the schema to
the judge prompt and validates the returned object locally. The verdict schema
and routing thresholds remain unchanged.

The nested stage table in [Composite Routing](composite_routing.md) does not
accept a `classifier` block. Its outer classifier supplies the tier used when
the stage signals are ambiguous.

Give the classifier its own LLM client or quota bucket where possible. Sharing
one provider bucket with the efficient tier adds a request per classified turn
and can cause sustained 429s at scale.

## Observability

When a model serves the request, the response identifies it with this routing
header:

| Header | Content |
|---|---|
| `x-model-router-selected-model` | The model ID that served the response, including any model-call fallback. |

### Decision sources

The router labels each resolved turn with a `decision_source`. `/v1/stats`
counts turns by it under `algorithm_stats.stage_router.routing_decisions`, and
the `stage router override` log line carries it for overrides. With
`cache_aware`, the label is Stage's pick before the
[cache-aware check](#cache-aware-switches), which reports its own decisions:

| Source | When |
|---|---|
| `override` | A repeated failure, critical-error severity, or context-compaction marker forced the capable tier. Structured logs set `override_reason` to `repeated_failure`, `critical_error`, or `compaction`. |
| `capable_hold` | A hold or pin kept this turn on capable. Any switch to capable can start it; signal-driven capable decisions also start finite holds. |
| `awaiting_handoff` | Stage is waiting for the configured tool result on capable. |
| `handoff` | The tool result selected efficient. |
| `efficient_hold` | A configured hold or pin kept this turn on the efficient tier. |
| `pool_hold` | A configured hold kept this turn on an intermediate pool target. Hard overrides still escalate to capable. |
| `dimensions` | The signed score fell outside the ambiguous band and selected a tier. |
| `ambiguous` | The signed score stayed inside the band. This label never reaches `/v1/stats` or the logs: the turn continues to the classifier or the picker default, and that later source is recorded. |
| `llm-classifier` | The signals were ambiguous and the classifier returned a usable verdict. |
| `fall_open` | The signal scorer abstained and the classifier was absent or could not decide, so the picker default was used. |

## When *not* to use stage-router

- **Single-model deployments.** Use a `passthrough` route instead.
- **Probabilistic A/B splits.** Use
  [Random Routing](random_routing.md) (`type = "random"`).
  The stage-router's signals are wasted on a fixed traffic ratio.
- **No tool-result history.** Stage-router needs meaningful tool-call traffic to
  populate its signals. For pure chat-completion workloads, the signal scorer
  abstains; the optional classifier decides, or the request uses the picker
  default when no classifier is configured.

## Related

- [Model Selection](model_selection.md): choose and check the two models before
  tuning the threshold.
- [Mechanics of Libsy](../mechanics_of_libsy.md): the execution model and host responsibilities.
- [TOML Schema](../reference/toml_schema.md#stage_router): the complete
  configuration reference.
- [Tuning](../tuning/index.md): check your current route and compare candidate settings on your workload.
