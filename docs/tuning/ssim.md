# Evaluate and tune routing with Switchyard Sim

> **Start here.** To find out whether routing can reduce cost while preserving
> task quality, collect comparable, scored outcomes for both models. Then
> evaluate configurations, tune on development data, and validate a frozen
> candidate on held-out tasks.

SSIM evaluates routing configurations using recorded task outcomes from two models.
It calls the configured judge for each task, then scores the selected model using
its recorded reward and cost. This lets you compare routes and tune decision-model
prompts or cutoffs without rerunning the agent benchmark.

SSIM currently evaluates one routing choice per task. It does not replay a
trajectory or measure how a new routing policy changes later steps in a run.

## Set up

SSIM runs from a Switchyard repository checkout. Install the
[build prerequisites](../../INSTALLATION.md#requirements), then run:

```bash
git clone https://github.com/NVIDIA-NeMo/Switchyard.git
cd Switchyard
uv sync
```

Run the commands below from the repository root. You need two baseline JSON files,
a routing TOML, and credentials for the judge endpoint. Prompt optimization also
requires a reflection model that proposes revised instructions.

## Prepare paired baselines

Run the same evaluation tasks with each candidate model configuration, then export
each task's input, reward and cost into the format below. Keep agent settings,
tools, environment and evaluator comparable across runs. Confirm that each
baseline matches the model configuration named in the routing TOML.

Each file is a JSON list of records from one model. For example, `baseline_a.json`:

```json
[
  {
    "task_id": "task-1",
    "task_instruction": "Fix the failing parser test.",
    "observed_reward": 1,
    "observed_cost": 0.12
  }
]
```

| Field | Requirement |
| --- | --- |
| `task_id` | Non-empty string, unique within each file. |
| `task_instruction` | The task text supplied to the router. |
| `observed_reward` | Finite numeric reward; higher is better. Use `0` and `1` for pass/fail results. |
| `observed_cost` | Finite, non-negative task cost in USD. |

`baseline_b.json` uses the same format with the second model's measured outcomes.
Both files must contain the same task IDs and identical instructions for each ID.
Their record order may differ. Use the same reward definition and cost accounting
for both models. The single record above illustrates the format; tuning requires
multiple tasks.

## Configure the route

Use a [routing TOML](../reference/toml_schema.md) with two targets matching the
baseline names. The following decision-model configuration supports evaluation
and both tuning modes. Replace the endpoint and model IDs with your deployment's
values, and set `DECISION_API_KEY` in your environment.

```toml
schema_version = 1

[llm_clients.models]
format = "openai_chat"
base_url = "https://models.example.com/v1"

[targets.efficient]
id = "<efficient-model-id>"
llm_client = "models"

[targets.capable]
id = "<capable-model-id>"
llm_client = "models"

[decision_clients.judge]
format = "openai_decisions"
endpoint = "https://decisions.example.com/v1/decisions"
api_key_env = "DECISION_API_KEY"
timeout_ms = 60000

[decision_targets.judge]
id = "<decision-model-id>"
decision_client = "judge"

[routes.classifier]
id = "auto"
type = "llm_classifier"
classifier_target = "judge"
weak_target = "efficient"
strong_target = "capable"
classify_trigger = "new_session"
fail_open = false

[routes.classifier.decision]
cutoff = 0.5
instructions = "Choose capable when it is needed to solve the task; otherwise choose efficient."
```

Save this as `routing.toml`. SSIM calls the judge; it uses recorded outcomes for the
`efficient` and `capable` targets. The example instructions and cutoff are starting
values, not calibrated settings. With the default choices, the router selects
`capable` when its probability is strictly greater than the cutoff.

The names before `=` in the commands below must match the TOML target keys.
If the TOML contains several routes, add `--route auto`, using the intended
route's public `id`.

Tuning requires a decision-model capability route with two fixed targets and
`classify_trigger = "new_session"`. It excludes LLM-as-judge tuning, eligibility or
infrastructure overrides, and target input rewrites. Evaluation also supports
LLM-judge classifiers, but rejects generated answers and rewritten task inputs
because the recorded outcomes cannot score those changes.

## Evaluate a configuration

```bash
uv run python -m ssim eval \
  efficient=baseline_a.json capable=baseline_b.json routing.toml \
  > evaluation.json
```

Progress goes to stderr; the JSON report goes to stdout. The default
`reward_then_cost` oracle prefers the highest observed reward, then the lowest
cost. Change it with `--oracle maximum_reward` or `--oracle minimum_cost`.

The report includes:

- `oracle_accuracy`: agreement with the selected oracle, excluding tied tasks.
- `routed` and `baselines`: mean reward and recorded cost on the same successfully evaluated tasks.
- `selection_counts`: how often each model was chosen.
- `counts`, `routing_seconds` and `results`: coverage, ties, errors, routing time and per-task outcomes.

Oracle agreement and task success are different metrics. Check reward, cost and
evaluation coverage alongside accuracy. Recorded cost excludes judge calls;
`routing_cost_usd` is currently unknown. Judge failures and fallback decisions are
reported as errors rather than scored as successful routing choices.

To measure net deployment savings, add recurring judge cost to recorded task cost.
Reflection calls are a separate tuning expense.

## Tune a decision cutoff

Set the quality floor from the capable model's measured baseline. For binary
rewards, if its accuracy is 96% and you accept one percentage point of loss, use a
minimum mean reward of `0.95`.

```bash
uv run python -m ssim tune decision \
  efficient=baseline_a.json capable=baseline_b.json routing.toml \
  --mode threshold \
  --objectives '{"minimize":"mean_recorded_cost_usd","constraints":{"mean_reward":{"min":0.95}}}'
```

This selects the cutoff with the lowest recorded task cost that meets the mean
reward target. To maximize reward under a cost limit, use
`{"maximize":"mean_reward","constraints":{"mean_recorded_cost_usd":{"max":0.10}}}`.
Constraints are optional; specify one objective.

SSIM collects decision probabilities once, searches cutoff boundaries on 80% of
tasks, and evaluates the selected cutoff on the remaining 20%. The split is
reproducible with `--seed` (default `0`). Equal reward and cost favor the original
cutoff. A held-out target miss retains the cutoff selected on training tasks.

Threshold-only splitting uses task IDs. Supply independent tasks: related records
with different IDs are not grouped in this mode.

## Optimize a decision prompt

For a held-out check against reward and cost targets, use the
[combined workflow](#optimize-the-prompt-and-cutoff-together). Prompt-only
optimization below selects an intermediate prompt using a validation score.

Install the optional dependencies, then run prompt optimization alone:

```bash
uv sync --group ssim-prompt
uv run --group ssim-prompt python -m ssim tune decision \
  efficient=baseline_a.json capable=baseline_b.json routing.toml \
  --mode prompt --reflection-model "<provider/model>" \
  --max-metric-calls 1000 --output-dir ./prompt-result
```

Use a LiteLLM model ID and its provider's environment credentials for
`--reflection-model`. The judge remains the decision model in `routing.toml`.
Prompt tuning requires explicit `decision.instructions` and two decision choices.
It changes the instructions while keeping choices, targets and model settings fixed.

GEPA proposes rewrites using training feedback from the reward-then-cost oracle.
Validation selects the prompt with the lowest binary cross-entropy (BCE), which
measures how well the decision probabilities match the oracle labels. Lower is
better; equal BCE retains the original prompt.

Prompt tuning splits distinct task inputs roughly 64%/16%/20% into training,
validation and held-out groups. Identical input text stays in one split. At least
three distinct inputs are required, with a non-tied oracle task in both training
and validation. Exact oracle ties are excluded from BCE. Related tasks with
different text still need to be separated when preparing the dataset.

Prompt-only mode saves the selected prompt without changing the cutoff or
evaluating held-out tasks. It does not accept reward/cost objectives.

### Optimize the prompt and cutoff together

Use `--optimize-prompt` with an objective to follow prompt selection with cutoff tuning:

```bash
uv run --group ssim-prompt python -m ssim tune decision \
  efficient=baseline_a.json capable=baseline_b.json routing.toml \
  --optimize-prompt --reflection-model "<provider/model>" \
  --max-metric-calls 1000 --output-dir ./tuning-result \
  --objectives '{"minimize":"mean_recorded_cost_usd","constraints":{"mean_reward":{"min":0.95}}}'
```

SSIM reuses the selected prompt's validation probabilities to fit the cutoff.
If validation targets are feasible, it evaluates the frozen prompt and cutoff on
held-out tasks. Ties remain in reward and cost metrics. Lower BCE does not
guarantee that a cutoff can meet the requested targets.

### Timeouts and evaluation budget

`--timeout` limits each routing decision to 60 seconds by default; the decision
client's TOML timeout also applies. `--reflection-timeout` defaults to 300 seconds
per attempt, with up to two retries for transient provider errors.

`--max-metric-calls` counts GEPA task evaluations, including cached evaluations.
It must cover the initial labeled validation set. Final cutoff calibration and
held-out calls are outside this budget. Reported costs exclude both judge and
reflection calls.

## Tune composite routing

Tune the capable-first and efficient-first profiles using the
[stage tuning guide](../routing_algorithms/stage_router_routing.md#tuning-confidence_threshold)
and [per-profile settings](../routing_algorithms/composite_routing.md#independent-stage-profiles).
SSIM can then tune the decision prompt that chooses between them.

Use the [prompt-optimization workflow](#optimize-a-decision-prompt) above, with these changes:

- Prepare paired baselines from **complete runs of each profile**, including their prompts and later model handoffs. Record final reward and total cost.
- Use a standalone decision-model classifier with the composite classifier's decision settings. Map the `efficient` baseline to efficient-first and `capable` to capable-first.
- Describe the choice between profiles in the decision instructions. Keep both profiles fixed while tuning.
- Copy the selected instructions back to the composite route's `classifier.decision` table. If you also tune the cutoff, copy that value.

SSIM scores the opening profile choice using recorded outcomes. Changes to either
profile require new baseline runs; profile changes on later user turns are outside
this evaluation.

## Interpret and apply tuning results

Tuning prints a compact summary of the selected prompt or cutoff and available
metrics. Add `--json` for the full report. Prompt workflows require a new output
directory and write `prompt.txt` and `result.json`.

| Status | Meaning |
| --- | --- |
| `selected` | Prompt-only: selected by validation BCE. With objectives: targets met on both selection and held-out tasks. |
| `infeasible` | No cutoff met the targets on the selection split; held-out evaluation was skipped. |
| `heldout_target_miss` | The frozen candidate missed a held-out target; the selected cutoff is retained. |
| `incomplete` | A model call failed or a rewrite was invalid. Any best fully evaluated prompt is saved, and remaining steps are skipped. |

Exit code `0` indicates `selected`; `1` indicates another result status. Invalid
arguments or input data return `2`.

The source TOML is unchanged. Apply results using the paths in the full report:

- Threshold-only: use `--json` and copy `selected_cutoff` to the TOML path in `setting_path`.
- Prompt-only: copy the contents of `prompt.txt` to the TOML path in `prompt.setting_path` from `result.json`, then validate task reward and cost on held-out tasks.
- Combined: apply both the instructions and selected cutoff using the paths in `result.json`.

Keep the existing deployment after a `heldout_target_miss`. A saved prompt from an
`incomplete` run is a recovery artifact, not a completed evaluation. Prompt reports
also record split task IDs and hashes of the inputs and selected prompt.

Use fresh held-out tasks for a final comparison. Repeatedly adjusting a prompt or
objective against the same held-out results turns those tasks into development data.

## Tune Stage's cache-penalty limit

```bash
python -m ssim tune cache-penalty CONFIG.json > results.json
```

Stage's cache-aware check stops a move to another model when the move costs
more than staying and its cache penalty is above the limit,
`max_cache_penalty`. This command replays recorded Stage sessions, once with
the check off and once at each limit in the config. For each limit it reports
the estimated cost and the number of moves that the check stopped. The command
calls no model and runs without Switchyard's Python bindings.

SSIM does not record sessions. Run your tasks with `cache_aware = false` and
build the `histories` file from your own logs, with one session on each line.
The selected histories must include a complete session with a switch between
the two models. Both calls must record usage. At that switch, the ratio of the
capable model's input tokens to the efficient model's must be between 0.3 and
1.5, inclusive. The replay uses these switches to estimate relative prompt sizes.

Save this example as one line in `histories.jsonl`:

```json
{"label":"check-off","session":"s1","complete":true,"calls":[{"t":0,"target":"capable","conf":0.6,"model":"large","usage":{"input":20000,"cached":0,"written":0,"output":500}},{"t":30,"target":"efficient","conf":0.7,"model":"small","usage":{"input":18000,"cached":0,"written":0,"output":350}}]}
```

`complete` is `true` when the line has every call of the session. The command
skips a session whose `complete` is `false`. `t` is the call's start time in
seconds. `target` is Stage's pick for the call, `capable` or `efficient`, and
`conf` is Stage's confidence in that pick. `model` is the model that served the
call. `usage` has the prompt tokens (`input`), the parts read from the cache
(`cached`) and written to it (`written`), and the reply tokens (`output`).

The config must have exactly the keys in this example:

```json
{
  "histories": "histories.jsonl",
  "label_prefix": "",
  "models": {"capable": "large", "efficient": "small"},
  "prices": {
    "large": {"input": 10, "output": 10, "cache_read": 0, "cache_write": 10},
    "small": {"input": 1, "output": 1, "cache_read": 0, "cache_write": 1}
  },
  "limits": [1.2, 1.25],
  "drop": 0,
  "rescue": 0
}
```

The command uses the sessions whose label starts with `label_prefix`. `prices`
are in USD per million tokens. `drop` and `rescue` are your assumptions about
what Stage picks after the check stops a move to the capable model. The
recording cannot show those picks. Each is a probability, and the replay uses
it on each later call where the recorded pick is the capable model again. With
probability `rescue` the move goes through. With probability `drop` the
efficient model serves the calls that follow. It serves them until the next
recorded pick of the efficient model, or until the prompt shrinks to less than
half, which the replay treats as a context compaction. In every other case the
check runs again. Start with `0` for both.

The report has one entry in `arms` for `off` and one for each limit:

- `cost_per_session` is the estimated mean cost of a session in USD.
- `calls_changed` counts the calls whose serving model differs from the
  recording. `sessions_changed` counts the sessions that have such a call.
- `blocked_to_capable` and `blocked_to_efficient` count the moves to each
  model that the check stopped.

The replay has its own Python version of the check, and a live Stage server can
decide differently. Unlike Stage, the replay uses the recorded prompt tokens,
prices every cache write at the `cache_write` rate, and treats all calls of a
session as one agent. It produces no new model replies, so it does not estimate
task success. Test the limits that you pick in live runs, as in
[Choosing a limit](../routing_algorithms/stage_router_routing.md#choosing-a-limit).
