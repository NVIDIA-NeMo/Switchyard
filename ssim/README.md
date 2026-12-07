# SSIM

Evaluate a router using recorded runs from two models. SSIM calls the judge in
`routing.toml`, then uses the selected model's recorded reward and cost.

Build Switchyard's Python bindings, then run from the repository root:

```bash
uv run python -m ssim eval efficient=baseline_a.json capable=baseline_b.json routing.toml
```

`efficient` and `capable` must match the target keys in your TOML. Add `--route auto`
if the TOML has multiple routes, replacing `auto` with the route's public ID.

Each baseline is a JSON list:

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

Both files need the same unique task IDs and instructions. Costs are in USD.

The default oracle picks the highest reward, then the lowest cost. Use
`--oracle maximum_reward` or `--oracle minimum_cost` to change this. Ties are
reported separately and excluded from accuracy.

The JSON output reports oracle accuracy, reward, recorded cost, model selections,
routing time and errors. Recorded cost excludes judge cost. Comparisons use the
same successfully evaluated tasks. Run `python -m ssim eval --help` for options.

Progress appears on stderr; evaluation results appear as JSON on stdout.

## Tune a decision cutoff

```bash
uv run python -m ssim tune efficient=baseline_a.json capable=baseline_b.json routing.toml \
  --mode threshold \
  --objectives '{"minimize":"mean_recorded_cost_usd","constraints":{"mean_reward":{"min":0.85}}}'
```

This picks the cheapest cutoff that meets the reward target. If reward and cost
tie, it keeps the original cutoff when possible. To maximize reward
under a budget, use `"maximize":"mean_reward"` with a
`"mean_recorded_cost_usd":{"max":0.10}` constraint. Costs exclude judge calls.

Tuning supports decision-model capability routes with two fixed targets and
requires `classify_trigger = "new_session"` to match whole-task baselines. It
collects scores once, searches cutoffs on 80% of tasks, then checks the selected
cutoff on the remaining 20%. Results use `train` and `heldout` split names.
The split uses task IDs and `--seed` (default `0`).
Use independent tasks; related tasks with different IDs are not grouped.

The summary shows the cutoff, reward, cost and target checks for each split.
Add `--json` for the full report. It leaves the TOML unchanged. Exit code `0`
means the candidate met the targets on both sets. Exit code `1` means no cutoff met the training
targets (`infeasible`), the held-out targets were missed (`heldout_target_miss`),
or a task failed (`incomplete`). Repeated tuning against the same held-out set
makes it part of training; use fresh held-out tasks for the final check.


## Tune the prompt and cutoff

Install the optional dependencies with `uv sync --group ssim-prompt`, then run:

```bash
uv run --group ssim-prompt python -m ssim tune efficient=baseline_a.json capable=baseline_b.json routing.toml \
  --optimize-prompt --reflection-model "<provider/model>" \
  --max-metric-calls 1000 --output-dir ./tuning-result \
  --objectives '{"minimize":"mean_recorded_cost_usd","constraints":{"mean_reward":{"min":0.85}}}'
```

Use a LiteLLM model ID and its provider's environment credentials for reflection.
The decision model still comes from `routing.toml`. Set explicit
`decision.instructions`; prompt tuning supports two decision choices.

GEPA rewrites the instructions using training tasks. Validation selects the prompt
with the lowest BCE, then fits its cutoff against your reward and cost targets.
The split is roughly 64% training, 16% validation and 20% held-out by distinct task
input. Identical inputs stay in one split; at least three distinct inputs are required.
Exact oracle ties are excluded from BCE but kept in reward and cost metrics. Held-out tasks only
check the frozen prompt and cutoff. Lower BCE does not guarantee feasible targets.

The new output directory contains `prompt.txt` and `result.json`. Apply the prompt
and cutoff together at the setting paths in the result. The source TOML stays
unchanged. The budget counts GEPA task evaluations, including cached evaluations;
final calibration and held-out calls are outside that budget. Reported costs
exclude decision and reflection calls. `--reflection-timeout` defaults to 300 seconds,
with up to two retries for transient provider errors. Unrecovered errors or empty
rewrites return `incomplete` and save the best fully evaluated prompt, if available.
An interrupted run skips the remaining cutoff and held-out steps.

For prompt optimization alone, use `--mode prompt` instead of `--optimize-prompt`
and omit `--objectives`. This selects the prompt by validation BCE and saves it.
It skips cutoff tuning and held-out evaluation; the configured cutoff is unchanged.
