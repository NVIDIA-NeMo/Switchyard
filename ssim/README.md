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
