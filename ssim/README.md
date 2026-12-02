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

Progress appears on stderr; stdout contains the JSON report. Try the
[10-task DeepSWE sample](examples/deepswe-10/README.md) with recorded Astra/Luna outcomes.
