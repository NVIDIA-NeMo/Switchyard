# SSIM evaluation

Evaluate a task classifier against two recorded baselines. The router calls its
configured judge and scores the selected model's recorded outcome.

Build the Switchyard Python bindings from this checkout. From the repository root:

```bash
uv run python -m ssim eval efficient=baseline_a.json capable=baseline_b.json routing.toml
# Or add the repository's ssim directory to PATH and run:
ssim eval efficient=baseline_a.json capable=baseline_b.json routing.toml --route auto
```

Each JSON file contains a list of records:

```json
[
  {"task_id": "task-1", "task_instruction": "Fix the failing parser test.", "observed_reward": 1, "observed_cost": 0.12}
]
```

Both files must contain the same unique task IDs and instructions. Rewards are
finite numbers, with higher values preferred. Costs are non-negative USD values.
Map baseline names to the completion target keys in the TOML. Use `--route` with
the route's public ID when the file defines multiple routes.

`--oracle reward_then_cost` maximizes reward, then minimizes cost. Other choices
are `maximum_reward` and `minimum_cost`. Equal choices remain ties and are excluded
from accuracy; the report includes their count and the accuracy denominator.

The JSON report includes task decisions, oracle accuracy, reward, recorded cost,
selection counts, routing duration and errors. Baseline comparisons use the same
successfully scored tasks. A partial evaluation returns exit status 1. Invalid
inputs return 2. `--timeout` bounds each decision in seconds (default: 60).

Recorded cost excludes classifier cost, which remains unknown in this report.
Accuracy measures oracle agreement, not task success. Rewritten completion inputs
cannot be scored from these records and produce errors. Each task has a fresh
session; tasks execute sequentially through the native LLM classifier route.

SSIM runs from the repository and is excluded from the Switchyard wheel. Dataset
loading and pairing are separate from evaluation so future adapters can produce
the same task records. Tuning and trajectory ingestion are separate work.
