# Routing evaluation protocol

Compare a routing strategy with running a single model on the same tasks. The unit of
comparison is a task, not a model call. The calculator takes scored outcomes as input.
It does not require a particular benchmark service or inference provider.

## Freeze the comparison

Before collecting results, record the exact task IDs in each benchmark, named arms
(`model` or `strategy`), integer repeat IDs, scoring rule, and USD pricing basis.
Identify the task version, model or strategy settings, grader, and price snapshot in
the experiment record. Use unambiguous IDs in the setup. Choose a reference arm for
paired comparisons and, optionally, two model arms for random mixes. Keep everything
except the arms under comparison fixed.

This calculator uses a balanced comparison. Every arm must cover every declared
benchmark/task/repeat. One attempt per task per arm is enough for a paired comparison.
Its standard error measures variation across tasks. With one repeat, the report has
no best-of-multiple-attempts or cross-fit points, and cross-fit headroom is `null`.
Use at least two independent repeats for held-out estimates. Repeat IDs align across arms.
The setup is a separate input so the
calculator can detect even a task that *every* arm omitted.

## Account for every attempt

Each JSON Lines row identifies `benchmark`, `task_id`, `arm`, `kind`, and `run` (the
repeat ID). Supply `score` in [0, 1] and `cost_usd` as nonnegative USD or `null`.
`status` defaults to `scored`. A completed error or timeout is `failed` and must have
score zero. Its incurred cost still counts. A missing row means the outcome is unknown:
do not add a zero, drop the task, or publish a comparison. Duplicate or unexpected rows
also invalidate the input. Freeze any retry policy in advance; report one final
outcome per attempt and include the costs of its retries.

Include every call the arm makes under the declared price basis, including routing
overhead. Known zero and unknown cost are different. The optional `cost_by_model` maps
serving model IDs to USD amounts. A strategy spend breakdown is reported only when
every trial's total is known and its parts account for the total. An unknown cost does
not remove an attempt from the score comparison.

## Calculate the comparison

| Quantity | Calculation and interpretation |
| --- | --- |
| Mean score and cost | Average repeats within each task, then tasks within each benchmark. The `all` panel weights benchmarks equally. Any unknown contributing cost makes the mean cost unknown. |
| Paired difference | Subtract the reference's mean score from the other arm's mean on each task, then average the differences. A difference of 0.25 is 25 percentage points. Cost ratio is the arm's mean cost divided by the reference's, when both are known and the reference cost is positive. |
| Standard error | Divide the sample standard deviation of the task values (task differences for paired comparisons) by the square root of the task count. A one-task panel cannot estimate SE. Pooled SE is the root sum of squared benchmark SEs divided by the benchmark count, assuming independent benchmarks. |
| `pass@j` | For one model, average the best score over every subset of `j` of its `k` repeats. Charge `j` times the mean attempt cost. This estimates best-of-`j` with a grader, not the score of one call. |
| Random mix | Choose between the declared frontier and efficient models independently of task, with frontier shares 30%, 50%, or 70%. Score and cost are the corresponding weighted means. |
| No-choice frontier | Form the rising upper concave hull of the known-cost model and best-of-`j` points. Interpolation represents random choices independent of the task. Compare a router at the same cost. |
| Look-ahead oracle | Choose the model with the highest mean task score on a subset and grade it on that same subset. Report subset sizes 1 and `k`. This is an optimistic estimate, not a deployable router. |
| Cross-fit oracle | Hold out one repeat. Pick a model using `j` other repeats, then score and price only its held-out attempt. Average over all holdouts and subsets for `j` from 1 to `k−1`. Both oracles break score ties by lower known cost, then model name. |
| Routing headroom | Subtract the best single model's benchmark (or pooled) score from the oracle score. Report look-ahead for 1 and `k`, and cross-fit for `k−1` prior repeats. These sample estimates do not guarantee an achievable gain. |

## Run a matched comparison offline

From the repository root, run this synthetic example. Both arms attempt the same four
tasks once. The input includes request costs for the run, but no per-attempt prices.

```sh
python -m benchmark.eval_protocol report \
  --setup tests/fixtures/eval_protocol/matched/setup.json \
  --trials tests/fixtures/eval_protocol/matched/trials.jsonl \
  --request-costs tests/fixtures/eval_protocol/matched/request-costs.json \
  --out report.json
```

Both arms solve **2/4**. In `paired`, handoff has **1 task win, 1 loss, and 2 ties**
against baseline, for a score difference of zero. With repeats, each task is counted
once using the difference between the arms' mean scores. The `all` row counts all
benchmark/task pairs; its score difference still weights benchmarks equally.

In `request_costs`, baseline records **$3.00 from 6 priced requests, 2 missing**;
handoff records **$3.50 from 9 priced requests, 1 missing**. These are subtotals,
not total costs: `cost_ratio` stays `null`. Use one optional summary per benchmark
and arm, on the same price basis as the trials. It does not supply per-attempt
prices. An empty `request_costs` list means no summaries were supplied. If no requests
were priced, use `observed_usd: null`; use zero for an observed zero charge.

## Check the two-repeat example by hand

From the repository root:

```sh
python -m benchmark.eval_protocol report \
  --setup tests/fixtures/eval_protocol/setup.json \
  --trials tests/fixtures/eval_protocol/trials.jsonl --out report.json
```

The fixture declares two tasks, three arms, and two repeats: **12 attempts**.
Model A solves red twice and misses blue twice: score 0.50 at $1 per task. B does the
reverse: 0.50 at $3. The router scores `(1, 1)` on red and `(1, 0)` on blue, so its
score is `(1 + 0.5) / 2 = 0.75`. It costs `(1 + 1 + 3 + 3) / 4 = $2` per task,
split into $0.50 for A and $1.50 for B. Against A the task deltas are 0 and 0.50:
the mean gain and paired SE are both 0.25. A 50/50 random mix also costs $2 but scores
0.50. Both oracles pick A for red and B for blue, score 1, and have headroom 0.50.

If the router's successful blue attempt fails, its score falls to 0.50. If that row
is absent instead, no report is produced. If only its price is unknown, the original
0.75 score stands, but the router has neither a known mean cost nor a spend breakdown.
