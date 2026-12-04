# Benchmarks

[DeepSWE v1.1](#deepswe-v11) · [SWE-Atlas-QnA](#swe-atlas-qna) · [Earlier benchmarks](#earlier-benchmarks) · [Run a benchmark](#run-a-benchmark)

## DeepSWE v1.1

### GPT-6 Astra and GPT-6 Luna

Codex CLI 0.158.0 ran each of the 113 coding tasks at max reasoning effort.
Accuracy counts three attempts per task, including execution errors.
Savings compare estimated model costs with Astra alone and exclude benchmark
grading and infrastructure.

![DeepSWE accuracy versus cost savings relative to Astra only, from higher savings on the left to zero on the right.](assets/deepswe-astra-luna-cost-accuracy.svg)

| Strategy | Tasks solved across 3 runs | Accuracy | Cost Savings vs. Astra Only |
| --- | ---: | ---: | ---: |
| Luna only | 212/339 | 62.54% | 96.4% |
| [Plan/Execute via Stage](../benchmark/DEEPSWE_V11_QUALIFICATION.md#astra-planner-and-luna-executor) | 235/339 | 69.32% | 82.1% |
| [Composite](routing_algorithms/composite_routing.md) | 245/339 | 72.27% | 28.7% |
| Stage | 247/339 | 72.86% | 22.6% |
| Astra only | 245/339 | 72.27% | 0% |

Stage started on Luna and could switch to Astra after tool errors or when
Codex compacted context. [Plan/Execute via Stage](routing_algorithms/stage_router_routing.md#plan-and-execute)
used Astra to plan and Luna to execute.

Composite and Astra alone each solved 245 of 339 attempts. Across the 338
attempts with matched usage, Composite cost an estimated $5.45 per attempt
versus $7.65 for Astra alone, including selector calls and cache writes.

Luna Decisions selected a profile once per session. It chose Plan/Execute when
the score for that profile exceeded 0.89 and Stage otherwise. The result combines
the original Stage outcomes with OpenRouter reruns of all 111 attempts assigned
to Plan/Execute.

### Open models on OpenRouter

DeepSeek V4.1 Flash 1017 was the efficient model and Kimi K3.1 Pro was the
capable model. Both used high reasoning effort. Composite used Luna Decisions
to choose between starting on DeepSeek with Stage and having Kimi plan before
handing execution to DeepSeek.

![DeepSWE accuracy versus estimated OpenRouter cost per 113-task run for DeepSeek, Kimi, Composite, and Stage.](assets/deepswe-open-model-cost-accuracy.svg)

| Strategy | Full runs | Accuracy | Estimated cost per run |
| --- | ---: | ---: | ---: |
| DeepSeek only | 3 | 68% | ≈$11 |
| Composite | 3 | 74.5% | ≈$75 |
| Stage | 1 | 72.5% | ≈$88 |
| Kimi only | 3 | 77% | ≈$110 |

Composite scored 76%, 72.5%, and 75% across its three runs. On average, it
cost about $35 less per run than Kimi alone and scored 2.5 percentage points
lower. Costs use prices from the evaluation. The DeepSeek-only estimate ranged
from $6.50 to $22 depending on provider and pricing date.

<a id="swe-atlas"></a>

## SWE-Atlas-QnA

**GPT-6 Astra and GPT-6 Luna · Artificial Analysis (AA) variant · 124 tasks per run**

These runs used Codex CLI 0.158.0 at max reasoning effort, with three runs
per configuration. Stage started on Astra and solved 218 of 372 task
attempts. The 18 execution errors count as failures.

![SWE-Atlas-QnA accuracy versus cost savings relative to Astra only, from higher savings on the left to zero on the right.](assets/swe-atlas-astra-luna-cost-accuracy.svg)

| Strategy | Solved / attempts | Accuracy | Cost Savings vs. Astra Only |
| --- | ---: | ---: | ---: |
| Luna only | 131/372 | 35.22% | 98.4% |
| Plan/Execute via Stage | 177/372 | 47.58% | 73.8% |
| Composite (offline replay) | 217/372 | 58.33% | 11.4% |
| Stage | 218/372 | 58.60% | 9.2% |
| Astra only | 223/372 | 59.95% | 0% |

The Composite replay applied the 0.89 cutoff to each task and used the
recorded outcomes of the selected profile, Stage or Plan/Execute. Estimated
solver cost averaged $4.14 per attempt versus $4.67 for Astra alone.
The replay estimate excludes selector calls.

## Earlier benchmarks

### DeepSWE v1.1 with Astra at medium effort

With both Astra and Luna at medium reasoning effort, Composite solved 74, 62,
and 78 of 113 tasks across three runs (214/339, 63.13%). Its mean estimated
cost was $277 per run, excluding selector calls.

With Astra at medium and Luna at max, Composite solved 240/339 attempts
(70.80%) at an estimated $269.99 per run. Astra alone solved 243/339 (71.68%)
at $362.19. Both estimates use recorded token usage and have gaps in coverage.
[Evaluation settings and cost coverage](../benchmark/DEEPSWE_V11_COMPOSITE_REPORT.md).

### Terminal-Bench 2.1

**Claude Opus 4.8 and GLM 5.2**

![Terminal-Bench 2.1 task completion versus cost.](assets/switchyard-cost-accuracy.svg)

| Strategy | Tasks solved | Cost per run | Config |
| --- | ---: | ---: | --- |
| LLM classifier | 79.40% | $109.04 | |
| Stage | 79.03% | $109.81 | |
| Escalation | 79.80% | $122.63 | [TOML](../benchmark/routing-profiles/tb21-escalation-opus-glm-deepseek.toml) |
| Jev (replay) | 82.02% | ≈$92.12 | [TOML](../benchmark/routing-profiles/tb21-jev-opus-glm.toml) |
| Opus 4.8 only | 77.15% | $148.83 | |
| GLM 5.2 only | 74.16% | $71.31 | |

### DeepSWE

**v1.1 · 113 tasks · Codex CLI · GPT-5.6 Luna + Sol**

![DeepSWE task completion versus cost.](assets/deepswe-cost-accuracy.svg)

| Strategy | Tasks solved | Cost per run | Config |
| --- | ---: | ---: | --- |
| Plan/Execute (standalone, removed) | 60.8% | $180.51 | [Historical config](../benchmark/DEEPSWE_V11_QUALIFICATION.md#historical-planexecute-configuration) |
| Advisor | 57.5% | $208.00 | [TOML](../benchmark/routing-profiles/deepswe-v11-advisor-gate-luna-sol.toml) |
| Stage | 61.36% | $466.28 | [TOML](../benchmark/routing-profiles/deepswe-v11-stage-router-luna-sol.toml) |
| Sol only | 62.8% | $720.95 | — |
| Luna only | 52.2% | ≈$49 | — |

Luna: one run; others: three-run means. [Evaluation settings](../benchmark/DEEPSWE_V11_QUALIFICATION.md).

The Plan/Execute result used the removed standalone implementation. Its archived
config requires an older Switchyard version. The [GPT-6 results above](#deepswe-v11)
use the current Plan/Execute configuration for Stage.

## Run a benchmark

The linked OpenRouter configs use `OPENROUTER_API_KEY`.

- **Terminal-Bench 2.1:** [Setup](../benchmark/README.md#one-time-setup) · [Run](../benchmark/README.md#run-with-switchyard-routing)
- **DeepSWE:** [Run Codex through Switchyard locally](../benchmark/README.md#deepswe-v11)
