# [Roadmap] Switchyard v0.5.0 (December 2026)

**Target release:** December 21, 2026<br>
**Status:** Planned<br>
**Last updated:** December 4, 2026

Switchyard v0.5.0 is focused on helping gateway teams test routing choices on their own workloads and understand what those choices cost.

> [!NOTE]
> This roadmap reflects our current plans and is intended to be directional, not a firm commitment. Scope and timing may change.

## Switchyard Sim

We plan to introduce a way to replay and score a decision model's opening choice for task routing and Composite.

- Publish worked DeepSWE recipes for both routing approaches.
- Use complete runs of each starting strategy for Composite, including later model handoffs.
- Tune copies of the default decision prompts on training tasks, select a version on validation tasks, then freeze it.
- Compare cost and task success with the defaults on the same held-out test tasks, keeping the decision model and routing settings fixed.

The initial scope focuses on evaluating the opening choice using recorded runs.

## Cache-aware routing

Add an optional cache weight to Stage routing to account for the input cost of switching models.

- Use total and cached input tokens from recent turns for each model in a session.
- Estimate the next turn's input cost for staying on the current model versus switching.
- When either model can handle the turn and staying is cheaper, lower the switch score based on the relative savings and configured weight.
- Compare routing with the option on and off, reporting switching behavior, actual session cost, and task success under matched settings.

With missing cache data or a zero weight, Stage will keep its usual choice.

## Cost API and introspection

We plan to make model-call costs and session behavior easier to inspect.

- Report token usage and spend for each turn by session ID and model, including total input tokens and cache reads.
- Include cache charges and distinguish provider-reported charges from estimates based on token prices.
- Distinguish a reported zero from an unavailable cache count.
- Report tool calls, intermediate request and response states, turn count, and latency.
- Report health and task complexity or scope, and summarize observed metrics by task phase.

Predictive cost modeling is a lower-priority goal.

## Multi-model routing

Extend Stage and Classification routing to support more than two model targets.

- Finalize support for routing across multiple targets, such as efficient, balanced, and capable tiers.
- Preserve existing two-model behavior.
- Add a routing-overview example showing how to configure a decision model or LLM judge to choose among multiple models at task start.

Custom classifiers and direct decision services can already choose among three or more models at task start in v0.4.0. This work expands the built-in routing support.

## Amazon Bedrock Converse support

Add Converse support to Switchyard's translation library.

- Support Amazon Bedrock Runtime API version 2023-09-30.
- Validate translation behavior in a Bedrock Converse test environment.

This work is intended to let integrators use the common multi-turn message interface provided by Converse with supported foundation models.

## Documentation and evaluations

We plan to improve access to documentation and the consistency of routing evaluations.

- Move the documentation to Fern.
- Consolidate routing evaluations and cost-versus-task-success comparisons in a shared evaluation system.

## Initial vision-language routing

An initial vision-language model routing implementation is a lower-priority goal for v0.5.0, subject to capacity. It is not part of the core release scope.

## Feedback

We would particularly value feedback from gateway developers, agent-platform teams, and other Switchyard integrators:

- Which routing choices would you want to test on your own workloads?
- What cost and cache information would help you configure routing?
- Which multi-model configurations or Bedrock Converse workloads should we cover in examples and evaluations?

Please open an issue or feature request in the [Switchyard repository](https://github.com/NVIDIA-NeMo/Switchyard).
