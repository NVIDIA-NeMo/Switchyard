# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Redirect the former GitHub Pages guides to the stable Fern site."""

from pathlib import Path

# Keep historical URLs even when a Markdown file moves or leaves the sidebar.
REDIRECTS = {
    "": "home",
    "architecture": "integrate-switchyard/mechanics-of-libsy",
    "benchmarks": "evaluate-and-tune/benchmarks",
    "cli_reference": "reference/demo-server/cli",
    "core_concepts": "integrate-switchyard/mechanics-of-libsy",
    "getting_started": "get-started/getting-started",
    "guides/agent_launchers": "local-demo/local-agents/claude-code-and-codex",
    "integrations/nemo_relay": "integrate-switchyard/gateways/nemo-relay",
    "integrations/oh_my_pi": "local-demo/local-agents/oh-my-pi",
    "integrations/pi": "local-demo/local-agents/pi",
    "known_issues": "reference/known-issues",
    "mechanics_of_libsy": "integrate-switchyard/mechanics-of-libsy",
    "operations/context_window": "reference/context-window-handling",
    "operations/local_evaluation": "local-demo/run-the-reference-server",
    "operations/soak_test": "reference/demo-server/soak-testing",
    "operations/troubleshooting": "reference/troubleshooting",
    "protocols": "integrate-switchyard/switchyard-protocols/switchyard-protocols",
    "protocols/decisions": "integrate-switchyard/switchyard-protocols/decision-model-related-protocols",
    "protocols/llm": "integrate-switchyard/switchyard-protocols/llm-related-protocols",
    "recipes/single_provider_coding_agents": "local-demo/local-agents/claude-code-and-codex",
    "reference/compatibility": "reference/api-and-model-compatibility",
    "reference/host_integration": "integrate-switchyard/embed-in-your-gateway-or-harness",
    "reference/opentelemetry": "reference/opentelemetry",
    "reference/protocols/decision_answers": "reference/protocols/decision-models/answers",
    "reference/protocols/decision_questions": "reference/protocols/decision-models/questions",
    "reference/protocols/llm_requests": "reference/protocols/llm/requests",
    "reference/protocols/llm_responses": "reference/protocols/llm/responses-and-streams",
    "reference/protocols/translation": "reference/protocols/llm/translation",
    "reference/rust_api": "reference/rust-api",
    "reference/toml_schema": "reference/runner-configuration-toml",
    "routing_algorithms/advisor_gate_routing": "routing/algorithms/advisor-gate-routing",
    "routing_algorithms/cascade_routing": "routing/algorithms/execution-stage-router",
    "routing_algorithms/composite_routing": "routing/algorithms/composite-routing",
    "routing_algorithms/escalation_router_routing": "routing/algorithms/escalation-router-routing",
    "routing_algorithms/hierarchical_routing": "routing/algorithms/composite-routing",
    "routing_algorithms/llm_classifier_routing": "routing/algorithms/task-llm-classifier",
    "routing_algorithms/model_selection": "routing/choose-models",
    "routing_algorithms/overview": "routing/algorithms/overview",
    "routing_algorithms/plan_execute_routing": "routing/algorithms/execution-stage-router#plan-and-execute",
    "routing_algorithms/prefill_routing": "prefill-routing",
    "routing_algorithms/random_routing": "routing/algorithms/random-routing",
    "routing_algorithms/stage_router_routing": "routing/algorithms/execution-stage-router",
    "routing_algorithms/sticky_routing": "routing/algorithms/task-llm-classifier#when-the-judge-runs",
    "routing_algorithms/subagent_routing": "routing/algorithms/sub-agent-aware-routing",
    "routing_algorithms/vgr_routing": "routing/algorithms/verification-gated-routing",
    "tuning": "evaluate-and-tune/tuning/tuning",
    "tuning/examples": "evaluate-and-tune/tuning/examples",
    "tuning/foundations": "evaluate-and-tune/tuning/foundations",
}


def write_redirects(output: Path) -> None:
    for source, destination in REDIRECTS.items():
        target = f"https://docs.nvidia.com/nemo/switchyard/{destination}"
        canonical = target.split("#")[0]
        page = output / source / "index.html"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(
            f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Switchyard documentation has moved</title>
<link rel="canonical" href="{canonical}">
<meta http-equiv="refresh" content="0; url={target}">
<script>
  const target = new URL("{target}")
  target.search = location.search
  if (!target.hash) target.hash = location.hash
  location.replace(target.href)
</script>
</head>
<body><a href="{target}">Continue to the Switchyard documentation</a></body>
</html>
""",
            encoding="utf-8",
        )


if __name__ == "__main__":
    write_redirects(Path("build/pages"))
