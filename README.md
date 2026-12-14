<p align="center">
  <img src="assets/logo.png" alt="Switchyard" width="800">
</p>

# NVIDIA NeMo Switchyard

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/NVIDIA-NeMo/Switchyard" alt="License: Apache-2.0"></a>
  <a href="https://github.com/NVIDIA-NeMo/Switchyard/releases"><img src="https://img.shields.io/github/v/release/NVIDIA-NeMo/Switchyard" alt="Latest GitHub release"></a>
  <a href="https://pypi.org/project/nemo-switchyard/"><img src="https://img.shields.io/pypi/v/nemo-switchyard" alt="PyPI: nemo-switchyard"></a>
  <a href="https://crates.io/crates/switchyard-libsy"><img src="https://img.shields.io/crates/v/switchyard-libsy?label=crates.io%20%28libsy%29" alt="crates.io: switchyard-libsy"></a>
  <a href="https://crates.io/crates/switchyard-server"><img src="https://img.shields.io/crates/v/switchyard-server?label=crates.io%20%28server%29" alt="crates.io: switchyard-server"></a>
  <a href="https://github.com/NVIDIA-NeMo/Switchyard/graphs/contributors"><img src="https://img.shields.io/github/contributors/NVIDIA-NeMo/Switchyard" alt="GitHub contributors"></a>
</p>

Switchyard is an open-source library that chooses a model for each request your AI agent makes. Combine efficient and more capable models to balance task success, cost, and latency.

Start with the [Rust example](#route-requests-in-rust) or [Python example](#route-requests-in-python). Switchyard also has [TypeScript](bindings/typescript/README.md) and [Go](bindings/go/README.md) bindings.

<p align="center">
  <a href="https://nvidia-nemo.github.io/Switchyard/">Documentation</a> &emsp;·&emsp;
  <a href="docs/benchmarks.md">Benchmarks</a> &emsp;·&emsp;
  <a href="#whats-new">What’s new</a> &emsp;·&emsp;
  <a href="https://github.com/NVIDIA-NeMo/Switchyard/issues/1457">Roadmap</a> &emsp;·&emsp;
  <a href="https://github.com/NVIDIA-NeMo/Switchyard/releases">Releases</a> &emsp;·&emsp;
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

## How it works

1. Choose a routing algorithm and the models your agent can use.
2. Switchyard selects a model based on the request or recent tool activity. Some algorithms call a model to judge the task.
3. Your gateway or agent sends the request to the selected model. Switchyard can choose a different model on the next turn.

## How to use it

[Use an existing gateway](#through-an-existing-gateway), [embed libsy in your harness](#embed-libsy-in-your-harness), or [evaluate Switchyard locally](#evaluate-switchyard-locally).

### Through an existing gateway

| Gateway | Start here | Deployment and limits |
| --- | --- | --- |
| **Agent Router** | [Agent Router](https://github.com/tetratelabs/built-on-envoy/blob/main/extensions/switchyard/README.md) | Open-source and self-hosted. It provides an OpenAI-compatible API and runs on Envoy. |
| **LiteLLM** | [Run the Switchyard routing-plugin example](examples/litellm/README.md#quick-start-with-the-local-proxy) | Experimental and checkout-only. The example pins LiteLLM 1.102.0 and supports Stage routing based on request history, plus Random routing. It cannot service intermediate model calls required by classifier or escalation algorithms. |
| **NeMo Relay** | [Build and configure the native plugin](crates/switchyard-nemo-relay-plugin/README.md#build-from-source) | Requires Relay `>=0.10.1, <1.0.0`. The source-build path requires a Rust toolchain and Python 3. |
| **OpenRouter** | [Use Switchyard through OpenRouter](https://openrouter.ai/docs/guides/routing/routers/switchyard-router) | Hosted by OpenRouter. Set `model` to `nvidia/switchyard` in API requests. |

Relay 0.8.x and 0.9.0 can lose upstream error status and details when the plugin
is enabled, even for models outside its routes. Review the
[upstream error compatibility note](docs/integrations/nemo_relay.md#upstream-error-compatibility)
before enabling the plugin.

LiteLLM and NeMo Relay run in your own deployment. Follow each gateway's guidance for credentials and service operation.

<a id="start-with-libsy"></a>

### Embed libsy in your harness

Run **libsy**, Switchyard's Rust core, inside your agent or gateway. You keep your existing model clients and credentials.

#### Route requests in Rust

Pass your request, model pool, and state to `Algorithm::run_stream`. In this outline of the development API, your client handles model calls. Switchyard can return a model choice or a complete answer.

```rust
let mut steps = algorithm.run_stream(request, models, state);
while let Some(step) = steps.next().await {
    match step? {
        Step::CallModel(call) => {
            // Send call.request through your LLM client.
            // Give the call future to call.respond(...).await.
        }
        Step::CallDecision(call) => {
            // Send call.request through your decision-model client.
            // Give its typed response future to call.respond(...).await.
        }
        Step::Done(outcome) => {
            match outcome.response {
                Some(response) => {
                    // Return this answer; no final LLM call is needed.
                }
                None => {
                    // Send outcome.request through your client for the final answer,
                    // or pass it to your gateway to make that call later.
                }
            }
        }
    }
}
```

Run the [Rust quickstart](docs/getting_started.md) to see how a tool failure changes the selected model.

#### Route requests in Python

Run `pip install nemo-switchyard==0.4.0`. Replace `fast` and `strong` with model IDs your async OpenAI-compatible client supports.

```python
from switchyard.libsy import Step, algorithms
from switchyard.translation import TranslationEngine, WireFormat

engine = TranslationEngine()
router = algorithms.stage_router(
    picker="efficient_first", confidence_threshold=0.5
)
models = {"efficient": ["fast"], "capable": ["strong"]}
models["any"] = models["efficient"] + models["capable"]


async def complete(client, **body):
    decoded = engine.decode_request(WireFormat.OPENAI_CHAT, body)
    async for step in router.run_stream(decoded["request"], models):
        if isinstance(step, Step.Done):
            body["model"] = step.outcome.selected_model_ids[0]
            return await client.chat.completions.create(**body)
```

In your agent loop, call `await complete(client, messages=messages, tools=tools)` with the full message history. The [Stage router](docs/routing_algorithms/stage_router_routing.md) starts with `fast` and can switch to `strong` after a tool failure.

See the [Python bindings guide](docs/reference/host_integration.md#python-bindings) for a local example that runs without an API key.

### Evaluate Switchyard locally

The standalone server is provided only for demos and local evaluation. It is not a supported production deployment path.

[Evaluate routing locally](docs/operations/local_evaluation.md) with the standalone server and your own model pool, then [verify routing is active](docs/operations/local_evaluation.md#verify-routing-is-active).

The experimental [desktop and terminal quickstart](experimental/switchyard-desktop/README.md) covers
local installation, coding-tool connections, sessions, usage, recovery, and uninstall.

Agent-specific guides are available for [pi](docs/integrations/pi.md) and
[Oh My Pi](docs/integrations/oh_my_pi.md).

## Routing algorithms

Start with Auto. Choose Task, Execution, or Composite when you need more control. These names describe routing choices. The configuration keys are unchanged.

| Choice | How it chooses | TOML configuration |
| --- | --- | --- |
| **[Auto](docs/routing_algorithms/overview.md#auto)** | Uses the current default: Execution (Stage), efficient-first, with a confidence threshold of 0.5 and no classifier call. | `type = "auto"` |
| **[Task](docs/routing_algorithms/llm_classifier_routing.md)** | A model judges whether the efficient model can handle the task. | `type = "llm_classifier"`, `mode = "capability"` |
| **[Execution](docs/routing_algorithms/stage_router_routing.md)** | Uses recent tool activity and outcome signals to choose a model as the agent runs. | `type = "stage_router"` |
| **[Composite](docs/routing_algorithms/composite_routing.md)** | Combines Task and Execution: a classifier sets the default model tier when execution signals are uncertain. | `type = "composite"` |

Auto is a fixed preset. It does not compare strategies at runtime. The TOML runner supports `type = "auto"`. In Rust, use `StageRouterConfig::new(PickerMode::EfficientFirst, 0.5)` for the same preset.

The [routing overview](docs/routing_algorithms/overview.md) lists all strategies, including the [Plan/Execute configuration for Stage](docs/routing_algorithms/stage_router_routing.md#plan-and-execute), [escalation](docs/routing_algorithms/escalation_router_routing.md), [advisor](docs/routing_algorithms/advisor_gate_routing.md), [sub-agent](docs/routing_algorithms/subagent_routing.md), and [random](docs/routing_algorithms/random_routing.md). Integration support varies: check the gateway guide before choosing an algorithm.

[Prefill routing](docs/routing_algorithms/prefill_routing.md) is designed for fast, efficient model selection using a model's prefill activations and a classifier trained on your own evaluation data.

## Evaluation and reference

Compare your agent's cost per successful task against a single-model baseline. The [tuning loop](docs/tuning/index.md) walks through the comparison. See [Troubleshooting](docs/operations/troubleshooting.md) for settings that can silently disable routing.

[Compare benchmark results and configs](docs/benchmarks.md) for Terminal-Bench 2.1 and DeepSWE.
For latency and routing overhead testing, see [Soak Testing](docs/operations/soak_test.md).

### Further reading

- [Benchmark setup and profiles](benchmark/README.md): run your own baseline and routing comparisons.
- [Mechanics of Libsy](docs/mechanics_of_libsy.md): steps, model calls, and routing outcomes.
- [TOML schema](docs/reference/toml_schema.md): configuration fields and defaults.
- [Rust crate reference](docs/reference/rust_api.md): core and optional integration crates.
- [Installation](INSTALLATION.md): package and platform requirements.

## Components

Pre-1.0 software. APIs, configuration, and routing behavior can change between
releases. Pin the version you integrate.

| Component | Stability | Use it for | Guidance |
|---|---|---|---|
| `switchyard-libsy` | **Beta** | Routing embedded in your own gateway or harness. You own model calls, credentials, and retries. | Trial integrations. API will change before v1.0. |
| `switchyard-llm-client` | **Alpha** | HTTP model calls and protocol translation alongside libsy. | Experiments and pilots. |
| `switchyard-runner` | **Alpha** | Running configured routes inside another runtime, such as NeMo Relay. | Integration work and supervised pilots. |
| `switchyard-server` | **Demo** | A standalone OpenAI- and Anthropic-compatible proxy. | Demos and local evaluation only; not a supported production path. |

![Switchyard Components](docs/assets/switchyard-components.png)

## What’s new

Features and integrations recently merged into `main`.

- **2026-11-12 · Route Copilot Chat in VS Code**\
  Pair a capable and an efficient model, and let Auto routing pick one for each request in Copilot Chat. [Setup guide →](examples/vscode/README.md)

- **2026-10-16 · Route between Sonnet and Opus in Claude Code**\
  Use your Claude login for automatic routing on Linux x86_64 and see the selected model in the status line. [Setup guide →](examples/claude/README.md)

- **2026-10-15 · Use decision models in composite routing**\
  Use Mercury Decide to judge tasks and Stage routing to adjust model selection as tools run. [Example configuration →](dev-server/config.toml)

- **2026-10-13 · Use Jev to choose between models**\
  Configure Jev as a task judge with candidate descriptions and a probability cutoff. [Configuration guide →](docs/routing_algorithms/composite_routing.md#decision-model-classifier)

- **2026-10-12 · Bring Switchyard to TypeScript and Pi**\
  Select models in Node.js or try automatic routing through Pi’s virtual models. [TypeScript bindings →](bindings/typescript/README.md) · [Pi example →](examples/pi/README.md)

## Community and license

[Report an issue](https://github.com/NVIDIA-NeMo/Switchyard/issues) · [Contribute](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md)

[Apache 2.0](LICENSE). Copyright NVIDIA Corporation.
