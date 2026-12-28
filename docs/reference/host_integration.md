# Host Integration

Add libsy where your gateway or agent harness chooses and calls a model. Your
application keeps its transport, credentials, and lifecycle.

Start with the **[Rust quickstart](../getting_started.md)** for a working example.
Use **[Mechanics of Libsy](../mechanics_of_libsy.md)** for execution and
**[Switchyard Protocols](../protocols/index.md)** for data conversion. This page
covers the responsibilities specific to your host.

## Choose the integration boundary

| Host | Insert routing here | Preserve from the existing application |
|---|---|---|
| Gateway | After request admission and input decoding, before model dispatch. | Authentication, tenant isolation, budgets, model inventory, provider credentials, and response delivery. |
| Agent harness | Before each model turn, after assembling conversation and tool history. | Tool execution, task state, model clients, conversation storage, and the agent loop. |

## Host responsibilities

**Dispatch every requested call.** Apply your credentials, budgets, and access
policy to routing-time judge calls as well as answer calls. Send internal calls
through model dispatch without entering the same router again. Supply only
models your host can reach. See [call handling](../mechanics_of_libsy.md#read-the-next-step)
and [final-outcome handling](../mechanics_of_libsy.md#stepdone).

**Keep history and state.** Supply the tool history required by the algorithm;
provider continuation IDs alone can hide that evidence. Scope session IDs to
the tenant and conversation. Reuse algorithm instances when they retain session
decisions, and decide how your host handles concurrent turns and multiple
processes. State behavior is algorithm-specific; see [Composite sessions](../routing_algorithms/composite_routing.md#sessions)
and the [Plan/Execute history requirement](../routing_algorithms/stage_router_routing.md#plan-and-execute).

**Observe the complete run.** Include judge calls and final model work in your
host's observations. Configure telemetry collection in your application and
instrument model I/O performed by your own clients. See the
[OpenTelemetry reference](opentelemetry.md#host-setup).

For existing integrations, check [NeMo Relay](../integrations/nemo_relay.md)
or the [LiteLLM compatibility notes](../../examples/litellm/README.md#supported-algorithm-semantics).
The experimental LiteLLM plugin supports decision-only routing and cannot serve
intermediate model calls.

## Measure a local workload in Python

The [cgroup example](../../examples/cgroup_resources.py) measures a workload in
a dedicated Linux cgroup v2 leaf directory. Run this snippet from the repository
root. The Python package does not include the example.

```python
from examples.cgroup_resources import CgroupResources

usage = CgroupResources("/sys/fs/cgroup/my-workload")
usage.start()
# Repeat this call while the workload runs.
point = usage.sample(usage.read_gpu())
report = usage.stop()
```

Your host schedules the samples. The example starts no threads and writes no
files. Reuse the collector across `start()` and `stop()` pairs to sum work
periods without counting the time between them. For CPU and memory only, call
`usage.sample()` without an argument.

`point["cgroup_cpu_core_sec"]` is the cgroup's cumulative CPU time in seconds
across cores. `report["cpu"]["cpu_core_sec"]` sums only the differences between
`start()` and `stop()`. A missing or decreasing counter makes its total unknown
(`None`). `peak_memory_mb` includes page cache. `peak_rss_mb` estimates resident
memory from anonymous and mapped file pages. Both peaks use MiB and can miss
spikes between readings.

`read_gpu()` runs `nvidia-smi pmon` once. Run it in the host PID namespace so
the process IDs match `cgroup.procs`. The example counts only processes listed
before and after the probe. The GPU probe also works with a cgroup v1 process
list. It measures local GPU activity, not reservations, energy or remote inference.

`interval_sec` is the expected time between samples. It defaults to one second,
the standard `pmon` sampling interval. The probe blocks the caller, so include
its runtime when scheduling the next call. The example allows one missed sample:
a gap of up to twice `interval_sec` still counts. A longer gap would apply one
reading to more than two intervals. The probe timeout uses the same limit
(two seconds by default), capped at five seconds so a stalled command cannot
block the caller for a long sampling interval.

`report["gpu"]["gpu_sec"]` estimates GPU time from the measured SM utilization
and elapsed seconds. Each reading covers the preceding interval. `stop()` uses
the last reading for the final interval. Two fully busy GPUs add two GPU-seconds
per second. If two active processes in the cgroup share a GPU, their work may
overlap, so the example leaves utilization unknown. A missing tool, timeout,
unsupported utilization counter, unmatched process list or long gap also makes
`gpu_sec` unknown. `missing_intervals` counts these gaps. `observed_gpu_sec`
and `covered_sec` report GPU time and elapsed time for the intervals with usable
readings.

## Serve routing-time calls

Use your existing client as shown in the [Step loop](../mechanics_of_libsy.md#read-the-next-step).
The shared client traits below are optional.

<details markdown="1">
<summary>Optional: adapt the shared client traits</summary>

### Rust API

These adapters use the asynchronous reply API in Switchyard v0.5.0.
Follow the [Rust quickstart](../getting_started.md#install) for dependencies.

When using
<a href="../../rust/switchyard_protocol/client/trait.RoutedLlmClient.html"><code>RoutedLlmClient</code></a>
or <a href="../../rust/switchyard_protocol/client/trait.RoutedDecisionClient.html"><code>RoutedDecisionClient</code></a>,
adapt errors to <a href="../../rust/switchyard_libsy/enum.LibsyError.html"><code>LibsyError</code></a>:

```rust
use switchyard_libsy::{CallDecision, CallModel, LibsyError, Result};
use switchyard_protocol::{RoutedDecisionClient, RoutedLlmClient};

async fn serve(call: CallModel, client: &dyn RoutedLlmClient) -> Result<()> {
    let request = call.request.clone();
    let model = call.models[0].clone();
    call.respond(async move {
        client.call(request).await.map_err(|error| LibsyError::client_call(model, error))
    }).await
}

async fn serve_decision(call: CallDecision, client: &dyn RoutedDecisionClient) -> Result<()> {
    let request = call.request.clone();
    let model = call.model.clone();
    call.respond(async move {
        client.call(request).await.map_err(|error| LibsyError::client_call(model, error))
    }).await
}
```

</details>

## Python bindings

The bindings run the same Rust algorithms. Install `nemo-switchyard==0.5.0`
for the asynchronous callbacks, target requirements, and cleanup described below.
See the complete [Python host example](../../examples/libsy.py).

<details markdown="1">
<summary>Python setup, callbacks, and metadata</summary>

With Python 3.10+ and [uv](https://docs.astral.sh/uv/getting-started/installation/),
create a project and install the released package:

```bash
uv init --bare switchyard-python-demo
cd switchyard-python-demo
uv add "nemo-switchyard==0.5.0"
```

Save as `route.py`:

```python
import asyncio
from switchyard.libsy import Step, algorithms
from switchyard.translation import TranslationEngine, WireFormat

async def main():
    engine = TranslationEngine()
    oai_chat_request = {"messages": [{"role": "user", "content": "Hello"}]}
    decoded = engine.decode_request(WireFormat.OPENAI_CHAT, oai_chat_request)
    request = decoded["request"]
    if decoded["diagnostics"]:
        print(f"Translation diagnostics: {decoded['diagnostics']}")

    router = algorithms.stage_router(
        picker="efficient_first", confidence_threshold=0.5)
    models = {"efficient": ["Efficient"], "capable": ["Capable"]}
    models["any"] = ["Efficient", "Capable"]

    async for step in router.run_stream(request, models):
        if isinstance(step, Step.Done):
            print("Selected:", step.outcome.selected_model_ids[0])

asyncio.run(main())
```

`uv run route.py` prints `Selected: Efficient` without making a network call.

### Target requirements

With the v0.5.0 bindings, load deployment TOML that declares target
labels and route eligibility. Build once and reuse the returned handles:

```python
from switchyard.libsy import AlgorithmFactory

routes = AlgorithmFactory.from_toml(toml).build_configured()
coding = routes["switchyard/coding"]
targets = coding.target_models()

steps = coding.run_stream(
    request,
    required_labels=["private", "customer_data"],
    task_id=trusted_task_id,
)
```

For each `Step.CallModel`, resolve the returned target before calling your client.
Here `clients` is supplied by the gateway and keyed by the TOML client aliases,
not a new Switchyard interface. Its clients follow the
[Python host example](../../examples/libsy.py): they accept a normalized request
and provider model ID, and return `LlmResponse.Agg` or `LlmResponse.Stream`.

```python
async def serve_model(call):
    target = targets[call.models[0]]
    client = clients[target["client"]]
    await call.respond(client.call(call.request, target["id"]))
```

Use the first routing-time candidate and pass client failures back to Switchyard.
Typed Decision calls use `targets[call.model]` and their own Decision handler.
For a final answer candidate, use `targets[outcome.selected_model_ids[0]]`.
The lookup contains all possible targets, not the eligible pool for this request;
use only keys returned by calls and outcomes. `build()` handles reject this lookup.

The host supplies the assessment and an authorized task ID. An explicit task ID
overrides a task ID from headers. Omitted labels mean no assessment; `[]` supplies
no new requirements. In task scope, earlier requirements remain in effect.
Invalid requirements or missing approved targets fail before any routing call.

Consume `steps` through the same model and Decision call handlers. Switchyard
does not create provider clients or read their credentials. The host owns target
prompts, provider settings and transport, and must keep answer attempts and
fallbacks within the returned candidates. Existing `build()` handles do not
accept target requirements. Per-run libsy state is not carried between Python calls.

### Concurrent calls and cancellation

The client coroutine returns `LlmResponse.Agg` or `LlmResponse.Stream`.
Pass the coroutine itself to `respond`:

```python
await call.respond(client.call(call.request, call.models[0]))
```

`respond` cancels and awaits the supplied provider work before returning.
For concurrent algorithms, create handler tasks and cancel and await the remaining
handlers when the run ends, as in the [Python host example](../../examples/libsy.py).
Awaiting one handler at a time serializes execution. `call.fail(error)` is also
awaitable; decision calls use the same reply pattern.

For the shared cancellation behavior and upstream limits, see
[Mechanics](../mechanics_of_libsy.md#control-how-work-runs).

### Metadata and telemetry

After checking that `outcome.metadata` is present, read its `outcome_id`,
`algorithm`, and `evidence` attributes. Evidence is a normal Python value, usually
a dictionary; algorithms without evidence return `None`. See the
[OpenTelemetry reference](opentelemetry.md) for signals and export setup.

</details>
