# DeepSWE sample

Ten matched tasks from recorded Astra and Luna runs. Astra solves 8; Luna solves 5.
We selected 4 both-pass, 4 Astra-only, 1 Luna-only and 1 both-fail task. This is a
smoke-test sample, not a representative benchmark.

From the repository root, with the Python bindings built and `NVIDIA_API_KEY` set:

```bash
uv run python -m ssim eval \
  efficient=ssim/examples/deepswe-10/luna.estimated.json \
  capable=ssim/examples/deepswe-10/astra.estimated.json \
  ssim/examples/deepswe-10/routing.toml > results.json
```

This calls Luna Decision through the NVIDIA gateway. The 0.95 cutoff was chosen
on a different 10-task sample; it has not been validated on this sample.

`observed_cost` contains USD estimates from recorded token usage, not billed
costs. Estimates exclude judge cost, cache-write premiums and long-context
premiums. [The manifest](manifest.json) records source runs, pricing assumptions
and file hashes.
