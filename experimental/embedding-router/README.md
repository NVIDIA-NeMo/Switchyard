# Embedding router

This service scores each model call with a fine-tuned embedding model. Switchyard
uses the score to send the call to a capable model or an efficient model.

The service runs next to Switchyard. Switchyard calls it through a decision
client. No Switchyard code is specific to this router.

## How it works

Before each model call, Switchyard's `llm_classifier` route in `capability` mode
sends the conversation to the service. It asks one question, `route`, with the
choices `capable` and `efficient`.

The service turns the conversation into router text. The text holds the task
statement and the most recent steps the agent ran, with their outputs. The
embedding model and a linear head turn this text into one score, p. The score is
the probability that the efficient model can take the next call.

The service answers P(efficient) = p and P(capable) = 1 - p. The route serves the
capable model when P(capable) is above its `cutoff`. With `cutoff = 1 - T`, the
efficient model serves when p >= T.

If the service fails or times out, `fail_open = true` sends the call to the
capable model.

## Checkpoint

A checkpoint is a directory with:

- a sentence-transformers model (`model.safetensors`, tokenizer files and module config)
- `head.pt`, the linear head
- `router.json`, with the prompt, the render settings and the model's maximum input length

The render code in `embedding_router/render.py` must match the code the
checkpoint was trained with. A change to it changes the scores.

## Run

The service needs a GPU. One A100 served about 5 calls a second.

```bash
uv sync
EMBEDDING_ROUTER_API_KEY=change-me uv run embedding-router --checkpoint /path/to/checkpoint --port 8765
```

Then start Switchyard with [`switchyard.toml`](switchyard.toml) and the same key:

```bash
EMBEDDING_ROUTER_API_KEY=change-me NVIDIA_API_KEY=... switchyard-server --config switchyard.toml
```

`GET /health` returns how many calls were scored and how many failed.

## Choose the threshold

Pick T on validation data. For example, take the score below which 70% of
validation calls fall to send about 70% of calls to the capable model. Set
`cutoff = 1 - T` in the route.

## Tests

```bash
uv run pytest tests
```

The tests do not need a GPU or a checkpoint.
