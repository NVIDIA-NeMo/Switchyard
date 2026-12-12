# Embedding router

This service scores each model call with a fine-tuned embedding model. Switchyard
uses the score to send the call to a capable model or an efficient model. The
service runs next to Switchyard, which calls it as a decision client.

## How it works

Before each model call, Switchyard's `llm_classifier` route in `capability` mode
sends the conversation to the service. It asks one question, `route`, with the
choices `capable` and `efficient`.

The service converts the conversation to chat-completions messages with
Switchyard's translation engine and passes them to the router model. The router returns one
score, p: the probability that the efficient model can take the next call. The
service answers P(efficient) = p and P(capable) = 1 - p.

The route serves the capable model when P(capable) is above its `cutoff`. With
`cutoff = 1 - T`, the efficient model serves when p >= T. If the service fails or
times out, `fail_open = true` sends the call to the capable model.

## The router model

The router is a Hugging Face model repo. It holds its own code, so this service
has no code specific to one router:

- `router.py`: the `EmbeddingRouter` class. `score(messages)` takes chat-completions
  messages and returns p.
- `render.py`: turns the conversation into the text the model was trained on.
- `router_head.py` and `3_RouterHead/`: the linear head, as the last
  sentence-transformers module.
- `router.json`: the input prompt, the render settings and the maximum input length.

The service loads `router.EmbeddingRouter` with Hugging Face's remote-code loader.
This runs the repo's code, so only use a router repo you trust.

## Run

The service needs a GPU. It has no authentication, so it listens on localhost
by default; run it next to Switchyard.

```bash
uv sync
uv run embedding-router --model <repo id or directory> --port 8765
```

Then start Switchyard with [`switchyard.toml`](switchyard.toml):

```bash
NVIDIA_API_KEY=... switchyard-server --config switchyard.toml
```

`GET /health` returns how many calls were scored and how many failed.

## Choose the threshold

Pick T on validation data. Calls with p below T go to the capable model. To send
about 70% of calls to the capable model, set T to the 70th percentile of the
validation scores. Then set `cutoff = 1 - T` in the route.

## Tests

```bash
uv run pytest tests
```

The tests use a stand-in router, so they need no GPU or model.
