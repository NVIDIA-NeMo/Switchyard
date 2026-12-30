# Embedding router

> [!WARNING]
> Experimental software. Not for production use.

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

The router trims long conversations to fit its input. A conversation still over
the limit is an error, and the call goes to the capable model.

The route serves the capable model when P(capable) is above its `cutoff`. With
`cutoff = 1 - T`, the efficient model serves when p >= T. If the service fails or
times out, `fail_open = true` sends the call to the capable model.

## The router model

The router is a Hugging Face model repo. The repo holds the model and the code
that runs it:

- `router.py`: the `EmbeddingRouter` class. `score(messages)` takes chat-completions
  messages and returns p.
- `render.py`: turns the conversation into the text the model was trained on.
- `router_head.py` and `3_RouterHead/`: the linear head, as the last
  sentence-transformers module.
- `router.json`: the input prompt, the render settings and the maximum input length.

The service loads `router.EmbeddingRouter` with Hugging Face's remote-code loader.
This runs the repo's code, so only use a router repo you trust.

## Run

The service needs a GPU. `uv sync` builds Switchyard from this repo, so it also
needs a Rust toolchain and takes a few minutes the first time.

```bash
uv sync
uv run embedding-router --model <repo id or directory>
```

It has no authentication and listens on 127.0.0.1:8765. Change this with
`--host` and `--port`, and the GPU with `--device` (default `cuda`).
`GET /health` answers once the model is loaded.

Then install `switchyard-server` from this repo and start it with
[`switchyard.toml`](switchyard.toml):

```bash
cargo install --locked --path ../../crates/switchyard-server
NVIDIA_API_KEY=... switchyard-server --config switchyard.toml
```

The config is an example. Its LLM client and the two targets, Claude Opus 5.5
(capable) and Claude Haiku 5.5 (efficient), are the setup the router was trained
for. Point the LLM client and targets at your own endpoint, and set `cutoff` for
your router.

## Choose the threshold

Pick T from this router's scores on held-out conversations. Calls with p below
T go to the capable model. To send about 70% of calls to the capable model, set
T to the 70th percentile of those scores. Then set `cutoff = 1 - T` in the
route: for example, T = 0.1909 gives `cutoff = 0.8091`.

## Tests

```bash
uv run pytest tests
```

The tests use a stand-in router, so they need no GPU or model.
