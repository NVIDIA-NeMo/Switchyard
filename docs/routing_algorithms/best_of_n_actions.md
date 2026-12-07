# Best of N Actions

`best_of_n_actions` samples `N` candidate next actions from one model using the
same conversation. It drops samples that cannot run and samples that repeat
another one. A verifier model then compares the remaining samples in pairs, and
the route returns the preferred sample unchanged.

The method follows [Mid-Harness](https://arxiv.org/abs/2609.39982). The harness
and the generator model stay the same. The verifier prompts and the comparison
rules come from the Mid-Harness reference code.

Extra samples and verifier calls add cost and latency. The paper reports that
the gain depends on how good the verifier is. Measure both on your own tasks.

## Configuration

This example uses a local OpenAI-compatible model server. A second, smaller
model is the verifier:

```toml
schema_version = 1

[llm_clients.local]
format = "openai_chat"
base_url = "http://localhost:8000/v1"

[targets.executor]
id = "your-model-id"
llm_client = "local"

[targets.small]
id = "your-small-model-id"
llm_client = "local"

[routes.sampled_actions]
id = "switchyard/sampled-actions"
type = "best_of_n_actions"
generator_target = "executor"
verifier_target = "small"
num_candidates = 4
temperature = 0.8
candidate_timeout_ms = 60000
```

Send harness requests to the route's `id`. Replace the model IDs with the
upstream model names.

| Key | Default | Meaning |
|---|---|---|
| `generator_target` | required | Existing target used for every sample. |
| `verifier_target` | unset | Existing target that compares the samples. Without it, the route returns the first valid sample. |
| `verifier_mode` | `"score"` | `"score"` for an LLM target. `"decision"` for a decision target. |
| `verifier_timeout_ms` | `120000` | Positive deadline for one comparison. |
| `num_candidates` | `4` | Positive number of separate model calls. |
| `temperature` | `0.8` | Replaces the caller's temperature, including with `N = 1`. Must be finite and in `0..=2`; the provider may support a narrower range. |
| `candidate_timeout_ms` | `60000` | Positive deadline per candidate when `N > 1`, including stream reads and time waiting for the host. |

Other sampling settings, including a supplied seed, stay unchanged. A fixed
seed or deterministic model settings can produce repeated candidates.
Provider retry settings still apply, so HTTP attempts may exceed `N`.

## Verifier

Change `verifier_target` and `verifier_mode` to switch between the two kinds of
verifier. No other setting changes.

### LLM target

With `verifier_mode = "score"`, `verifier_target` names an entry in
`[targets]`. For each pair, the verifier gets the task, the executed tool calls,
the newest tool output, and both candidates. It returns JSON with a score from
1 to 10 for each candidate and a winner. A larger score gap gives the
comparison more weight.

Verifier requests use temperature `0`, a JSON schema response format, and at
most 2048 output tokens. They carry no tools. The target's own settings, such
as `reasoning_effort`, `extra_body` and `omit_body_fields`, also apply. Use
`omit_body_fields` if the provider rejects `temperature` or `response_format`.

The verifier can be a different model from the generator, or the same one.
To use one model for both jobs, add a second target with the same model `id`
and set `verifier_target` to it. The second target has its own settings, so it
can turn thinking off for verifier calls:

```toml
[targets.self_verifier]
id = "your-model-id"
llm_client = "local"

[targets.self_verifier.extra_body.chat_template_kwargs]
enable_thinking = false
```

The generator target itself can also be the verifier when it has no
`system_prompt`. Its settings then apply to verifier calls too.

### Decision target

With `verifier_mode = "decision"`, `verifier_target` names an entry in
`[decision_targets]`, such as a System One model:

```toml
[decision_clients.jev]
format = "system_one"
endpoint = "https://api.typesafe.ai/v1/systemone"
api_key_env = "TYPESAFE_API_KEY"
timeout_ms = 10000

[decision_targets.judge]
id = "jev-latest"
decision_client = "jev"

[routes.sampled_actions]
id = "switchyard/sampled-actions"
type = "best_of_n_actions"
generator_target = "executor"
verifier_target = "judge"
verifier_mode = "decision"
```

For each pair, the route sends one choice question with options `A` and `B`.
The comparison text is in the request's `comparison` state field. The route
uses the option probabilities when the provider returns them, and the selected
option otherwise.

The comparison text contains the task, tool calls and tool output from the
conversation. Check that this data may be sent to the decision provider.

### Number of comparisons

| `num_candidates` | Comparisons per request |
|---|---|
| 4 or fewer | Every pair once: up to 6. |
| More than 4 | A ring stage, then a stage against the 4 leading candidates: 22 to 25 for 8 distinct candidates. |

Repeated and invalid samples are removed first, so the count is often lower.
Comparisons in one stage run at the same time. Each comparison is one call to
the verifier.

## Response behavior

For `N > 1`, all samples run concurrently. The route waits for every sample to
finish or time out before it selects. Discarded samples never reach the
harness. The selected response retains its tool-call IDs, signed reasoning,
provider events, headers, and usage.

A sample is valid when it finished normally and every tool call names a tool
from the request with JSON object arguments. A text-only response is valid when
it has text. It counts as the action that ends the turn.

Two samples repeat each other when they make the same tool calls with the same
arguments. The order of the calls and the surrounding text are ignored. All
text-only responses count as the same action. The first sample of each kind is
kept.

| Case | Returned sample | `fallback_reason` |
|---|---|---|
| Every sample failed | None. The first sample's error is returned. | — |
| No valid sample | The first completed sample. | `all_invalid` |
| One valid sample | That sample. | — |
| All valid samples repeat each other | The first valid sample. | `skipped_identical` |
| No verifier configured | The first distinct valid sample. | — |
| The verifier ranked the samples | The highest weighted win rate. | — |
| A candidate has no usable comparison in the first stage | The first distinct valid sample. | `incomplete_round_robin` or `incomplete_ring` |

A verifier call that fails, times out, or returns an invalid answer is skipped.
The route makes no extra attempt beyond the provider retry settings. A verifier
problem never fails the request.

A request without tools makes one normal call, since every reply to it would
count as the same action. Cancelling the request cancels pending samples and
comparisons.

Streaming callers receive the selected stream after selection finishes.
For `N = 1`, the route uses the normal completion path with live streaming;
the LLM client's `timeout_ms` applies instead of `candidate_timeout_ms`.

## Supported requests

For `N > 1`, history must be included in the request. The route rejects
`previous_response_id` and `conversation` continuations before dispatch.
It accepts normalized function tools that execute in the harness. It rejects
provider-run or unknown provider tools, since those could execute even for
discarded candidates. The provider's native `n` field must be absent or `1`.

Use the runner or HTTP server for this route. The LiteLLM routing plugin
cannot currently serve its intermediate calls or return a sampled response.

## Known limits

- The verifier reads the task from the user messages in the request. If the
  harness compacts the history, the original task text may be missing.
- The verifier prompts were written for command-line agent tasks.
- The pair order and the A and B sides are fixed by the session ID and the
  number of messages. Without a session ID, requests with the same number of
  messages share one order.

## Observability

Routing evidence includes:

- the selected sample index, and the counts of completed, valid and distinct
  samples;
- each sample's duration, status, validity, token usage, and weighted win rate;
- the `fallback_reason`, when one applies;
- the verifier model, mode, schedule, and summed verifier token usage;
- one entry per comparison with the two sample indexes, the preference, the
  weight, and the scores.

Evidence holds no conversation text and no candidate text.

The returned response reports only its own provider usage. Count every sample
and every verifier call when measuring total cost.

Generic `AnswerCall` observations currently match by model ID, so they can
attribute a discarded sample as the answer when several calls use that model.
Use the sample indices in routing evidence for attribution. Matching by call
ID remains a TODO.
