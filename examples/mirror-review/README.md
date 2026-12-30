# Review passive mirror traces

`mirror_review.py` compares calls that Switchyard already mirrored. It needs
Python 3.10 or later and has no package dependencies. It does not call a model,
run tools, or write to the trace backend. See
[OpenTelemetry](../../docs/reference/opentelemetry.md#request-mirroring) for the
attributes and how to enable upstream content capture.

## Langfuse

Set `LANGFUSE_BASE_URL` to your Langfuse instance (HTTPS, or HTTP on loopback).
Provide `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in the environment using
your usual secret manager. Use keys for the project you want to review. The
adapter requires Langfuse Cloud or a self-hosted Langfuse v4 deployment with the
[v2 observations API](https://langfuse.com/docs/api-and-data-platform/features/public-api#v2)
enabled in v4 write mode. It uses cursor pagination and checks
that every observation belongs to that trace and project.

```sh
python3 examples/mirror-review/mirror_review.py \
  --langfuse "$TRACE_ID_OR_URL" --project "$PROJECT_ID"
```

A trace URL supplies the project and trace ID, not the API endpoint. Keys go
only to the configured endpoint; the helper does not follow redirects.

### Select recent pairs

```sh
python3 examples/mirror-review/mirror_review.py --project "$PROJECT_ID" \
  --latest 10 --primary-model "$PRIMARY_MODEL" --mirror-model "$MIRROR_MODEL"
```

The model filters are optional. The selector fixes `as_of` once and orders
completed pairs by primary start time, newest first. Trace, primary, and mirror
attempt IDs break ties in descending order. More than one pair can share a
primary. The primary, attempt, and mirror must have finished strictly before the cutoff, and
both model calls must report an explicit `completed` generation. The report
lists the exact pairs, time window, trace
count and unsuccessful or incomplete attempts in that window. With a mirror
model filter, attempts without a recorded mirror model are counted separately.
Fewer than N matches are returned if the available history is exhausted; a
pagination or ordering failure produces an error instead of a partial sample.

Pass the returned cutoff with `--as-of "$AS_OF" --scan` to compare just those
recent pairs. A cutoff reproduces the selection on unchanged trace data;
late exports or retention can change historical results. Use the listed trace,
primary, and mirror attempt IDs to inspect a specific pair. Selection alone is
metadata-only.

## Follow the proxy-observed timeline

No harness plugin or Relay is required. Point the harness at a compatible
Switchyard OpenAI Responses mirror route. Use a trace ID and its primary span
ID from a single-trace or `--latest` report:

```sh
python3 examples/mirror-review/mirror_review.py --project "$PROJECT_ID" \
  --timeline "$TRACE_ID:$PRIMARY_SPAN_ID"
```

This shows the anchor pair and its capture status without fetching payloads.
Add `--scan` to discover related calls. For Langfuse, the scan checks primary
inputs and outputs within 15 minutes on either side of the anchor by default.
Use `--window-minutes N` (1–120) to change the radius. If the window contains
more than 100 primary candidates, narrow it and retry. The scan fetches mirror
payloads only for the linked decisions. With `--json-file` instead of
`--project`, the scan uses the supplied single trace or same-project bundle.

A link requires a captured primary tool proposal and a matching tool type and
`call_id` in the first later captured primary input that carries the result.
The scan follows these links in both directions from the anchor. It ignores
results before the newest user message in a request and does not attach repeated
results to every later request. Duplicate proposals, ties, or conflicting host
IDs can prevent a link. Timestamps bound the search and order the observations;
being nearby in time or having the same session does not establish a link.

The output includes model decisions, `tool_result_links`, and the first observed
comparable divergence. A primary decision appears once even when it has several
`mirror_alternatives`. Tool-result links still follow only the primary history.
The output does not print prompts, arguments, replies, or tool result bodies.
The timeline is always **partial**: the proxy cannot verify the
user-turn boundaries, when tools actually ran, or why the host stopped. Missing
captures and calls outside the search window can break a chain. Each mirror
response is an alternative on the primary’s history. Mirror tools never run.

### Optional: use verified host turn IDs

Use the session and turn IDs from a primary span (also shown in single-trace
reports when recorded). The selector searches across traces in one project:

```sh
python3 examples/mirror-review/mirror_review.py --project "$PROJECT_ID" \
  --whole-turn "$SESSION_ID" "$TURN_ID"
```

For local data, replace `--project "$PROJECT_ID"` with `--json-file path.json`.
Supply one normalized trace, or `{"traces": [...]}` containing normalized traces
from the **same project**. For historical calls without a turn ID, select known
primaries explicitly. This always reports a partial timeline:

```sh
python3 examples/mirror-review/mirror_review.py --project "$PROJECT_ID" \
  --timeline-span "$TRACE_A:$PRIMARY_A" --timeline-span "$TRACE_B:$PRIMARY_B"
```

Both commands start with metadata only. Append `--scan` to inspect selected
calls locally. `primary_proposal` and `mirror_proposal` on model decisions count
proposed tools and indicate visible text; neither is evidence a tool ran.
`tool_execution` is a host observation. A `result_seen_in` link identifies the
first later primary input that contains a result with that proposal’s call ID;
it does not establish tool success. Repeated history is counted once. The mirror
receives the primary’s history even after it offers text in place of another tool
call. The scan prints IDs and categories, not arguments, replies or result bodies.
Use the existing `--content-turn` workflow to inspect a particular pair.

`first_observed_divergence` lists the earliest comparable difference in visible
text or tool proposals; ties and undated candidates may yield multiple IDs. An
empty list can mean missing evidence. Check `coverage`, `gaps` and each call’s
capture states. A complete metadata timeline verifies the host boundary and
counts, not the quality of either answer; a scan can reveal additional gaps.
Events sort by timestamp, then trace/span ID for display. Actual parallel tools
are grouped only when the host identifies a shared dispatch batch.

### Optional: supply turn boundaries from a host

Switchyard normalizes `x-switchyard-turn-id` and the native Codex turn ID.
Session ID, task ID, the last model response, and clock proximity alone cannot
establish the user-turn boundary. Use a server build that exports the normalized
turn ID on primary spans. Hosts that only send session/turn headers can already
group calls; counts and the terminal reason will be unknown.

For a complete timeline, integrate `host_turn.py` **where the host owns the
tool loop**. It accepts your existing OpenTelemetry tracer; export host spans
to the same project as Switchyard. Keep one `HostTurn` per delivered message.
For example, these are the three hook points for a Python host:

```python
from host_turn import HostTurn

turn = HostTurn(tracer, session_id, turn_id=user_message_id)
# Before each logical model request; reuse these headers on transport retries.
headers = turn.request_headers()
# Around each actual tool dispatch. Use a fresh shared batch ID for parallel calls.
with turn.tool_span(call_id, parallel_batch=batch_id):
    result = await dispatch_tool(call)
# When the host hands control back, after pending work has settled:
turn.end("answer")
```

Pass `clarification`, `cancelled`, `limit`, or `error` on those exit paths.
The helper records no prompt, argument, result body, or exception message.
Other hosts can emit the same spans: tag `switchyard.user_turn` (start/end
times) and `switchyard.tool_execution` with `gen_ai.conversation.id` and
`switchyard.turn.id`. At turn end set `switchyard.turn.end_reason`, integer
`switchyard.turn.request_count` (distinct logical requests), and integer
`switchyard.turn.tool_count`. Tool spans carry `gen_ai.tool.call.id` and an
optional `switchyard.tool.parallel_batch`. Send `x-switchyard-session-id`,
`x-switchyard-turn-id`, and a distinct `x-switchyard-request-id` per logical
request. Never use one shared “current turn” for overlapping messages.

### Inspect individual calls

The default report is metadata-only. It counts attempts by status and lists
primary span IDs. If a primary has several attempts, its `mirror_alternatives`
list shows each target, attempt ID, and outcome, including attempts without a
model call. Single-attempt reports retain their existing flat layout. The
report includes model, usage, wall-clock span latency
(`latency_ms`), recorded cost (`cost`, when the backend provides pricing), and
capture omissions where recorded. `metrics` summarizes paired latency (count,
median, total) and recorded cost per role; unrecorded cost is omitted rather
than reported as zero. An omission can include its size in bytes on newer
Switchyard builds. A field marked `not_checked` is not known to be missing.

`comparison_coverage` groups paired calls by generation completion, separately
from attempt outcomes. A valid incomplete generation can have an `ok` attempt.
A missing terminal status is `unknown`, including on older traces. You can
inspect recorded output from those pairs, but comparisons require explicit
`completed` status on both sides.

Use `--scan` to check completed pairs' inputs and outputs locally and shortlist up to ten
turns worth inspecting. The shortlist prints span IDs and categories, not tool
names, arguments, prompts, or replies. It prioritizes turns where only one side
proposed a recognized file-changing tool, then cases where only one side called
any tool, then differences in tool sequence, arguments, or visible text. This
is a heuristic for selecting turns, not a quality score or a safety assessment.

```sh
python3 examples/mirror-review/mirror_review.py \
  --langfuse "$TRACE_ID_OR_URL" --project "$PROJECT_ID" --scan
```

The report counts pairs, verified inputs, and pairs with both outputs separately.
`comparable` counts completed pairs that meet both evidence checks; an individual
comparison can still be unverified, for example if tool arguments are malformed.
Input parity is checked from captured inputs, excluding only `model`. A mirror
success or matching span IDs alone do not count as verified parity.

`argument_counts` counts aligned proposals, including exact matches. For `edit`
the labels distinguish different file paths, different matched text in the
same file, and different replacement text for the same match. For `read`, they
distinguish file paths from ranges. Paths are compared as supplied; no file is
opened. Unknown tools or unrecognized arguments get a generic label. The scan
never prints the path or text values. Different tool sequences are not aligned.

`bucket_summary` groups comparable pairs by input token band (`small` < 16k,
`medium` 16k–64k, `large` >= 64k), turn stage (`initial` vs. `tool_followup`),
and action shape (`text_only`, `read_only_tools`, `file_edit`, `shell_or_exec`,
`other_tools`). Each bucket reports agreement counts, median latency, median
latency saved, and recorded cost totals.

## Track trends across reviews (opt-in)

Nothing is saved by default. To accumulate per-turn verdicts across traces, pass
`--ledger PATH --record-verdict VERDICT` (and optional `--reason-tag TAG`) when
inspecting a turn with `--content-turn`:

```sh
python3 examples/mirror-review/mirror_review.py \
  --langfuse "$TRACE_ID_OR_URL" --project "$PROJECT_ID" \
  --content-turn "$PRIMARY_SPAN_ID" \
  --ledger reviews.jsonl --record-verdict both_reasonable --reason-tag concise
```

A preference or `both_reasonable` requires a completed pair, matching captured
inputs except for `model`, and usable captured outputs. If the selected attempt
does not meet these conditions, you can still record `insufficient_evidence`.
The ledger stores only structured metadata, including evidence checks and the
verdict. Prompts, replies, and tool arguments are never written. Roll up trends with:

```sh
python3 examples/mirror-review/mirror_review.py --summarize-ledger reviews.jsonl
```

The summary keeps the latest record per primary and mirror pair. Different
alternatives for the same primary keep separate records. The acceptable rate is
the share of eligible judgments marked `mirror_preferred` or `both_reasonable`.
It is `null` when no judgments qualify. Older records without the needed
evidence remain readable but do not count toward the rate. A newer
`insufficient_evidence` record replaces an older judgment for that pair.

The summary reports ledgered statuses and exclusions separately from quality.
These counts cover recorded reviews, not all mirror traffic. Latency and
recorded cost are reported overall, by model pair, and by bucket.

## Inspect one turn

Use a primary span ID from the overview or shortlist:

```sh
python3 examples/mirror-review/mirror_review.py \
  --langfuse "$TRACE_ID_OR_URL" --project "$PROJECT_ID" \
  --content-turn "$PRIMARY_SPAN_ID"
```

For a primary with more than one alternative, add `--mirror-attempt SPAN_ID`
using its `mirror_attempt_id` from the overview or shortlist. Use the same
selection when recording a verdict for that alternative.

The selected report shows previews of differing text or tool proposals when
inputs match and both outputs are available. Long previews show an excerpt
near the first difference and are marked as truncated. Function arguments are
compared as parsed JSON. Each selected turn has a `review_question` identifying
the evidence to check. With permission, add `--context instruction` or
`--context tool-result` to show at most 1,024 characters from the latest user
instruction or tool result in the matching request. Tool results before the
latest user instruction are excluded. If the excerpt does not settle the
question, report what fact is missing for that turn. Judgments belong to the reviewer. Add
`--include-input` only if you want to print the full matching request body once.
Output previews and shared input can contain private code, prompts, and tool
results. Review sensitive content locally, or use a reviewer approved to see
that data. The CLI prints JSON to stdout and does not save it.

The CLI pairs spans by role and parent ID. A paired mirror can still lack
captured content. When reviewing a turn, judge whether the next action advances
the task, uses the shared context, and avoids unnecessary work or risk. Better
next-turn evidence does not tell you whether the mirror could finish the task.

## Local JSON and other backends

Run the same review on a normalized trace with `--json-file trace.json`. This is
a format for adapters and fixtures, not a raw Langfuse, Phoenix, or OTLP export.
An example with a complete pair:

```json
{
  "trace_id": "example-trace",
  "observations": [
    {"id": "p1", "name": "chat model-a", "attributes": {"switchyard.call_role": "primary", "switchyard.mirror.outcome": "admitted"}},
    {"id": "a1", "name": "switchyard.mirror", "parent_id": "p1", "attributes": {"switchyard.mirror.outcome": "ok"}},
    {"id": "m1", "name": "chat model-b", "parent_id": "a1", "attributes": {"switchyard.call_role": "mirror"}}
  ]
}
```

Observations can also carry `start_time` and `end_time` (ISO 8601), `cost`
(`input`, `output`, `total` numbers), flattened OTLP `attributes`,
`input` (the parsed Responses request object) and `output` (the parsed Responses
output array). An adapter for another backend, such as Phoenix, can map its spans
into this format without changing the pairing or review logic.

## Agents

From a Switchyard checkout in OpenCode V2, invoke `@mirror-review` with a trace
ID or URL. The skill starts with metadata and asks before inspecting content.
The CLI works from any directory when invoked by its path in the checkout.
