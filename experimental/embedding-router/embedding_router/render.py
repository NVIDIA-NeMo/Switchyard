# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Router input text.

``render`` is the only path from an agent's messages to the text a router reads, in
training and in serving. It must produce exactly the same text as the code the
checkpoint was trained with. It reads three message fields: ``role``, ``content``
and ``tool_calls``. It never emits the system prompt, the model that wrote a step,
costs, token counts, labels or hand-computed features.

The text is the task statement followed by the steps so far in order. A step is
what the agent ran and what came back::

    [TASK]
    <task statement>

    [STEP 1]
    COMMAND: <shell command>
    OUTPUT (exit 0):
    <output>

Tools other than a shell are shown as ``CALL <name>: <arguments>``. Assistant free
text is left out unless ``with_thoughts`` is set (an ablation), because writing
style can reveal which model wrote earlier steps.

Length is counted in tokens with the model's own tokenizer. A long output is clipped
in the middle. If the text is still over budget, the oldest steps are dropped first;
the task statement and the most recent step are always kept. ``render`` guarantees
``tokens <= budget_tokens``, so the model's own truncation never shortens the input.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Protocol

_PR = re.compile(r"<pr_description>(.*?)</pr_description>", re.S)
_RC = re.compile(r"<returncode>(-?\d+)</returncode>")
_OUT = re.compile(r"<output>\n?(.*?)\n?</output>", re.S)
_FAILED = re.compile(r"\n*Command exited with code (-?\d+)\s*$")   # how the pi agent reports a failed command
_SIMPLE_TOKEN = re.compile(r"\w+|[^\w\s]")
_MIN_OUTPUT_TOKENS = 16


@dataclass(frozen=True)
class RenderSettings:
    """Everything that decides the text. Saved next to every checkpoint."""

    budget_tokens: int
    last_steps: int | None = None   # keep only the most recent N steps; None = all that fit
    with_thoughts: bool = False     # ablation: keep the assistant's free text
    output_tokens: int = 1000       # clip for one tool output
    task_tokens: int = 2000         # clip for the task statement
    # Live agents that report only failed commands (pi): show a shell output with no exit
    # status as exit 0, as every training step shows one. No effect on the training data.
    assume_exit_zero: bool = False
    # Off by default (the text is then exactly as before). On: the shown steps are numbered from 1 and the line about dropped
    # steps carries no count, so the text holds no absolute step position (no "[STEP 78]", no "[77 earlier steps not shown]").
    relative_steps: bool = False
    # Off by default (the text is then exactly as before). On: every shown step header says which side wrote the step, "strong" or "weak"
    # (never a model name): "[STEP 3 strong]". ``render`` then needs ``authors`` (one side per step, or one side for all). With relative_steps off the
    # line about dropped steps adds how many of them were strong and how many weak.
    author_marks: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> RenderSettings:
        return cls(**data)


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...

    def clip_middle(self, text: str, limit: int) -> tuple[str, int]:
        """Return ``text`` cut to about ``limit`` tokens and the number of tokens dropped."""


def _join_clipped(text: str, spans: list[tuple[int, int]], limit: int) -> tuple[str, int]:
    head = limit // 2
    tail = limit - head
    dropped = len(spans) - limit
    start = text[: spans[head - 1][1]] if head else ""
    end = text[spans[len(spans) - tail][0]:] if tail else ""
    return f"{start}\n...[{dropped} tokens omitted]...\n{end}", dropped


class SimpleTokenCounter:
    """Word and punctuation tokens. For tests and CPU checks, not for training."""

    def count(self, text: str) -> int:
        return sum(1 for _ in _SIMPLE_TOKEN.finditer(text))

    def clip_middle(self, text: str, limit: int) -> tuple[str, int]:
        spans = [m.span() for m in _SIMPLE_TOKEN.finditer(text)]
        if len(spans) <= limit:
            return text, 0
        return _join_clipped(text, spans, limit)


class HFTokenCounter:
    """Counts with the model's own tokenizer, without special tokens.

    Takes a Hugging Face fast tokenizer or a ``tokenizers.Tokenizer``. It works on a
    private copy with truncation and padding off, so nothing the model code sets on
    its tokenizer can shorten what is counted here.
    """

    def __init__(self, tokenizer):
        from tokenizers import Tokenizer

        backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
        self._tokenizer = Tokenizer.from_str(backend.to_str())
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def clip_middle(self, text: str, limit: int) -> tuple[str, int]:
        spans = self._tokenizer.encode(text, add_special_tokens=False).offsets
        if len(spans) <= limit:
            return text, 0
        return _join_clipped(text, spans, limit)


@dataclass(frozen=True)
class Call:
    name: str
    arguments: object   # parsed JSON arguments, or the raw string when they do not parse


@dataclass(frozen=True)
class Step:
    """One model call already in the conversation and what came back."""

    thought: str
    calls: tuple[Call, ...]
    outputs: tuple[tuple[str, int | None], ...]   # (text, exit code or None)
    notes: tuple[str, ...]                        # user messages that arrived after this step


@dataclass(frozen=True)
class Transcript:
    task: str
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class Rendered:
    text: str
    tokens: int
    steps_total: int
    steps_kept: int
    outputs_clipped: int
    task_clipped: bool


def _text(content) -> str:
    """Message content as text: a string, or the text parts of a list of parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"):
            parts.append(str(part.get("text", "")))
    return "\n".join(parts)


def _calls(message: dict) -> tuple[Call, ...]:
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        raw = function.get("arguments", "")
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            arguments = raw
        calls.append(Call(name=str(function.get("name", "")), arguments=arguments))
    content = message.get("content")
    if isinstance(content, list):   # Anthropic-style tool_use parts
        for part in content:
            if isinstance(part, dict) and part.get("type") == "tool_use":
                calls.append(Call(name=str(part.get("name", "")), arguments=part.get("input")))
    return tuple(calls)


def _tool_output(content) -> tuple[str, int | None]:
    text = _text(content)
    rc = _RC.search(text)
    out = _OUT.search(text)
    if rc is None:
        failed = _FAILED.search(text)
        if failed:   # trailing "Command exited with code N": take N as the exit code, drop the line
            return text[: failed.start()], int(failed.group(1))
    return (out.group(1) if out else text), (int(rc.group(1)) if rc else None)


def parse(messages: list[dict]) -> Transcript:
    """Group messages into the task and the steps, reading only role/content/tool_calls."""
    task_parts: list[str] = []
    steps: list[Step] = []
    current: dict | None = None

    def close() -> None:
        nonlocal current
        if current is not None:
            steps.append(Step(current["thought"], current["calls"], tuple(current["outputs"]), tuple(current["notes"])))
            current = None

    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "assistant":
            close()
            current = {"thought": _text(content).strip(), "calls": _calls(message), "outputs": [], "notes": []}
        elif role == "tool":
            if current is not None:
                current["outputs"].append(_tool_output(content))
        elif role == "user":
            results = [p for p in content if isinstance(p, dict) and p.get("type") == "tool_result"] \
                if isinstance(content, list) else []
            if current is not None:
                current["outputs"].extend(_tool_output(p.get("content")) for p in results)
            text = _text(content).strip()
            if not text:
                continue
            if current is None and not steps:
                match = _PR.search(text)
                task_parts.append((match.group(1) if match else text).strip())
            elif current is not None:
                current["notes"].append(text)
        # system and any other role: never rendered
    close()
    return Transcript(task="\n\n".join(task_parts), steps=tuple(steps))


def _render_call(call: Call) -> str:
    arguments = call.arguments
    if isinstance(arguments, dict) and isinstance(arguments.get("command"), str):
        return f"COMMAND: {arguments['command']}"
    shown = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    return f"CALL {call.name}: {shown}"


def _render_step(index: int, step: Step, settings: RenderSettings, counter: TokenCounter,
                 output_tokens: int, author: str | None = None) -> tuple[str, int]:
    """One step as text and the number of outputs that were clipped."""
    lines = [f"[STEP {index} {author}]" if author else f"[STEP {index}]"]
    clipped = 0
    if settings.with_thoughts and step.thought:
        lines.append(f"THOUGHT: {step.thought}")
    for position, call in enumerate(step.calls):
        shown = _render_call(call)
        lines.append(shown)
        if position < len(step.outputs):
            output, rc = step.outputs[position]
            if rc is None and settings.assume_exit_zero and shown.startswith("COMMAND: "):
                rc = 0
            output, dropped = counter.clip_middle(output, output_tokens)
            clipped += dropped > 0
            lines.append(f"OUTPUT (exit {rc}):" if rc is not None else "OUTPUT:")
            lines.append(output)
    for output, rc in step.outputs[len(step.calls):]:   # results with no matching call
        output, dropped = counter.clip_middle(output, output_tokens)
        clipped += dropped > 0
        lines.append(f"OUTPUT (exit {rc}):" if rc is not None else "OUTPUT:")
        lines.append(output)
    for note in step.notes:
        note, dropped = counter.clip_middle(note, output_tokens)
        clipped += dropped > 0
        lines.append(f"USER: {note}")
    return "\n".join(lines), clipped


_STEP_HEADER = re.compile(r"\[STEP \d+( [a-z]+)?\]")


def _assemble(header: str, omitted: int, blocks: list[str], relative: bool = False, dropped_authors: list[str] | None = None) -> str:
    parts = [header]
    if relative:
        if omitted:
            parts.append("[earlier steps not shown]")
        renumbered = []
        for k, block in enumerate(blocks):
            m = _STEP_HEADER.match(block) if block.startswith("[STEP ") else None
            renumbered.append(f"[STEP {k + 1}{m.group(1) or ''}]" + block[m.end():] if m else block)
        blocks = renumbered
    elif omitted:
        counts = ""
        if dropped_authors is not None:
            counts = f": {dropped_authors.count('strong')} strong, {dropped_authors.count('weak')} weak"
        parts.append(f"[{omitted} earlier step{'s' if omitted != 1 else ''} not shown{counts}]")
    return "\n\n".join(parts + blocks)


def _side_list(authors, n: int) -> list[str] | None:
    if authors is None:
        raise ValueError("author_marks is on: pass authors (one side per step, or one side for all)")
    sides = [authors] * n if isinstance(authors, str) else list(authors)
    if len(sides) != n or any(a not in ("strong", "weak") for a in sides):
        raise ValueError(f"authors must be 'strong' or 'weak', one per step ({n} steps), got {sides!r}")
    return sides


def render(messages: list[dict], settings: RenderSettings, counter: TokenCounter, authors=None) -> Rendered:
    """Messages -> router input text within ``settings.budget_tokens``. ``authors`` is used only with ``author_marks``:
    a list with the side ("strong" or "weak") of every step, or one side for all of them."""
    transcript = parse(messages)
    budget = settings.budget_tokens
    task, task_dropped = counter.clip_middle(transcript.task, min(settings.task_tokens, max(budget // 2, 1)))
    header = f"[TASK]\n{task}"

    total = len(transcript.steps)
    first = max(0, total - settings.last_steps) if settings.last_steps is not None else 0
    sides = _side_list(authors, total) if settings.author_marks and total else None   # a state with no step has nothing to mark
    rendered = [_render_step(i + 1, transcript.steps[i], settings, counter, settings.output_tokens, sides[i] if sides else None)
                for i in range(first, total)]
    blocks = [text for text, _ in rendered]
    clipped = [n for _, n in rendered]
    sizes = [counter.count(block) + 4 for block in blocks]   # +4: separators and merge slack
    used = counter.count(header) + 12 + sum(sizes)            # +12: the "not shown" line

    # Oldest steps go first; the most recent step always stays.
    while len(blocks) > 1 and used > budget:
        used -= sizes.pop(0)
        blocks.pop(0)
        clipped.pop(0)

    # One step left and still too long: clip its outputs harder, then the step itself.
    output_tokens = settings.output_tokens
    text = _assemble(header, total - len(blocks), blocks, settings.relative_steps, sides[: total - len(blocks)] if sides else None)
    tokens = counter.count(text)
    while tokens > budget and blocks:
        if len(blocks) > 1:
            blocks.pop(0)
            clipped.pop(0)
        elif output_tokens > _MIN_OUTPUT_TOKENS:
            output_tokens = max(_MIN_OUTPUT_TOKENS, output_tokens // 2)
            blocks[0], clipped[0] = _render_step(total, transcript.steps[-1], settings, counter, output_tokens, sides[-1] if sides else None)
        else:
            room = budget - counter.count(_assemble(header, total - 1, [], settings.relative_steps, sides[: total - 1] if sides else None)) - 16
            blocks[0], _ = counter.clip_middle(blocks[0], max(room, _MIN_OUTPUT_TOKENS))
            clipped[0] = max(clipped[0], 1)
            text = _assemble(header, total - len(blocks), blocks, settings.relative_steps, sides[: total - len(blocks)] if sides else None)
            tokens = counter.count(text)
            break
        text = _assemble(header, total - len(blocks), blocks, settings.relative_steps, sides[: total - len(blocks)] if sides else None)
        tokens = counter.count(text)

    if tokens > budget:
        raise ValueError(f"rendered text is {tokens} tokens, over the budget of {budget}")
    return Rendered(text=text, tokens=tokens, steps_total=total, steps_kept=len(blocks),
                    outputs_clipped=sum(clipped), task_clipped=task_dropped > 0)
