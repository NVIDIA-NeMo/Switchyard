# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay one recorded Stage session with the cache-aware check off or at a limit."""

import math
import random
import sys
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping
from statistics import median
from typing import Any, NamedTuple, TypedDict

# Stage histories and replay results use the JSON field names from the recording.
Row = dict[str, Any]
Prices = Mapping[str, Mapping[str, float]]
HitKey = tuple[str, str, int]


class Measurements(TypedDict):
    hit_rate: dict[HitKey, float]
    write_share: dict[str, float]
    size_ratio: float


def usable(session: Row) -> Iterator[tuple[int, Row]]:
    """Yield each call that has a serving model and usage, with its index in the recording."""
    for index, call in enumerate(session["calls"]):
        if call["model"] and call.get("usage"):
            yield index, call


def _bucket(seconds: float) -> int:
    return (seconds > 300) + (seconds > 1800)


def _ratio(prompt: int, previous: int, to_capable: bool) -> float | None:
    capable, efficient = (prompt, previous) if to_capable else (previous, prompt)
    if not efficient:
        return None
    ratio = capable / efficient
    return ratio if 0.3 <= ratio <= 1.5 else None


def measure(sessions: Iterable[Row], capable: str) -> Measurements:
    """Measure the rates that the replay uses to estimate cache use.

    `hit_rate` is the share of the prompt that a call reads from its cache, by stay or
    return, model, and time since the model's previous call. `write_share` is each model's
    cache writes per prompt token that is not read from the cache. `size_ratio` is the
    median ratio of the capable model's prompt tokens to the efficient model's at the
    recorded switches.
    """
    hits: dict[HitKey, list[int]] = defaultdict(lambda: [0, 0])
    writes: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    ratios = []
    for session in sessions:
        last: dict[str, tuple[int, float]] = {}
        previous = None
        for _, call in usable(session):
            model, usage, time = call["model"], call["usage"], call["t"]
            prompt = usage["input"]
            if model in last:
                previous_size, previous_time = last[model]
                kind = "stay" if previous == model else "return"
                total = hits[kind, model, _bucket(time - previous_time)]
                total[0] += usage["cached"]
                total[1] += min(prompt, previous_size)
            if previous is not None and model != previous:
                ratio = _ratio(prompt, last[previous][0], model == capable)
                if ratio is not None:
                    ratios.append(ratio)
            total = writes[model]
            total[0] += usage["written"]
            total[1] += prompt - usage["cached"]
            last[model] = prompt, time
            previous = model
    if not ratios:
        raise ValueError(
            "cannot measure the ratio of the two models' prompt sizes: the selected histories "
            "have no switch between models with a ratio from 0.3 to 1.5"
        )
    return {
        "hit_rate": {key: read / seen for key, (read, seen) in hits.items() if seen},
        "write_share": {
            model: written / fresh for model, (written, fresh) in writes.items() if fresh
        },
        "size_ratio": median(ratios),
    }


def _round(tokens: float) -> int:
    # Stage's Rust code rounds half a token up. Python's round() would round it to the
    # nearest even number.
    return math.floor(tokens + 0.5)


def _cost(rates: Mapping[str, float], prompt: int, cached: int, written: int, output: int) -> float:
    return (
        (prompt - cached - written) * rates["input"]
        + written * rates["cache_write"]
        + cached * rates["cache_read"]
        + output * rates["output"]
    ) / 1e6


def bill(prices: Prices, calls: Iterable[Row]) -> float:
    """Return the cost of the replayed calls in USD, at each serving model's prices."""
    return sum(
        _cost(prices[call["model"]], call["input"], call["cached"], call["written"], call["output"])
        for call in calls
    )


class _Prediction(NamedTuple):
    prompt: int
    cached: int
    written: int
    output: int


class _Samples:
    """Keep one model's recent samples, as Stage's usage predictor does.

    The samples are 32 reply sizes, 8 stays and 8 returns.
    """

    def __init__(self) -> None:
        self.outputs: deque[float] = deque(maxlen=32)
        self.stays: deque[Row] = deque(maxlen=8)
        self.returns: deque[Row] = deque(maxlen=8)

    def record(self, call: Row, seen: bool, stayed: bool) -> None:
        if call["input"]:
            self.outputs.append(float(call["output"]))
            if seen:
                (self.stays if stayed else self.returns).append(call)

    def predict(self, prompt: int, staying: bool) -> _Prediction | None:
        recent = self.stays if staying else self.returns
        if not prompt or len(self.outputs) < 3 or len(recent) < 2:
            return None
        # Divide total cache tokens by total prompt tokens, so a large prompt counts for
        # more than a small one.
        total = sum(call["input"] for call in recent)
        cached = min(prompt, _round(prompt * sum(call["cached"] for call in recent) / total))
        written = _round(prompt * sum(call["written"] for call in recent) / total)
        return _Prediction(
            prompt, cached, min(prompt - cached, written), _round(median(self.outputs))
        )


def _prompt_for(model: str, recorded: str, prompt: int, capable: str, ratio: float) -> int:
    if model == recorded:
        return prompt
    scale = ratio if model == capable else 1 / ratio
    return max(_round(prompt * scale), 1)


def _blocked(
    prices: Prices, current: str, pick: str, stay: _Prediction, move: _Prediction, limit: float
) -> bool:
    """Return whether Stage's rule blocks the switch.

    The rule blocks a switch that costs more than staying and has a cache penalty above
    the limit.
    """
    stay_usd = _cost(prices[current], *stay)
    switch_usd = _cost(prices[pick], *move)
    # The cache penalty is the switch's cost divided by the cost of the stay's tokens at
    # the pick's rates. Comparing USD amounts avoids a division by zero. The tolerance
    # lets a switch through when only floating-point rounding puts it above the limit.
    allowed = max(stay_usd, limit * _cost(prices[pick], *stay))
    return switch_usd - allowed > 4.0 * sys.float_info.epsilon * switch_usd


def replay(
    session: Row,
    prices: Prices,
    models: Mapping[str, str],
    limit: float | None,
    measured: Measurements,
    drop: float = 0.0,
    rescue: float = 0.0,
    rebill_from: int | None = None,
) -> tuple[list[Row], list[Row], int | None]:
    """Replay one session.

    Return the replayed calls, one entry for each switch that the check priced, and the
    index of the first call whose cache use is estimated.

    A limit of None turns the check off. Calls before the first blocked switch keep their
    recorded cache use. From that call on, the replay estimates cache reads and writes
    from the models that served the replayed calls. With the check off, rebill_from
    applies the same estimate to the recorded routing from that index on. sweep_cache
    compares that bill with the limit's bill, so the difference comes only from the
    changed routing.
    """
    capable = models["capable"]
    history: list[Row] = []
    quotes: list[Row] = []
    last: dict[str, tuple[int, float]] = {}
    samples: dict[str, _Samples] = defaultdict(_Samples)
    recent_ratios: deque[float] = deque(maxlen=5)
    ratio = measured["size_ratio"]
    previous_target = previous_pick = current = None
    previous_prompt = 0
    blocked_segment = sticky = dropped = False
    for index, recorded in usable(session):
        target, pick = recorded["target"], recorded["model"]
        usage, time = recorded["usage"], recorded["t"]
        prompt = usage["input"]
        served = pick
        if limit is not None:
            starts_segment = target == "capable" and previous_target != "capable"
            change = prompt / max(previous_prompt, 1)
            if previous_pick is not None and pick != previous_pick:
                observed = _ratio(prompt, previous_prompt, pick == capable)
                if observed is not None:
                    recent_ratios.append(observed)
                    ratio = median(recent_ratios)
                # To detect a compaction, convert the prompt with the ratio measured across
                # all sessions. To convert a prompt for pricing, use the median of this
                # session's five most recent switches.
                if pick == capable:
                    change /= measured["size_ratio"]
                else:
                    change *= measured["size_ratio"]
            if target != "capable":
                blocked_segment = sticky = dropped = False
            elif previous_pick is not None and change < 0.5:
                sticky = True
            if current is not None and pick != current:
                forced = (
                    models[target] != pick or sticky or (starts_segment and recorded["conf"] == 1)
                )
                if blocked_segment and not forced and not dropped:
                    # Seed the draw with the session ID and the call index, so every limit
                    # gets the same drop and rescue draws.
                    roll = random.Random(f"{session['session']}:{index}").random()
                    forced = roll < rescue
                    dropped = not forced and roll < rescue + drop
                # A drop keeps the call on the current model, unless a hard override
                # forces the move.
                if dropped and not forced:
                    served = current
                elif not forced:
                    stay = samples[current].predict(
                        _prompt_for(current, pick, prompt, capable, ratio), True
                    )
                    move = samples[pick].predict(prompt, False)
                    if stay is not None and move is not None:
                        blocked = _blocked(prices, current, pick, stay, move, limit)
                        direction = "escalation" if pick == capable else "handback"
                        quotes.append({"direction": direction, "blocked": blocked})
                        if blocked:
                            served = current
                if served == current:
                    if rebill_from is None:
                        rebill_from = index
                    blocked_segment = pick == capable
            previous_target, previous_pick, previous_prompt = target, pick, prompt

        if rebill_from is not None and index >= rebill_from:
            prompt = _prompt_for(served, pick, prompt, capable, ratio)
            cached = 0
            if served in last:
                previous_size, previous_time = last[served]
                kind = "stay" if served == current else "return"
                bucket = _bucket(time - previous_time)
                rates = measured["hit_rate"]
                rate = rates.get((kind, served, bucket), rates.get(("return", served, bucket), 0.0))
                cached = min(prompt, _round(min(prompt, previous_size) * rate))
            written = _round((prompt - cached) * measured["write_share"].get(served, 0.0))
        else:
            cached, written = usage["cached"], usage["written"]
        call = {
            "model": served,
            "recorded_model": pick,
            "input": prompt,
            "cached": cached,
            "written": written,
            "output": usage["output"],
        }
        history.append(call)
        if limit is not None:
            samples[served].record(call, served in last, served == current)
        last[served] = prompt, time
        current = served
    return history, quotes, rebill_from
