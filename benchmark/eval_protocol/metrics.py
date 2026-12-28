# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn per-trial results into a routing evaluation `Report`.

Each benchmark gets a panel of cost/score points: single models, pass@k,
random mixes of two models, the look-ahead and cross-fit oracles, and
routing strategies. An `ALL_BENCHMARKS` panel weights every benchmark
equally. Model runs on a task are aligned by the order of their run numbers.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

from benchmark.eval_protocol.schema import (
    ALL_BENCHMARKS,
    HeadroomRow,
    PairedDeltaRow,
    Panel,
    Point,
    PointGroup,
    Report,
    RequestCosts,
    Setup,
    SpendRow,
    Trial,
)

_NO_CHOICE_GROUPS = frozenset({"model", "pass_at_k", "random_mix"})


@dataclass(frozen=True)
class _Runs:
    """One arm's runs on one task, in run order."""

    scores: tuple[float, ...]
    costs: tuple[float | None, ...]
    mean_score: float
    mean_cost: float | None


@dataclass(frozen=True)
class _Series:
    """Per-task values behind one point, in task order."""

    label: str
    group: PointGroup
    scores: tuple[float, ...]
    costs: tuple[float | None, ...]
    runs: int | None = None
    with_se: bool = False

    def point(self) -> Point:
        return Point(
            label=self.label,
            group=self.group,
            score=_mean(self.scores),
            cost_usd=_mean_cost(self.costs),
            score_se=_se(self.scores) if self.with_se else None,
            runs=self.runs,
        )


@dataclass(frozen=True)
class _Benchmark:
    name: str
    tasks: tuple[str, ...]
    models: dict[str, tuple[_Runs, ...]]
    strategies: dict[str, tuple[_Runs, ...]]
    spend: dict[str, dict[str, float]]


@dataclass(frozen=True)
class _Scope:
    """One panel and the benchmarks it averages."""

    panel: Panel
    benchmarks: tuple[_Benchmark, ...]
    series: tuple[Mapping[str, _Series], ...]

    def points(self) -> dict[str, Point]:
        return {point.label: point for point in self.panel.points}


def build_report(
    setup: Setup, trials: Sequence[Trial], request_costs: Sequence[RequestCosts] = ()
) -> Report:
    """Calculate one report only after accounting for every declared attempt."""
    _validate_trials(setup, trials)
    _validate_arms(setup)
    seen = set()
    for row in request_costs:
        key = (row.benchmark, row.arm)
        if key in seen or row.benchmark not in setup.benchmarks or row.arm not in setup.arms:
            raise ValueError(f"unexpected or duplicate request cost summary: {key!r}")
        seen.add(key)
        if any(type(n) is not int or n < 0 for n in (row.priced_requests, row.missing_requests)):
            raise ValueError(f"invalid request counts: {key!r}")
        subtotal = row.observed_usd
        if (subtotal is None) != (row.priced_requests == 0) or (
            subtotal is not None
            and (type(subtotal) not in (int, float) or not math.isfinite(subtotal) or subtotal < 0)
        ):
            raise ValueError(f"invalid observed request cost: {key!r}")
        if row.missing_requests and all(
            trial.cost_usd is not None for trial in trials if (trial.benchmark, trial.arm) == key
        ):
            raise ValueError(f"missing request costs contradict complete trial costs: {key!r}")
    benchmarks = _load_benchmarks(setup, trials)
    k = len(setup.repeats)

    mix = None
    if setup.frontier_model is not None and setup.efficient_model is not None:
        mix = (setup.frontier_model, setup.efficient_model, (0.3, 0.5, 0.7))
    scopes = [_benchmark_scope(benchmark, k, mix) for benchmark in benchmarks]
    scopes.append(_all_scope(scopes))

    return Report(
        setup=setup,
        runs_per_arm=k,
        benchmarks=tuple(benchmark.name for benchmark in benchmarks),
        panels=tuple(scope.panel for scope in scopes),
        headroom=tuple(_headroom(scope, k) for scope in scopes),
        spend=tuple(row for scope in scopes for row in _spend_rows(scope)),
        paired=tuple(row for scope in scopes for row in _paired_rows(scope, setup.reference)),
        request_costs=tuple(sorted(request_costs, key=lambda row: (row.benchmark, row.arm))),
    )


def _validate_trials(setup: Setup, trials: Sequence[Trial]) -> None:
    expected = {
        (name, task, arm, run)
        for name, tasks in setup.benchmarks.items()
        for task in tasks
        for arm in setup.arms
        for run in setup.repeats
    }
    seen: set[tuple[str, str, str, int]] = set()
    for trial in trials:
        key = (trial.benchmark, trial.task_id, trial.arm, trial.run)
        if type(trial.run) is not int or key not in expected:
            raise ValueError(f"unexpected trial {key!r}")
        if key in seen:
            raise ValueError(f"duplicate trial {key!r}")
        seen.add(key)
        if type(trial.score) not in (int, float) or not 0.0 <= trial.score <= 1.0:
            raise ValueError(f"score {trial.score!r} is outside [0, 1] for trial {key!r}")
        if trial.kind != setup.arms[trial.arm]:
            raise ValueError(f"wrong arm kind for trial {key!r}")
        if trial.status not in ("scored", "failed") or (
            trial.status == "failed" and trial.score != 0
        ):
            raise ValueError(f"trial {key!r}: expected scored or failed; failures must score zero")
        if not isinstance(trial.cost_by_model, Mapping):
            raise ValueError(f"invalid cost breakdown for trial {key!r}")
        costs = list(trial.cost_by_model.values())
        if trial.cost_usd is not None:
            costs.append(trial.cost_usd)
        if any(
            type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0 for cost in costs
        ):
            raise ValueError(f"invalid USD cost for trial {key!r}")
    if missing := expected - seen:
        raise ValueError(
            f"incomplete comparison: missing {len(missing)} trial(s), including {min(missing)!r}"
        )


def _validate_arms(setup: Setup) -> None:
    kinds = setup.arms
    frontier_model, efficient_model, reference = (
        setup.frontier_model,
        setup.efficient_model,
        setup.reference,
    )
    for name in (frontier_model, efficient_model, reference):
        if name is not None and name not in kinds:
            raise ValueError(f"unknown arm {name!r}")
    if (frontier_model is None) != (efficient_model is None):
        raise ValueError("frontier_model and efficient_model must be given together")
    for name in (frontier_model, efficient_model):
        if name is not None and kinds[name] != "model":
            raise ValueError(f"random mixes need model arms; {name!r} is a strategy")


def _load_benchmarks(setup: Setup, trials: Sequence[Trial]) -> list[_Benchmark]:
    grouped: dict[str, dict[str, dict[str, list[Trial]]]] = {}
    for trial in trials:
        by_arm = grouped.setdefault(trial.benchmark, {})
        by_arm.setdefault(trial.arm, {}).setdefault(trial.task_id, []).append(trial)

    benchmarks: list[_Benchmark] = []
    for name in sorted(grouped):
        by_arm = grouped[name]
        tasks = tuple(sorted(setup.benchmarks[name]))
        model_runs: dict[str, tuple[_Runs, ...]] = {}
        strategy_runs: dict[str, tuple[_Runs, ...]] = {}
        spend: dict[str, dict[str, float]] = {}
        for arm in sorted(by_arm):
            by_task = by_arm[arm]
            runs = tuple(_runs(by_task[task]) for task in tasks)
            if setup.arms[arm] == "model":
                model_runs[arm] = runs
                continue
            strategy_runs[arm] = runs
            split = _spend_by_model(by_task, tasks)
            if split:
                spend[arm] = split
        benchmarks.append(_Benchmark(name, tasks, model_runs, strategy_runs, spend))

    return benchmarks


def _runs(trials: Sequence[Trial]) -> _Runs:
    ordered = sorted(trials, key=lambda trial: trial.run)
    scores = tuple(trial.score for trial in ordered)
    costs = tuple(trial.cost_usd for trial in ordered)
    return _Runs(scores, costs, _mean(scores), _mean_cost(costs))


def _spend_by_model(
    by_task: Mapping[str, Sequence[Trial]], tasks: Sequence[str]
) -> dict[str, float]:
    """Mean cost per task by serving model. Each task's runs are averaged first."""
    totals: dict[str, float] = {}
    for task in tasks:
        runs = by_task[task]
        for trial in sorted(runs, key=lambda trial: trial.run):
            if trial.cost_usd is None or not math.isclose(
                math.fsum(trial.cost_by_model.values()), trial.cost_usd
            ):
                return {}
            for model, cost in trial.cost_by_model.items():
                totals[model] = totals.get(model, 0.0) + cost / len(runs)
    return {model: totals[model] / len(tasks) for model in sorted(totals)}


def _benchmark_scope(
    benchmark: _Benchmark, k: int, mix: tuple[str, str, Sequence[float]] | None
) -> _Scope:
    series = [_arm_series(model, "model", runs, k) for model, runs in benchmark.models.items()]
    series += [
        _pass_at(model, runs, j, k)
        for model, runs in benchmark.models.items()
        for j in range(2, k + 1)
    ]
    if mix is not None:
        frontier, efficient, shares = mix
        by_label = {item.label: item for item in series}
        series += [_mix(by_label[frontier], by_label[efficient], share) for share in shares]
    series += _oracles(benchmark.models, k)
    series += [
        _arm_series(arm, "strategy", runs, None) for arm, runs in benchmark.strategies.items()
    ]
    points = tuple(item.point() for item in series)
    if len({point.label for point in points}) != len(points):
        raise ValueError(f"{benchmark.name}: arm name collides with a generated metric label")
    panel = Panel(benchmark.name, len(benchmark.tasks), points, _frontier(points))
    return _Scope(panel, (benchmark,), ({item.label: item for item in series},))


def _arm_series(label: str, group: PointGroup, runs: Sequence[_Runs], k: int | None) -> _Series:
    return _Series(
        label,
        group,
        tuple(task.mean_score for task in runs),
        tuple(task.mean_cost for task in runs),
        runs=k,
        with_se=True,
    )


def _pass_at(model: str, runs: Sequence[_Runs], j: int, k: int) -> _Series:
    """Expected best of j runs drawn without replacement from the k runs."""
    draws = math.comb(k, j)
    # With scores sorted ascending, run i (0-based) is the best of a draw in
    # C(i, j - 1) of the C(k, j) draws.
    scores = tuple(
        sum(score * math.comb(i, j - 1) for i, score in enumerate(sorted(task.scores))) / draws
        for task in runs
    )
    costs = tuple(_scaled(task.mean_cost, j) for task in runs)
    return _Series(f"{model} pass@{j}", "pass_at_k", scores, costs, runs=j)


def _mix(frontier: _Series, efficient: _Series, share: float) -> _Series:
    rest = 1.0 - share
    scores = tuple(
        share * f + rest * e for f, e in zip(frontier.scores, efficient.scores, strict=True)
    )
    costs = tuple(
        None if f is None or e is None else share * f + rest * e
        for f, e in zip(frontier.costs, efficient.costs, strict=True)
    )
    label = f"Random {round(100 * share)}/{round(100 * rest)}"
    return _Series(label, "random_mix", scores, costs)


def _oracles(models: Mapping[str, Sequence[_Runs]], k: int) -> list[_Series]:
    # Each entry holds every model's runs on one task, in arm name order.
    tasks = list(zip(*models.values(), strict=True))
    series: list[_Series] = []
    for j in sorted({1, k}):
        values = [_look_ahead_task(task, k, j) for task in tasks]
        series.append(
            _Series(
                f"Look-ahead, {_count(j, 'run')}",
                "look_ahead_oracle",
                tuple(score for score, _ in values),
                tuple(cost for _, cost in values),
                runs=j,
            )
        )
    for j in range(1, k):
        values = [_cross_fit_task(task, k, j) for task in tasks]
        series.append(
            _Series(
                f"Cross-fit, {_count(j, 'prior run')}",
                "cross_fit_oracle",
                tuple(score for score, _ in values),
                tuple(cost for _, cost in values),
                runs=j,
            )
        )
    return series


def _look_ahead_task(task: Sequence[_Runs], k: int, j: int) -> tuple[float, float | None]:
    """Pick and grade on the same j runs, averaged over every subset of j runs."""
    subsets = list(combinations(range(k), j))
    score = 0.0
    cost: float | None = 0.0
    for subset in subsets:
        _, picked_score, picked_cost = _pick(task, subset)
        score += picked_score
        cost = _add(cost, picked_cost)
    return score / len(subsets), _scaled(cost, 1 / len(subsets))


def _cross_fit_task(task: Sequence[_Runs], k: int, j: int) -> tuple[float, float | None]:
    """Pick on j prior runs and grade on one held-out run.

    Averages over every held-out run and every subset of j other runs.
    """
    score = 0.0
    cost: float | None = 0.0
    count = 0
    for held_out in range(k):
        others = [run for run in range(k) if run != held_out]
        for subset in combinations(others, j):
            chosen, _, _ = _pick(task, subset)
            score += chosen.scores[held_out]
            cost = _add(cost, chosen.costs[held_out])
            count += 1
    return score / count, _scaled(cost, 1 / count)


def _pick(task: Sequence[_Runs], subset: Sequence[int]) -> tuple[_Runs, float, float | None]:
    """Model with the best mean score over `subset`; ties go to the cheaper one.

    `task` is in arm name order and `min` keeps the first of equal keys, so a
    full tie goes to the first name.
    """
    candidates = [
        (runs, _mean([runs.scores[i] for i in subset]), _mean_cost(runs.costs[i] for i in subset))
        for runs in task
    ]
    return min(candidates, key=lambda item: (-item[1], _cost_key(item[2])))


def _frontier(points: Sequence[Point]) -> tuple[Point, ...]:
    """Rising part of the upper concave hull of the no-choice points.

    Random mixing can reach any point on a segment between two points, so
    the hull is taken in linear cost.
    """
    candidates: list[tuple[float, float, Point]] = []
    for point in points:
        if point.group in _NO_CHOICE_GROUPS and point.cost_usd is not None:
            candidates.append((point.cost_usd, point.score, point))
    candidates.sort(key=lambda item: (item[0], -item[1]))
    hull: list[tuple[float, float, Point]] = []
    for vertex in candidates:
        if hull and hull[-1][0] == vertex[0]:
            continue  # Same cost as the last vertex, which has the higher score.
        while len(hull) >= 2 and _not_below(hull[-2], hull[-1], vertex):
            hull.pop()
        hull.append(vertex)
    if not hull:
        return ()
    top = max(range(len(hull)), key=lambda i: hull[i][1])
    return tuple(vertex[2] for vertex in hull[: top + 1])


def _not_below(
    left: tuple[float, float, Point],
    middle: tuple[float, float, Point],
    right: tuple[float, float, Point],
) -> bool:
    """True when `middle` lies on or below the segment from `left` to `right`."""
    cross = (middle[0] - left[0]) * (right[1] - left[1]) - (middle[1] - left[1]) * (
        right[0] - left[0]
    )
    return cross >= 0


def _all_scope(scopes: Sequence[_Scope]) -> _Scope:
    """Average the benchmark panels with equal weight.

    Only points present in every benchmark are kept.
    """
    by_label = [scope.points() for scope in scopes]
    points = tuple(
        _combine([labels[point.label] for labels in by_label])
        for point in scopes[0].panel.points
        if all(point.label in labels for labels in by_label)
    )
    tasks = sum(scope.panel.tasks for scope in scopes)
    panel = Panel(ALL_BENCHMARKS, tasks, points, _frontier(points))
    return _Scope(
        panel,
        tuple(benchmark for scope in scopes for benchmark in scope.benchmarks),
        tuple(series for scope in scopes for series in scope.series),
    )


def _combine(points: Sequence[Point]) -> Point:
    first = points[0]
    return Point(
        label=first.label,
        group=first.group,
        score=_mean([point.score for point in points]),
        cost_usd=_mean_cost(point.cost_usd for point in points),
        score_se=_combined_se([point.score_se for point in points]),
        runs=first.runs,
    )


def _headroom(scope: _Scope, k: int) -> HeadroomRow:
    points = scope.points()
    best = min(
        (point for point in scope.panel.points if point.group == "model"),
        key=lambda point: (-point.score, _cost_key(point.cost_usd), point.label),
    )
    cross_fit_gain = cross_fit_se = None
    if k > 1:
        cross_fit = f"Cross-fit, {_count(k - 1, 'prior run')}"
        cross_fit_gain = points[cross_fit].score - best.score
        cross_fit_se = _combined_se([
            _se(_diff(series[cross_fit].scores, series[best.label].scores))
            for series in scope.series
        ])
    return HeadroomRow(
        benchmark=scope.panel.benchmark,
        best_single=best.label,
        look_ahead_1=points["Look-ahead, 1 run"].score - best.score,
        look_ahead_k=points[f"Look-ahead, {_count(k, 'run')}"].score - best.score,
        cross_fit=cross_fit_gain,
        cross_fit_se=cross_fit_se,
    )


def _spend_rows(scope: _Scope) -> list[SpendRow]:
    rows: list[SpendRow] = []
    for point in scope.panel.points:
        if point.group != "strategy":
            continue
        splits = [benchmark.spend.get(point.label) for benchmark in scope.benchmarks]
        known = [split for split in splits if split is not None]
        if len(known) < len(splits):
            continue
        models = sorted({model for split in known for model in split})
        cost_by_model = {
            model: sum(split.get(model, 0.0) for split in known) / len(known) for model in models
        }
        rows.append(SpendRow(point.label, scope.panel.benchmark, point.score, cost_by_model))
    return rows


def _paired_rows(scope: _Scope, reference: str | None) -> list[PairedDeltaRow]:
    points = scope.points()
    if reference is None or reference not in points:
        return []
    rows: list[PairedDeltaRow] = []
    for point in scope.panel.points:
        if point.group not in ("model", "strategy") or point.label == reference:
            continue
        diffs = [
            _diff(series[point.label].scores, series[reference].scores) for series in scope.series
        ]
        rows.append(
            PairedDeltaRow(
                label=point.label,
                reference=reference,
                benchmark=scope.panel.benchmark,
                cost_ratio=_ratio(point.cost_usd, points[reference].cost_usd),
                score_delta=_mean([_mean(diff) for diff in diffs]),
                score_delta_se=_combined_se([_se(diff) for diff in diffs]),
                task_wins=sum(delta > 0 for diff in diffs for delta in diff),
                task_losses=sum(delta < 0 for diff in diffs for delta in diff),
                task_ties=sum(delta == 0 for diff in diffs for delta in diff),
            )
        )
    return rows


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _mean_cost(values: Iterable[float | None]) -> float | None:
    known: list[float] = []
    for value in values:
        if value is None:
            return None
        known.append(value)
    return _mean(known)


def _se(values: Sequence[float]) -> float | None:
    """Standard error of the mean, using the sample standard deviation."""
    n = len(values)
    if n < 2:
        return None
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    return math.sqrt(variance / n)


def _combined_se(ses: Sequence[float | None]) -> float | None:
    """Standard error of an equal-weight mean of independent estimates."""
    if None in ses:
        return None
    return math.sqrt(sum(se * se for se in ses if se is not None)) / len(ses)


def _diff(left: Sequence[float], right: Sequence[float]) -> list[float]:
    return [a - b for a, b in zip(left, right, strict=True)]


def _add(total: float | None, value: float | None) -> float | None:
    return None if total is None or value is None else total + value


def _scaled(value: float | None, factor: float) -> float | None:
    return None if value is None else value * factor


def _ratio(cost: float | None, reference: float | None) -> float | None:
    if cost is None or reference is None or reference == 0:
        return None
    return cost / reference


def _cost_key(cost: float | None) -> float:
    return math.inf if cost is None else cost
