"""Deterministic per-step timing analysis for CI runs.

Each run is a mapping with a ``steps`` sequence.  Every step is a mapping with
a ``name`` (non-empty string), a ``duration_s`` (finite, non-negative number of
seconds) and an optional ``status`` string::

    {"steps": [{"name": "test", "duration_s": 42.0, "status": "success"}]}

``analyze_ci_timings`` aggregates the steps by name and reports p50/p95
durations, failure rates, each step's share of the total wall time and the
top bottleneck steps.  Malformed runs and steps are skipped and counted rather
than raised, and no input values are echoed into error messages.  Output is
independent of input ordering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

FAILURE_STATUSES = frozenset({"failure", "failed", "error", "timed_out"})
DEFAULT_TOP_N = 3


@dataclass(frozen=True)
class StepTiming:
    """Aggregated timing statistics for one CI step name."""

    name: str
    samples: int
    failures: int
    failure_rate: float
    total_s: float
    p50_s: float
    p95_s: float
    share: float


@dataclass(frozen=True)
class TimingReport:
    """Result of :func:`analyze_ci_timings`.

    ``steps`` is sorted by name; ``bottlenecks`` lists step names ordered from
    the largest to the smallest contributor to total wall time.
    """

    steps: tuple[StepTiming, ...]
    bottlenecks: tuple[str, ...]
    run_count: int
    total_wall_s: float
    skipped_runs: int
    skipped_steps: int


def analyze_ci_timings(
    runs: Sequence[Mapping[str, Any]], *, top_n: int = DEFAULT_TOP_N
) -> TimingReport:
    """Aggregate CI step timings across ``runs``.

    Percentiles use linear interpolation between closest ranks.  A step's
    ``share`` is its summed duration divided by the summed duration of all
    valid steps (``0.0`` when that total is zero).  Bottlenecks are the
    ``top_n`` steps with a positive total, ranked by total duration, then
    p95, then name.

    Raises ``TypeError`` if ``runs`` is not a sequence of runs or ``top_n`` is
    not an integer, and ``ValueError`` if ``top_n`` is negative.
    """
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of mappings")
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError("top_n must be an integer")
    if top_n < 0:
        raise ValueError("top_n must be non-negative")

    durations: dict[str, list[float]] = {}
    failures: dict[str, int] = {}
    run_count = 0
    skipped_runs = 0
    skipped_steps = 0

    for run in runs:
        steps = run.get("steps") if isinstance(run, Mapping) else None
        if isinstance(steps, (str, bytes)) or not isinstance(steps, Sequence):
            skipped_runs += 1
            continue
        run_count += 1
        for step in steps:
            parsed = _parse_step(step)
            if parsed is None:
                skipped_steps += 1
                continue
            name, duration, failed = parsed
            durations.setdefault(name, []).append(duration)
            failures[name] = failures.get(name, 0) + int(failed)

    totals = {name: math.fsum(values) for name, values in durations.items()}
    total_wall = math.fsum(totals.values())

    timings = []
    for name in sorted(durations):
        values = sorted(durations[name])
        timings.append(
            StepTiming(
                name=name,
                samples=len(values),
                failures=failures[name],
                failure_rate=failures[name] / len(values),
                total_s=totals[name],
                p50_s=_percentile(values, 0.50),
                p95_s=_percentile(values, 0.95),
                share=totals[name] / total_wall if total_wall > 0 else 0.0,
            )
        )

    ranked = sorted(
        (timing for timing in timings if timing.total_s > 0),
        key=lambda timing: (-timing.total_s, -timing.p95_s, timing.name),
    )
    return TimingReport(
        steps=tuple(timings),
        bottlenecks=tuple(timing.name for timing in ranked[:top_n]),
        run_count=run_count,
        total_wall_s=total_wall,
        skipped_runs=skipped_runs,
        skipped_steps=skipped_steps,
    )


def _parse_step(step: object) -> tuple[str, float, bool] | None:
    """Return ``(name, duration, failed)`` for a valid step, else ``None``."""
    if not isinstance(step, Mapping):
        return None
    name = step.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    duration = step.get("duration_s")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        return None
    duration = float(duration)
    if not math.isfinite(duration) or duration < 0:
        return None
    status = step.get("status")
    failed = isinstance(status, str) and status.strip().lower() in FAILURE_STATUSES
    return name.strip(), duration, failed


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Linearly interpolated percentile of non-empty ``sorted_values``."""
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight
