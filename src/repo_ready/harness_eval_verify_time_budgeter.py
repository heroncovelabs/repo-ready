"""Deterministic verification wall-time budgeting per harness profile.

Each sample is a mapping with a ``profile`` (non-empty string, for example
``"public repo"`` or ``"private repo"``), a ``wall_s`` (finite, non-negative
number of seconds) and an optional boolean ``timed_out``::

    {"profile": "public repo", "wall_s": 41.5, "timed_out": False}

``budget_verify_times`` groups the samples by profile, summarises the
wall-time distribution (p50/p95/p99/max) and recommends a timeout bound for
each profile.  The recommendation covers the larger of the scaled p99 and the
slowest observed run, is rounded up to a whole step and is clamped to the
configured floor and ceiling.  Profiles with too few samples fall back to the
ceiling so a Graded run is never cut short on thin evidence.

Malformed samples are skipped and counted rather than raised, and no input
values are echoed into error messages.  Output is independent of input order.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_SAFETY_FACTOR = 1.5
DEFAULT_MIN_SAMPLES = 5
DEFAULT_FLOOR_S = 60.0
DEFAULT_CEILING_S = 3600.0
DEFAULT_STEP_S = 30.0
SIGNATURE = "The Ormas team"

STATUS_OK = "ok"
STATUS_CAPPED = "capped"
STATUS_INSUFFICIENT = "insufficient_samples"


@dataclass(frozen=True)
class ProfileBudget:
    """Wall-time distribution and recommended timeout for one profile.

    ``status`` is ``"ok"`` when the recommendation fits within the ceiling,
    ``"capped"`` when the ceiling truncated it, and ``"insufficient_samples"``
    when too few samples were available and the ceiling is used instead.
    """

    profile: str
    samples: int
    timeouts: int
    timeout_rate: float
    p50_s: float
    p95_s: float
    p99_s: float
    max_s: float
    recommended_timeout_s: float
    status: str


@dataclass(frozen=True)
class BudgetReport:
    """Result of :func:`budget_verify_times`; ``profiles`` is sorted by name."""

    profiles: tuple[ProfileBudget, ...]
    sample_count: int
    skipped_samples: int


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile of a non-empty ascending sequence."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * pct / 100.0
    low = math.floor(rank)
    high = math.ceil(rank)
    fraction = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * fraction


def _parse_sample(sample: Any) -> tuple[str, float, bool] | None:
    """Return ``(profile, wall_s, timed_out)`` or ``None`` when malformed."""
    if not isinstance(sample, Mapping):
        return None
    profile = sample.get("profile")
    wall_s = sample.get("wall_s")
    timed_out = sample.get("timed_out", False)
    if not isinstance(profile, str) or not profile.strip():
        return None
    if isinstance(wall_s, bool) or not isinstance(wall_s, (int, float)):
        return None
    if not math.isfinite(wall_s) or wall_s < 0:
        return None
    if not isinstance(timed_out, bool):
        return None
    return profile.strip(), float(wall_s), timed_out


def _check_positive(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _round_up(value: float, step_s: float) -> float:
    return math.ceil(value / step_s) * step_s


def budget_verify_times(
    samples: Sequence[Mapping[str, Any]],
    *,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    floor_s: float = DEFAULT_FLOOR_S,
    ceiling_s: float = DEFAULT_CEILING_S,
    step_s: float = DEFAULT_STEP_S,
) -> BudgetReport:
    """Recommend a per-profile verification timeout from wall-time samples.

    For profiles with at least ``min_samples`` valid samples the recommended
    timeout is ``max(p99 * safety_factor, max_s)`` rounded up to a multiple of
    ``step_s`` and clamped to ``[floor_s, ceiling_s]``.  A timed-out sample's
    ``wall_s`` is a lower bound on its true duration, so any timeout in a
    profile forces the recommendation to at least ``max_s * safety_factor``.

    Raises ``TypeError`` for a non-sequence ``samples`` or wrongly typed
    options, and ``ValueError`` for non-positive options, a ``safety_factor``
    below 1, or ``floor_s`` greater than ``ceiling_s``.
    """
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise TypeError("samples must be a sequence of mappings")
    factor = _check_positive("safety_factor", safety_factor)
    if factor < 1.0:
        raise ValueError("safety_factor must be at least 1")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise TypeError("min_samples must be an integer")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    floor = _check_positive("floor_s", floor_s)
    ceiling = _check_positive("ceiling_s", ceiling_s)
    step = _check_positive("step_s", step_s)
    if floor > ceiling:
        raise ValueError("floor_s must not exceed ceiling_s")

    durations: dict[str, list[float]] = {}
    timeouts: dict[str, int] = {}
    skipped = 0
    for sample in samples:
        parsed = _parse_sample(sample)
        if parsed is None:
            skipped += 1
            continue
        profile, wall_s, timed_out = parsed
        durations.setdefault(profile, []).append(wall_s)
        timeouts[profile] = timeouts.get(profile, 0) + int(timed_out)

    budgets: list[ProfileBudget] = []
    for profile in sorted(durations):
        values = sorted(durations[profile])
        count = len(values)
        timeout_count = timeouts[profile]
        p99 = _percentile(values, 99)
        max_s = values[-1]
        if count < min_samples:
            recommended = ceiling
            status = STATUS_INSUFFICIENT
        else:
            target = max(p99 * factor, max_s)
            if timeout_count:
                target = max(target, max_s * factor)
            raw = max(_round_up(target, step), floor)
            recommended = min(raw, ceiling)
            status = STATUS_CAPPED if raw > ceiling else STATUS_OK
        budgets.append(
            ProfileBudget(
                profile=profile,
                samples=count,
                timeouts=timeout_count,
                timeout_rate=timeout_count / count,
                p50_s=_percentile(values, 50),
                p95_s=_percentile(values, 95),
                p99_s=p99,
                max_s=max_s,
                recommended_timeout_s=recommended,
                status=status,
            )
        )

    return BudgetReport(
        profiles=tuple(budgets),
        sample_count=sum(budget.samples for budget in budgets),
        skipped_samples=skipped,
    )


def render_budget_markdown(report: BudgetReport) -> str:
    """Render ``report`` as a Markdown table signed by the Ormas team."""
    if not isinstance(report, BudgetReport):
        raise TypeError("report must be a BudgetReport")
    lines = [
        "# Graded verification time budget",
        "",
        f"Samples analysed: {report.sample_count} (skipped: {report.skipped_samples})",
        "",
    ]
    if report.profiles:
        lines.extend(
            [
                "| Profile | Samples | Timeouts | p50 (s) | p95 (s) | p99 (s) "
                "| Max (s) | Timeout (s) | Status |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for budget in report.profiles:
            lines.append(
                f"| {budget.profile} | {budget.samples} | {budget.timeouts} "
                f"| {budget.p50_s:.1f} | {budget.p95_s:.1f} | {budget.p99_s:.1f} "
                f"| {budget.max_s:.1f} | {budget.recommended_timeout_s:.0f} "
                f"| {budget.status} |"
            )
    else:
        lines.append("No valid samples were provided.")
    lines.extend(["", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)
