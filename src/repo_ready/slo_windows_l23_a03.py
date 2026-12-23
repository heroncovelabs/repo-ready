"""Sliding time-window latency percentiles and error-budget burn rates.

Pure standard library.  Events are ``(timestamp, latency_ms, is_error)``
tuples where ``timestamp`` is epoch seconds.  :func:`window_stats` evaluates
the fixed :data:`WINDOW_SPECS` (5m, 1h, 6h) ending at ``now``.  A window
contains the events with ``now - seconds < timestamp <= now``.

Percentiles use the exact nearest-rank method: for ``n`` sorted values the
``p``-th percentile is the value at 1-based rank ``ceil(p * n / 100)``.

Burn rate is ``error_ratio / (1 - slo_target)``.  A window with no traffic has
an error ratio and burn rate of ``0.0`` and no percentiles (``None``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "LONGEST_WINDOW_SECONDS",
    "WINDOW_SPECS",
    "WindowStats",
    "nearest_rank_percentile",
    "validate_slo_target",
    "window_stats",
]

#: Evaluated windows as ``(name, seconds)``, shortest first.
WINDOW_SPECS: tuple[tuple[str, float], ...] = (
    ("5m", 300.0),
    ("1h", 3600.0),
    ("6h", 21600.0),
)
#: Length of the longest window; events older than this can be discarded.
LONGEST_WINDOW_SECONDS: float = WINDOW_SPECS[-1][1]


@dataclass(frozen=True)
class WindowStats:
    """Aggregates for one window ending at the evaluation time."""

    name: str
    seconds: float
    total: int
    errors: int
    error_ratio: float
    burn_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_slo_target(slo_target: object) -> float:
    """Return ``slo_target`` as a float in the open interval (0, 1)."""
    if not _is_real(slo_target) or not 0 < float(slo_target) < 1:
        raise ValueError(f"slo_target must be a finite number in (0, 1), got {slo_target!r}")
    return float(slo_target)


def nearest_rank_percentile(values: Iterable[float], percentile: float) -> float:
    """Exact nearest-rank percentile of ``values``.

    Raises ``ValueError`` for an empty ``values`` or a ``percentile`` outside
    ``(0, 100]``.
    """
    if not _is_real(percentile) or not 0 < float(percentile) <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot take a percentile of an empty sequence")
    rank = max(1, math.ceil(float(percentile) * len(ordered) / 100))
    return ordered[rank - 1]


def window_stats(
    events: Sequence[tuple[float, float, bool]],
    now: float,
    slo_target: float,
) -> tuple[WindowStats, ...]:
    """Evaluate every window in :data:`WINDOW_SPECS` ending at ``now``."""
    budget = 1.0 - validate_slo_target(slo_target)
    if not _is_real(now):
        raise ValueError(f"now must be a finite epoch time, got {now!r}")
    results: list[WindowStats] = []
    for name, seconds in WINDOW_SPECS:
        inside = [e for e in events if now - seconds < e[0] <= now]
        total = len(inside)
        errors = sum(1 for e in inside if e[2])
        if total == 0:
            results.append(
                WindowStats(name, seconds, 0, 0, 0.0, 0.0, None, None, None)
            )
            continue
        error_ratio = errors / total
        latencies = [e[1] for e in inside]
        results.append(
            WindowStats(
                name=name,
                seconds=seconds,
                total=total,
                errors=errors,
                error_ratio=error_ratio,
                burn_rate=error_ratio / budget,
                p50_ms=nearest_rank_percentile(latencies, 50),
                p95_ms=nearest_rank_percentile(latencies, 95),
                p99_ms=nearest_rank_percentile(latencies, 99),
            )
        )
    return tuple(results)
