"""Rolling uptime, downtime budgets and breach windows from status events.

Each status event is a point in time (seconds, finite real number) at which a
service switches to ``"up"`` or ``"down"``::

    {"timestamp": 60, "status": "down"}

An event's status holds from its timestamp until the next event (or until the
end of the analysed window).  Time before the first event is unknown: it is
excluded from every calculation, and a window with no known time raises
``ValueError``.

``compute_uptime`` returns the uptime percentage of one window,
``rolling_uptime`` slides a window across the period, ``downtime_budget_s``
converts an SLO percentage into allowed downtime seconds and ``breach_windows``
reports every contiguous downtime run longer than that budget.

Events may be given in any order; they are sorted by ``(timestamp, status)``
so output does not depend on input ordering.  Two events with the same
timestamp but different statuses are ambiguous and raise ``ValueError``.
Error messages never echo input values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

UP = "up"
DOWN = "down"
_STATUSES = frozenset({UP, DOWN})
_EVENT_KEYS = ("timestamp", "status")


@dataclass(frozen=True)
class StatusEvent:
    """A service status change at ``timestamp`` seconds."""

    timestamp: float
    status: str

    def __post_init__(self) -> None:
        _number(self.timestamp, "timestamp")
        if self.status not in _STATUSES:
            raise ValueError("status must be 'up' or 'down'")


@dataclass(frozen=True)
class RollingPoint:
    """Uptime percentage for one rolling window ``[window_start, window_end)``."""

    window_start: float
    window_end: float
    uptime_pct: float


@dataclass(frozen=True)
class BreachWindow:
    """A contiguous downtime run ``[start, end)`` longer than the budget."""

    start: float
    end: float
    duration_s: float


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _window(start: object, end: object) -> tuple[float, float]:
    lo = _number(start, "start")
    hi = _number(end, "end")
    if hi <= lo:
        raise ValueError("end must be greater than start")
    return lo, hi


def _slo(slo_pct: object) -> float:
    value = _number(slo_pct, "slo_pct")
    if not 0.0 <= value <= 100.0:
        raise ValueError("slo_pct must be between 0 and 100")
    return value


def _normalize_events(events: Sequence[Any]) -> tuple[StatusEvent, ...]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise TypeError("events must be a sequence")
    normalized: list[StatusEvent] = []
    for event in events:
        if isinstance(event, StatusEvent):
            normalized.append(event)
        elif isinstance(event, Mapping):
            if any(key not in event for key in _EVENT_KEYS):
                raise ValueError("event must have 'timestamp' and 'status' keys")
            normalized.append(StatusEvent(event["timestamp"], event["status"]))
        else:
            raise TypeError("each event must be a StatusEvent or a mapping")
    ordered = sorted(normalized, key=lambda item: (item.timestamp, item.status))
    for previous, current in zip(ordered, ordered[1:]):
        if previous.timestamp == current.timestamp and previous.status != current.status:
            raise ValueError("conflicting status events share the same timestamp")
    return tuple(ordered)


def _segments(
    events: tuple[StatusEvent, ...], start: float, end: float
) -> list[tuple[float, float, str]]:
    """Clip each status interval to ``[start, end)``; empty intervals are dropped."""
    segments: list[tuple[float, float, str]] = []
    for index, event in enumerate(events):
        seg_end = events[index + 1].timestamp if index + 1 < len(events) else end
        lo = max(float(event.timestamp), start)
        hi = min(float(seg_end), end)
        if hi > lo:
            segments.append((lo, hi, event.status))
    return segments


def _covered_and_up(segments: list[tuple[float, float, str]]) -> tuple[float, float]:
    covered = sum(hi - lo for lo, hi, _ in segments)
    up = sum(hi - lo for lo, hi, status in segments if status == UP)
    return covered, up


def _down_runs(segments: list[tuple[float, float, str]]) -> list[tuple[float, float]]:
    """Merge consecutive ``down`` segments into maximal downtime runs."""
    runs: list[tuple[float, float]] = []
    for lo, hi, status in segments:
        if status != DOWN:
            continue
        if runs and runs[-1][1] == lo:
            runs[-1] = (runs[-1][0], hi)
        else:
            runs.append((lo, hi))
    return runs


def downtime_budget_s(slo_pct: float, period_s: float) -> float:
    """Allowed downtime in seconds for ``slo_pct`` over ``period_s`` seconds."""
    slo = _slo(slo_pct)
    period = _number(period_s, "period_s")
    if period <= 0:
        raise ValueError("period_s must be positive")
    return (100.0 - slo) / 100.0 * period


def compute_uptime(events: Sequence[Any], start: float, end: float) -> float:
    """Uptime percentage over ``[start, end)`` using only known time."""
    lo, hi = _window(start, end)
    covered, up = _covered_and_up(_segments(_normalize_events(events), lo, hi))
    if covered <= 0:
        raise ValueError("no status coverage in window")
    return up / covered * 100.0


def downtime_seconds(events: Sequence[Any], start: float, end: float) -> float:
    """Total known downtime seconds within ``[start, end)``."""
    lo, hi = _window(start, end)
    segments = _segments(_normalize_events(events), lo, hi)
    return sum(seg_hi - seg_lo for seg_lo, seg_hi, status in segments if status == DOWN)


def rolling_uptime(
    events: Sequence[Any],
    start: float,
    end: float,
    window_s: float,
    step_s: float,
) -> tuple[RollingPoint, ...]:
    """Uptime for each window of ``window_s`` seconds, advanced by ``step_s``.

    Windows must fit entirely inside ``[start, end)``.  Windows without any
    known time are skipped.
    """
    lo, hi = _window(start, end)
    width = _number(window_s, "window_s")
    step = _number(step_s, "step_s")
    if width <= 0:
        raise ValueError("window_s must be positive")
    if step <= 0:
        raise ValueError("step_s must be positive")
    if width > hi - lo:
        raise ValueError("window_s must not exceed the analysed period")
    ordered = _normalize_events(events)
    points: list[RollingPoint] = []
    index = 0
    while True:
        window_start = lo + index * step
        window_end = window_start + width
        if window_end > hi and not math.isclose(window_end, hi):
            break
        covered, up = _covered_and_up(_segments(ordered, window_start, window_end))
        if covered > 0:
            points.append(RollingPoint(window_start, window_end, up / covered * 100.0))
        index += 1
    return tuple(points)


def breach_windows(
    events: Sequence[Any], start: float, end: float, slo_pct: float
) -> tuple[BreachWindow, ...]:
    """Downtime runs in ``[start, end)`` longer than the period's budget.

    The budget is ``downtime_budget_s(slo_pct, end - start)``.  A run exactly
    equal to the budget is not a breach.
    """
    lo, hi = _window(start, end)
    budget = downtime_budget_s(slo_pct, hi - lo)
    segments = _segments(_normalize_events(events), lo, hi)
    return tuple(
        BreachWindow(run_lo, run_hi, run_hi - run_lo)
        for run_lo, run_hi in _down_runs(segments)
        if run_hi - run_lo > budget
    )
