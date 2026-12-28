"""Rolling uptime, downtime budgets and breach windows from status events.

A status event is a mapping with a finite numeric ``timestamp`` (seconds) and
a ``status`` of either ``"up"`` or ``"down"``::

    {"timestamp": 0, "status": "up"}
    {"timestamp": 120.5, "status": "down"}

Each event is a state change: the service is in the given state from its
timestamp until the next event.  Before the first event the service is
assumed to be up.  All reporting windows are half-open ``[start, end)``.

Malformed events and invalid window parameters raise ``ValueError`` (or
``TypeError`` for values of the wrong Python type).  Error messages never echo
the offending input values.  Results are independent of input ordering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

UP = "up"
DOWN = "down"
_STATUSES = frozenset({UP, DOWN})


@dataclass(frozen=True)
class StatusEvent:
    """A service state change at ``timestamp``; ``up`` is False when down."""

    timestamp: float
    up: bool


@dataclass(frozen=True)
class Interval:
    """A half-open time interval ``[start, end)`` in seconds."""

    start: float
    end: float


@dataclass(frozen=True)
class WindowUptime:
    """Uptime measured over one rolling window ``[start, end)``."""

    start: float
    end: float
    uptime_pct: float
    downtime_s: float


@dataclass(frozen=True)
class BreachWindow:
    """A contiguous span where rolling uptime fell below the SLO target."""

    start: float
    end: float
    min_uptime_pct: float


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name: str, value: object) -> float:
    result = _number(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return result


def _slo(slo_percent: object) -> float:
    result = _number("slo_percent", slo_percent)
    if not 0 < result <= 100:
        raise ValueError("slo_percent must be in the range (0, 100]")
    return result


def _window(start: object, end: object) -> tuple[float, float]:
    start_f = _number("start", start)
    end_f = _number("end", end)
    if end_f <= start_f:
        raise ValueError("end must be greater than start")
    return start_f, end_f


def parse_status_events(events: Sequence[Mapping[str, Any]]) -> tuple[StatusEvent, ...]:
    """Validate raw status events and return them sorted by timestamp.

    Exact duplicates are collapsed.  Two events at the same timestamp with
    different statuses are ambiguous and raise ``ValueError``.
    """
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise TypeError("events must be a sequence of mappings")
    parsed: list[StatusEvent] = []
    for event in events:
        if not isinstance(event, Mapping):
            raise TypeError("each event must be a mapping")
        if "timestamp" not in event or "status" not in event:
            raise ValueError("each event needs 'timestamp' and 'status'")
        timestamp = _number("timestamp", event["timestamp"])
        status = event["status"]
        if not isinstance(status, str) or status not in _STATUSES:
            raise ValueError("status must be 'up' or 'down'")
        parsed.append(StatusEvent(timestamp=timestamp, up=status == UP))

    by_time: dict[float, bool] = {}
    for event in parsed:
        existing = by_time.get(event.timestamp)
        if existing is not None and existing != event.up:
            raise ValueError("conflicting status events share a timestamp")
        by_time[event.timestamp] = event.up
    return tuple(
        StatusEvent(timestamp=ts, up=up) for ts, up in sorted(by_time.items())
    )


def downtime_intervals(
    events: Sequence[Mapping[str, Any]], start: float, end: float
) -> tuple[Interval, ...]:
    """Return the down periods clipped to ``[start, end)``, sorted by start."""
    win_start, win_end = _window(start, end)
    intervals: list[Interval] = []
    down_since: float | None = None
    for event in parse_status_events(events):
        if not event.up and down_since is None:
            down_since = event.timestamp
        elif event.up and down_since is not None:
            intervals.append(Interval(down_since, event.timestamp))
            down_since = None
    if down_since is not None:
        intervals.append(Interval(down_since, math.inf))

    clipped: list[Interval] = []
    for interval in intervals:
        lo = max(interval.start, win_start)
        hi = min(interval.end, win_end)
        if hi > lo:
            clipped.append(Interval(lo, hi))
    return tuple(clipped)


def _downtime_within(intervals: Sequence[Interval], start: float, end: float) -> float:
    total = 0.0
    for interval in intervals:
        lo = max(interval.start, start)
        hi = min(interval.end, end)
        if hi > lo:
            total += hi - lo
    return total


def _uptime_pct(downtime_s: float, span_s: float) -> float:
    return 100.0 * (1.0 - downtime_s / span_s)


def uptime_percentage(
    events: Sequence[Mapping[str, Any]], start: float, end: float
) -> float:
    """Return the uptime percentage over ``[start, end)``."""
    win_start, win_end = _window(start, end)
    intervals = downtime_intervals(events, win_start, win_end)
    return _uptime_pct(_downtime_within(intervals, win_start, win_end), win_end - win_start)


def downtime_budget_s(slo_percent: float, period_s: float) -> float:
    """Return the allowed downtime in seconds for an SLO over ``period_s``."""
    target = _slo(slo_percent)
    period = _positive("period_s", period_s)
    return period * (1.0 - target / 100.0)


def remaining_downtime_budget_s(
    events: Sequence[Mapping[str, Any]],
    slo_percent: float,
    start: float,
    end: float,
) -> float:
    """Return the downtime budget left over ``[start, end)``; may be negative."""
    win_start, win_end = _window(start, end)
    target = _slo(slo_percent)
    budget = downtime_budget_s(target, win_end - win_start)
    intervals = downtime_intervals(events, win_start, win_end)
    return budget - _downtime_within(intervals, win_start, win_end)


def _rolling_windows(
    window_s: float, step_s: float, start: float, end: float
) -> list[tuple[float, float]]:
    windows: list[tuple[float, float]] = []
    index = 0
    while True:
        lo = start + index * step_s
        hi = lo + window_s
        if hi > end:
            break
        windows.append((lo, hi))
        index += 1
    return windows


def rolling_uptime(
    events: Sequence[Mapping[str, Any]],
    *,
    window_s: float,
    step_s: float,
    start: float,
    end: float,
) -> tuple[WindowUptime, ...]:
    """Return uptime for each full rolling window inside ``[start, end)``.

    Windows begin at ``start`` and advance by ``step_s``; only windows that
    end at or before ``end`` are reported.  Returns ``()`` if none fit.
    """
    win_start, win_end = _window(start, end)
    width = _positive("window_s", window_s)
    stride = _positive("step_s", step_s)
    intervals = downtime_intervals(events, win_start, win_end)
    result: list[WindowUptime] = []
    for lo, hi in _rolling_windows(width, stride, win_start, win_end):
        down = _downtime_within(intervals, lo, hi)
        result.append(
            WindowUptime(
                start=lo,
                end=hi,
                uptime_pct=_uptime_pct(down, width),
                downtime_s=down,
            )
        )
    return tuple(result)


def breach_windows(
    events: Sequence[Mapping[str, Any]],
    *,
    slo_percent: float,
    window_s: float,
    step_s: float,
    start: float,
    end: float,
) -> tuple[BreachWindow, ...]:
    """Return merged spans of rolling windows whose uptime is below the SLO.

    Adjacent or overlapping breaching windows are merged into one span that
    records the lowest uptime seen inside it.
    """
    target = _slo(slo_percent)
    spans: list[BreachWindow] = []
    for window in rolling_uptime(
        events, window_s=window_s, step_s=step_s, start=start, end=end
    ):
        if window.uptime_pct >= target:
            continue
        last = spans[-1] if spans else None
        if last is not None and window.start <= last.end:
            spans[-1] = BreachWindow(
                start=last.start,
                end=max(last.end, window.end),
                min_uptime_pct=min(last.min_uptime_pct, window.uptime_pct),
            )
        else:
            spans.append(
                BreachWindow(
                    start=window.start,
                    end=window.end,
                    min_uptime_pct=window.uptime_pct,
                )
            )
    return tuple(spans)
