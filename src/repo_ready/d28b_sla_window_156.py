"""Deterministic SLA window analysis from service status events (variant d28b-156).

A status event marks the moment a service transitions to up or down::

    StatusEvent(timestamp=120.0, up=False)

The service keeps the status of its latest event until the next one.  Before
the first event the status is ``initial_up`` (``True`` by default).  Events may
be supplied in any order; they are sorted by timestamp.  Repeated timestamps
are accepted only when they agree on the status, so results never depend on
input ordering.

``compute_sla`` reports uptime, downtime and the downtime budget for a single
window, ``rolling_uptime`` evaluates fixed-size windows stepped across a span,
and ``breach_windows`` keeps only the rolling windows that miss the target.
Invalid input raises :class:`SlaWindowError` (a :class:`ValueError`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


class SlaWindowError(ValueError):
    """Raised when SLA window inputs are malformed."""


@dataclass(frozen=True)
class StatusEvent:
    """A status transition at ``timestamp`` (seconds)."""

    timestamp: float
    up: bool


@dataclass(frozen=True)
class Interval:
    """A half-open time interval ``[start, end)`` in seconds."""

    start: float
    end: float

    @property
    def duration_s(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class SlaReport:
    """Result of :func:`compute_sla` for the window ``[start, end)``.

    ``budget_remaining_s`` is negative once the downtime budget is overspent;
    ``outages`` lists the merged down intervals clipped to the window.
    """

    start: float
    end: float
    target_pct: float
    uptime_s: float
    downtime_s: float
    uptime_pct: float
    budget_s: float
    budget_remaining_s: float
    breached: bool
    outages: tuple[Interval, ...]


@dataclass(frozen=True)
class RollingWindow:
    """Uptime for one rolling window ``[start, end)``."""

    start: float
    end: float
    downtime_s: float
    uptime_pct: float
    breached: bool


def downtime_budget(window_s: float, target_pct: float) -> float:
    """Return the downtime (seconds) allowed in ``window_s`` at ``target_pct``."""
    _check_duration(window_s, "window_s")
    _check_target(target_pct)
    return window_s * (100.0 - target_pct) / 100.0


def outages(
    events: Iterable[StatusEvent],
    start: float,
    end: float,
    *,
    initial_up: bool = True,
) -> tuple[Interval, ...]:
    """Return the merged down intervals within ``[start, end)``, in time order."""
    _check_span(start, end)
    _check_bool(initial_up, "initial_up")
    return _clip(_down_intervals(_normalize(events), initial_up), start, end)


def compute_sla(
    events: Iterable[StatusEvent],
    start: float,
    end: float,
    target_pct: float,
    *,
    initial_up: bool = True,
) -> SlaReport:
    """Compute uptime and downtime budget usage for the window ``[start, end)``."""
    _check_span(start, end)
    _check_target(target_pct)
    _check_bool(initial_up, "initial_up")
    down = _clip(_down_intervals(_normalize(events), initial_up), start, end)
    window_s = end - start
    downtime_s = sum(interval.duration_s for interval in down)
    uptime_pct = _uptime_pct(downtime_s, window_s)
    budget_s = downtime_budget(window_s, target_pct)
    return SlaReport(
        start=start,
        end=end,
        target_pct=target_pct,
        uptime_s=window_s - downtime_s,
        downtime_s=downtime_s,
        uptime_pct=uptime_pct,
        budget_s=budget_s,
        budget_remaining_s=budget_s - downtime_s,
        breached=uptime_pct < target_pct,
        outages=down,
    )


def rolling_uptime(
    events: Iterable[StatusEvent],
    start: float,
    end: float,
    *,
    window_s: float,
    step_s: float,
    target_pct: float,
    initial_up: bool = True,
) -> tuple[RollingWindow, ...]:
    """Evaluate windows of ``window_s`` every ``step_s`` that fit in ``[start, end)``.

    The first window begins at ``start``; a window is emitted only when it ends
    at or before ``end``.
    """
    _check_span(start, end)
    _check_duration(window_s, "window_s")
    _check_duration(step_s, "step_s")
    _check_target(target_pct)
    _check_bool(initial_up, "initial_up")
    if window_s > end - start:
        raise SlaWindowError("window_s must not exceed the span end - start")
    down = _down_intervals(_normalize(events), initial_up)
    windows: list[RollingWindow] = []
    index = 0
    while True:
        window_start = start + index * step_s
        window_end = window_start + window_s
        if window_end > end:
            break
        downtime_s = sum(
            interval.duration_s for interval in _clip(down, window_start, window_end)
        )
        uptime_pct = _uptime_pct(downtime_s, window_s)
        windows.append(
            RollingWindow(
                start=window_start,
                end=window_end,
                downtime_s=downtime_s,
                uptime_pct=uptime_pct,
                breached=uptime_pct < target_pct,
            )
        )
        index += 1
    return tuple(windows)


def breach_windows(
    events: Iterable[StatusEvent],
    start: float,
    end: float,
    *,
    window_s: float,
    step_s: float,
    target_pct: float,
    initial_up: bool = True,
) -> tuple[RollingWindow, ...]:
    """Return the rolling windows whose uptime falls below ``target_pct``."""
    windows = rolling_uptime(
        events,
        start,
        end,
        window_s=window_s,
        step_s=step_s,
        target_pct=target_pct,
        initial_up=initial_up,
    )
    return tuple(window for window in windows if window.breached)


def _normalize(events: Iterable[StatusEvent]) -> tuple[StatusEvent, ...]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise SlaWindowError("events must be an iterable of StatusEvent")
    by_time: dict[float, bool] = {}
    for event in events:
        if not isinstance(event, StatusEvent):
            raise SlaWindowError("events must contain only StatusEvent items")
        _check_number(event.timestamp, "event timestamp")
        _check_bool(event.up, "event up")
        previous = by_time.get(event.timestamp)
        if previous is not None and previous != event.up:
            raise SlaWindowError("conflicting status events share a timestamp")
        by_time[event.timestamp] = event.up
    return tuple(StatusEvent(ts, by_time[ts]) for ts in sorted(by_time))


def _down_intervals(
    events: tuple[StatusEvent, ...], initial_up: bool
) -> tuple[Interval, ...]:
    """Return merged down intervals; an open-ended outage ends at ``math.inf``."""
    intervals: list[Interval] = []
    down_since = None if initial_up else -math.inf
    for event in events:
        if event.up and down_since is not None:
            intervals.append(Interval(down_since, event.timestamp))
            down_since = None
        elif not event.up and down_since is None:
            down_since = event.timestamp
    if down_since is not None:
        intervals.append(Interval(down_since, math.inf))
    return tuple(intervals)


def _clip(
    intervals: tuple[Interval, ...], start: float, end: float
) -> tuple[Interval, ...]:
    clipped: list[Interval] = []
    for interval in intervals:
        lo = max(interval.start, start)
        hi = min(interval.end, end)
        if lo < hi:
            clipped.append(Interval(lo, hi))
    return tuple(clipped)


def _uptime_pct(downtime_s: float, window_s: float) -> float:
    return 100.0 * (window_s - downtime_s) / window_s


def _check_number(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SlaWindowError(f"{name} must be a number")
    if not math.isfinite(value):
        raise SlaWindowError(f"{name} must be finite")


def _check_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise SlaWindowError(f"{name} must be a bool")


def _check_duration(value: object, name: str) -> None:
    _check_number(value, name)
    if value <= 0:
        raise SlaWindowError(f"{name} must be positive")


def _check_span(start: object, end: object) -> None:
    _check_number(start, "start")
    _check_number(end, "end")
    if end <= start:
        raise SlaWindowError("end must be greater than start")


def _check_target(target_pct: object) -> None:
    _check_number(target_pct, "target_pct")
    if not 0 <= target_pct <= 100:
        raise SlaWindowError("target_pct must be between 0 and 100")
