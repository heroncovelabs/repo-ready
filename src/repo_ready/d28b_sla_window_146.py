"""Rolling SLA uptime, downtime budgets and breach windows (variant d28b-146).

Status is modelled as a step function: each :class:`StatusEvent` sets the
service state (up or down) from its timestamp until the next event. Before the
first event the state is ``initial_up``. Timestamps are integer seconds and all
intervals are half-open ``[start, end)``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Interval",
    "SlaWindow",
    "StatusEvent",
    "breach_windows",
    "downtime_budget",
    "outages",
    "rolling_uptime",
    "summarize_window",
]


@dataclass(frozen=True)
class StatusEvent:
    """A state change: the service is ``up`` (or down) from ``timestamp`` on."""

    timestamp: int
    up: bool


@dataclass(frozen=True)
class Interval:
    """A half-open time interval ``[start, end)`` in seconds."""

    start: int
    end: int

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class SlaWindow:
    """Uptime accounting for one window measured against a target."""

    start: int
    end: int
    downtime_seconds: int
    uptime_percent: float
    budget_seconds: float
    budget_remaining_seconds: float

    @property
    def breached(self) -> bool:
        return self.budget_remaining_seconds < 0


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _check_target(target_percent: object) -> float:
    if isinstance(target_percent, bool) or not isinstance(target_percent, (int, float)):
        raise TypeError("target_percent must be a number")
    if math.isnan(target_percent) or not 0 <= target_percent <= 100:
        raise ValueError("target_percent must be between 0 and 100")
    return float(target_percent)


def _check_range(start: object, end: object) -> tuple[int, int]:
    start = _check_int("start", start)
    end = _check_int("end", end)
    if end <= start:
        raise ValueError("end must be greater than start")
    return start, end


def _normalize_events(events: Iterable[StatusEvent]) -> list[StatusEvent]:
    """Validate events and return them sorted by timestamp, duplicates collapsed."""
    if isinstance(events, (str, bytes)):
        raise TypeError("events must be an iterable of StatusEvent")
    by_time: dict[int, bool] = {}
    for event in events:
        if not isinstance(event, StatusEvent):
            raise TypeError("events must contain only StatusEvent instances")
        timestamp = _check_int("event timestamp", event.timestamp)
        if not isinstance(event.up, bool):
            raise TypeError("event up must be a bool")
        if by_time.get(timestamp, event.up) != event.up:
            raise ValueError(f"conflicting events at timestamp {timestamp}")
        by_time[timestamp] = event.up
    return [StatusEvent(t, by_time[t]) for t in sorted(by_time)]


def _down_intervals(
    events: list[StatusEvent], start: int, end: int, initial_up: bool
) -> tuple[Interval, ...]:
    result: list[Interval] = []
    up = initial_up
    down_since = start
    for event in events:
        if event.timestamp >= end:
            break
        at = max(event.timestamp, start)
        if up and not event.up:
            down_since = at
        elif not up and event.up and at > down_since:
            result.append(Interval(down_since, at))
        up = event.up
    if not up:
        result.append(Interval(down_since, end))
    return tuple(result)


def _check_initial(initial_up: object) -> bool:
    if not isinstance(initial_up, bool):
        raise TypeError("initial_up must be a bool")
    return initial_up


def _budget(duration: int, target: float) -> Fraction:
    # Parse the decimal text of the target so 99.9 means exactly 999/10,
    # keeping budget comparisons free of binary rounding error.
    return duration * (100 - Fraction(repr(target))) / 100


def downtime_budget(duration_seconds: int, target_percent: float) -> float:
    """Return the downtime (seconds) allowed in ``duration_seconds`` at ``target_percent``."""
    duration_seconds = _check_int("duration_seconds", duration_seconds)
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    return float(_budget(duration_seconds, _check_target(target_percent)))


def outages(
    events: Iterable[StatusEvent], start: int, end: int, *, initial_up: bool = True
) -> tuple[Interval, ...]:
    """Return the down intervals within ``[start, end)``, in chronological order."""
    start, end = _check_range(start, end)
    initial = _check_initial(initial_up)
    return _down_intervals(_normalize_events(events), start, end, initial)


def _summarize(down: tuple[Interval, ...], start: int, end: int, target: float) -> SlaWindow:
    downtime = sum(max(0, min(i.end, end) - max(i.start, start)) for i in down)
    duration = end - start
    budget = _budget(duration, target)
    return SlaWindow(
        start=start,
        end=end,
        downtime_seconds=downtime,
        uptime_percent=100.0 * (duration - downtime) / duration,
        budget_seconds=float(budget),
        budget_remaining_seconds=float(budget - downtime),
    )


def summarize_window(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    target_percent: float,
    *,
    initial_up: bool = True,
) -> SlaWindow:
    """Return uptime and downtime budget accounting for ``[start, end)``."""
    start, end = _check_range(start, end)
    target = _check_target(target_percent)
    initial = _check_initial(initial_up)
    down = _down_intervals(_normalize_events(events), start, end, initial)
    return _summarize(down, start, end, target)


def rolling_uptime(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_seconds: int,
    step_seconds: int,
    target_percent: float,
    *,
    initial_up: bool = True,
) -> tuple[SlaWindow, ...]:
    """Return one :class:`SlaWindow` per rolling window fully inside ``[start, end)``.

    Windows begin at ``start`` and advance by ``step_seconds``.
    """
    start, end = _check_range(start, end)
    window = _check_int("window_seconds", window_seconds)
    step = _check_int("step_seconds", step_seconds)
    if window <= 0 or step <= 0:
        raise ValueError("window_seconds and step_seconds must be positive")
    if window > end - start:
        raise ValueError("window_seconds must not exceed end - start")
    target = _check_target(target_percent)
    initial = _check_initial(initial_up)
    down = _down_intervals(_normalize_events(events), start, end, initial)
    return tuple(
        _summarize(down, w_start, w_start + window, target)
        for w_start in range(start, end - window + 1, step)
    )


def breach_windows(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_seconds: int,
    step_seconds: int,
    target_percent: float,
    *,
    initial_up: bool = True,
) -> tuple[SlaWindow, ...]:
    """Return the rolling windows whose downtime exceeds the budget."""
    windows = rolling_uptime(
        events,
        start,
        end,
        window_seconds,
        step_seconds,
        target_percent,
        initial_up=initial_up,
    )
    return tuple(w for w in windows if w.breached)
