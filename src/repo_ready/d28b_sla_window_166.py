"""SLA window math (variant d28b-166): uptime, downtime budgets and breach windows.

Status events are state transitions: each ``StatusEvent`` says the service
became up (``up=True``) or down (``up=False``) at an integer timestamp in
seconds. The state before the first event is given by ``initial_up``.
Results depend only on event timestamps, never on input order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


class SlaWindowError(ValueError):
    """Raised for malformed events, windows or targets."""


@dataclass(frozen=True)
class StatusEvent:
    timestamp: int
    up: bool

    def __post_init__(self) -> None:
        _check_timestamp(self.timestamp, "timestamp")
        if not isinstance(self.up, bool):
            raise SlaWindowError("up must be a bool")


@dataclass(frozen=True)
class BreachWindow:
    """A half-open interval ``[start, end)`` during which the service was down."""

    start: int
    end: int

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class SlaReport:
    window_start: int
    window_end: int
    target_percent: float
    uptime_seconds: int
    downtime_seconds: int
    uptime_percent: float
    allowed_downtime_seconds: float
    remaining_budget_seconds: float
    breached: bool
    breach_windows: tuple[BreachWindow, ...]


@dataclass(frozen=True)
class UptimeSample:
    window_start: int
    window_end: int
    uptime_percent: float


def compute_sla(
    events: Iterable[StatusEvent],
    window_start: int,
    window_end: int,
    target_percent: float,
    *,
    initial_up: bool = True,
) -> SlaReport:
    """Summarise availability over ``[window_start, window_end)`` against a target."""
    _check_window(window_start, window_end)
    target = _check_target(target_percent)
    _check_initial(initial_up)
    ordered = _normalize(events)

    breaches = _down_intervals(ordered, window_start, window_end, initial_up)
    duration = window_end - window_start
    downtime = sum(b.duration for b in breaches)
    allowed = duration * (100.0 - target) / 100.0
    return SlaReport(
        window_start=window_start,
        window_end=window_end,
        target_percent=target,
        uptime_seconds=duration - downtime,
        downtime_seconds=downtime,
        uptime_percent=_percent(duration - downtime, duration),
        allowed_downtime_seconds=allowed,
        remaining_budget_seconds=allowed - downtime,
        breached=downtime > allowed,
        breach_windows=breaches,
    )


def rolling_uptime(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_seconds: int,
    step_seconds: int,
    *,
    initial_up: bool = True,
) -> tuple[UptimeSample, ...]:
    """Uptime percentages for windows of ``window_seconds`` sliding by ``step_seconds``.

    The first window begins at ``start``; windows that would extend past
    ``end`` are omitted.
    """
    _check_window(start, end)
    _check_positive(window_seconds, "window_seconds")
    _check_positive(step_seconds, "step_seconds")
    _check_initial(initial_up)
    if window_seconds > end - start:
        raise SlaWindowError("window_seconds must not exceed end - start")
    ordered = _normalize(events)

    samples = []
    for lo in range(start, end - window_seconds + 1, step_seconds):
        hi = lo + window_seconds
        downtime = sum(b.duration for b in _down_intervals(ordered, lo, hi, initial_up))
        samples.append(UptimeSample(lo, hi, _percent(window_seconds - downtime, window_seconds)))
    return tuple(samples)


def _normalize(events: Iterable[StatusEvent]) -> tuple[StatusEvent, ...]:
    if isinstance(events, (str, bytes)):
        raise SlaWindowError("events must be an iterable of StatusEvent")
    try:
        items = list(events)
    except TypeError:
        raise SlaWindowError("events must be an iterable of StatusEvent") from None
    by_time: dict[int, bool] = {}
    for event in items:
        if not isinstance(event, StatusEvent):
            raise SlaWindowError("events must contain only StatusEvent instances")
        seen = by_time.setdefault(event.timestamp, event.up)
        if seen != event.up:
            raise SlaWindowError(f"conflicting states at timestamp {event.timestamp}")
    return tuple(StatusEvent(ts, up) for ts, up in sorted(by_time.items()))


def _down_intervals(
    ordered: tuple[StatusEvent, ...], lo: int, hi: int, initial_up: bool
) -> tuple[BreachWindow, ...]:
    """Merged down intervals clipped to ``[lo, hi)``."""
    intervals: list[BreachWindow] = []
    up = initial_up
    down_since = None if up else lo
    for event in ordered:
        if event.timestamp >= hi:
            break
        if event.up == up:
            continue
        up = event.up
        at = max(event.timestamp, lo)
        if up:
            if down_since is not None and at > down_since:
                intervals.append(BreachWindow(down_since, at))
            down_since = None
        else:
            down_since = at
    if down_since is not None and hi > down_since:
        intervals.append(BreachWindow(down_since, hi))
    return tuple(intervals)


def _percent(part: int, whole: int) -> float:
    return part * 100.0 / whole


def _check_timestamp(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlaWindowError(f"{name} must be an int")
    if value < 0:
        raise SlaWindowError(f"{name} must be non-negative")


def _check_window(start: int, end: int) -> None:
    _check_timestamp(start, "window start")
    _check_timestamp(end, "window end")
    if end <= start:
        raise SlaWindowError("window end must be greater than window start")


def _check_positive(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SlaWindowError(f"{name} must be a positive int")


def _check_target(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SlaWindowError("target_percent must be a number")
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise SlaWindowError("target_percent must be between 0 and 100")
    return float(value)


def _check_initial(value: object) -> None:
    if not isinstance(value, bool):
        raise SlaWindowError("initial_up must be a bool")
