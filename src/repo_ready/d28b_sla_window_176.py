"""SLA window math over status events (variant d28b-176).

A service's history is a sequence of :class:`StatusEvent` transitions, each
saying the service became up or down at a timestamp (seconds, any real
number).  :func:`compute_sla` evaluates a ``[start, end)`` window against an
uptime target and returns an :class:`SlaReport` with the uptime percentage,
the downtime budget, every outage, and the *breach windows*: the parts of
outages that happen after the downtime budget is exhausted.
:func:`rolling_uptime` slides a fixed-size window across a range and reports
the uptime percentage of each position.

Events may arrive in any order; they are sorted by timestamp, so identical
input always yields identical output.  Two events sharing a timestamp are
ambiguous and rejected.  The state before the first event is ``initial_up``;
an event exactly at ``start`` sets the state for the whole window start, and
events at or after ``end`` are ignored.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BreachWindow",
    "RollingPoint",
    "SlaReport",
    "SlaWindowError",
    "StatusEvent",
    "compute_sla",
    "downtime_budget",
    "rolling_uptime",
]


class SlaWindowError(ValueError):
    """Raised for malformed events, windows, or targets."""


def _check_time(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SlaWindowError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise SlaWindowError(f"{name} must be finite, got {value!r}")
    return value


def _check_target(target_percent: object) -> float:
    target = _check_time(target_percent, "target_percent")
    if not 0 < target <= 100:
        raise SlaWindowError(f"target_percent must be in (0, 100], got {target!r}")
    return target


def _check_range(start: object, end: object) -> tuple[float, float]:
    start = _check_time(start, "start")
    end = _check_time(end, "end")
    if end <= start:
        raise SlaWindowError(f"end ({end!r}) must be greater than start ({start!r})")
    return start, end


@dataclass(frozen=True)
class StatusEvent:
    """The service became up (``up=True``) or down at ``timestamp``."""

    timestamp: float
    up: bool

    def __post_init__(self) -> None:
        _check_time(self.timestamp, "timestamp")
        if not isinstance(self.up, bool):
            raise SlaWindowError(f"up must be a bool, got {type(self.up).__name__}")


@dataclass(frozen=True)
class BreachWindow:
    """A half-open ``[start, end)`` span of time."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class SlaReport:
    """Result of evaluating one window against an uptime target."""

    start: float
    end: float
    target_percent: float
    uptime_seconds: float
    downtime_seconds: float
    uptime_percent: float
    budget_seconds: float
    budget_remaining_seconds: float
    outages: tuple[BreachWindow, ...]
    breach_windows: tuple[BreachWindow, ...]

    @property
    def breached(self) -> bool:
        return bool(self.breach_windows)


@dataclass(frozen=True)
class RollingPoint:
    """Uptime percentage of the window ``[window_start, window_end)``."""

    window_start: float
    window_end: float
    uptime_percent: float


def downtime_budget(window_seconds: float, target_percent: float) -> float:
    """Return the downtime allowed in ``window_seconds`` at ``target_percent`` uptime."""
    window = _check_time(window_seconds, "window_seconds")
    if window < 0:
        raise SlaWindowError(f"window_seconds must be non-negative, got {window!r}")
    return window * (100 - _check_target(target_percent)) / 100


def _sorted_events(events: Iterable[StatusEvent]) -> list[StatusEvent]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise SlaWindowError("events must be an iterable of StatusEvent")
    ordered = []
    for event in events:
        if not isinstance(event, StatusEvent):
            raise SlaWindowError(f"events must contain StatusEvent, got {type(event).__name__}")
        ordered.append(event)
    ordered.sort(key=lambda event: event.timestamp)
    for previous, current in zip(ordered, ordered[1:]):
        if previous.timestamp == current.timestamp:
            raise SlaWindowError(f"duplicate event timestamp {current.timestamp!r}")
    return ordered


def _check_initial_up(initial_up: object) -> None:
    if not isinstance(initial_up, bool):
        raise SlaWindowError(f"initial_up must be a bool, got {type(initial_up).__name__}")


def _outages(ordered: list[StatusEvent], start: float, end: float, initial_up: bool) -> list[BreachWindow]:
    """Return the down spans of sorted ``ordered`` clipped to ``[start, end)``."""
    up = initial_up
    for event in ordered:
        if event.timestamp > start:
            break
        up = event.up
    down_since = None if up else start
    outages = []
    for event in ordered:
        if event.timestamp <= start:
            continue
        if event.timestamp >= end:
            break
        if event.up and down_since is not None:
            outages.append(BreachWindow(down_since, event.timestamp))
            down_since = None
        elif not event.up and down_since is None:
            down_since = event.timestamp
    if down_since is not None:
        outages.append(BreachWindow(down_since, end))
    return outages


def compute_sla(
    events: Iterable[StatusEvent],
    start: float,
    end: float,
    target_percent: float,
    *,
    initial_up: bool = True,
) -> SlaReport:
    """Evaluate ``[start, end)`` against ``target_percent`` uptime.

    The SLA is breached once downtime strictly exceeds the budget; every
    later second of downtime falls inside a breach window.
    """
    start, end = _check_range(start, end)
    target = _check_target(target_percent)
    _check_initial_up(initial_up)
    outages = _outages(_sorted_events(events), start, end, initial_up)

    total = end - start
    budget = downtime_budget(total, target)
    remaining = budget
    breaches = []
    for outage in outages:
        if outage.duration <= remaining:
            remaining -= outage.duration
        else:
            breaches.append(BreachWindow(outage.start + remaining, outage.end))
            remaining = 0.0
    downtime = sum(outage.duration for outage in outages)
    return SlaReport(
        start=start,
        end=end,
        target_percent=target,
        uptime_seconds=total - downtime,
        downtime_seconds=downtime,
        uptime_percent=100 * (total - downtime) / total,
        budget_seconds=budget,
        budget_remaining_seconds=remaining,
        outages=tuple(outages),
        breach_windows=tuple(breaches),
    )


def rolling_uptime(
    events: Iterable[StatusEvent],
    start: float,
    end: float,
    window: float,
    step: float,
    *,
    initial_up: bool = True,
) -> tuple[RollingPoint, ...]:
    """Return uptime for each ``window``-long span from ``start``, advancing by ``step``.

    Only spans that fit entirely inside ``[start, end)`` are reported, so a
    range shorter than ``window`` yields an empty tuple.
    """
    start, end = _check_range(start, end)
    window = _check_time(window, "window")
    step = _check_time(step, "step")
    if window <= 0 or step <= 0:
        raise SlaWindowError("window and step must be positive")
    _check_initial_up(initial_up)
    ordered = _sorted_events(events)

    points = []
    index = 0
    while start + index * step + window <= end:
        lo = start + index * step
        hi = lo + window
        downtime = sum(outage.duration for outage in _outages(ordered, lo, hi, initial_up))
        points.append(RollingPoint(lo, hi, 100 * (window - downtime) / window))
        index += 1
    return tuple(points)
