"""SLA window arithmetic over service status events (variant d28b-066).

A service's state is described by :class:`StatusEvent` transitions: each event
says the service became up (``up=True``) or down (``up=False``) at time ``at``
(seconds, any finite real number) and the state holds until the next event.
The state before the first event is ``initial_up``.

* :func:`compute_sla` reports uptime, downtime, the uptime percentage, the
  downtime budget implied by a target percentage and the merged downtime
  (breach) windows inside a half-open interval ``[start, end)``.
* :func:`rolling_uptime` slides a fixed-size window across an interval and
  reports the uptime percentage of every window.

Events may be given in any order; they are sorted by time, so results are
deterministic.  Repeated events at the same instant must agree on the state.
Invalid input raises :class:`SlaWindowError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

__all__ = [
    "BreachWindow",
    "RollingPoint",
    "SlaReport",
    "SlaWindowError",
    "StatusEvent",
    "compute_sla",
    "rolling_uptime",
]


class SlaWindowError(ValueError):
    """Raised when SLA window inputs are malformed."""


def _require_time(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SlaWindowError(f"{label} must be a real number")
    if not math.isfinite(value):
        raise SlaWindowError(f"{label} must be finite")
    return float(value)


def _require_positive(value: object, label: str) -> float:
    number = _require_time(value, label)
    if number <= 0:
        raise SlaWindowError(f"{label} must be positive")
    return number


def _require_target(value: object) -> float:
    target = _require_time(value, "target_pct")
    if not 0 <= target <= 100:
        raise SlaWindowError("target_pct must be between 0 and 100")
    return target


def _require_interval(start: object, end: object) -> tuple[float, float]:
    lo = _require_time(start, "start")
    hi = _require_time(end, "end")
    if lo >= hi:
        raise SlaWindowError("start must be earlier than end")
    return lo, hi


@dataclass(frozen=True)
class StatusEvent:
    """The service became up (``up=True``) or down (``up=False``) at ``at``."""

    at: float
    up: bool

    def __post_init__(self) -> None:
        _require_time(self.at, "event time")
        if not isinstance(self.up, bool):
            raise SlaWindowError("event up flag must be a bool")


@dataclass(frozen=True)
class BreachWindow:
    """A maximal downtime interval ``[start, end)``."""

    start: float
    end: float

    @property
    def duration_s(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class SlaReport:
    """Result of :func:`compute_sla`.

    ``remaining_budget_s`` is negative once downtime exceeds the budget.
    """

    start: float
    end: float
    target_pct: float
    uptime_s: float
    downtime_s: float
    uptime_pct: float
    budget_s: float
    remaining_budget_s: float
    breaches: tuple[BreachWindow, ...]

    @property
    def breached(self) -> bool:
        return self.remaining_budget_s < 0


@dataclass(frozen=True)
class RollingPoint:
    """Uptime percentage of one rolling window ``[start, end)``."""

    start: float
    end: float
    uptime_pct: float


def _sorted_events(events: Sequence[StatusEvent]) -> list[StatusEvent]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise SlaWindowError("events must be a sequence of StatusEvent")
    for event in events:
        if not isinstance(event, StatusEvent):
            raise SlaWindowError("events must be a sequence of StatusEvent")
    ordered = sorted(events, key=lambda event: event.at)
    for previous, current in zip(ordered, ordered[1:]):
        if previous.at == current.at and previous.up != current.up:
            raise SlaWindowError("conflicting events at the same time")
    return ordered


def _down_intervals(
    events: list[StatusEvent], start: float, end: float, initial_up: bool
) -> Iterator[tuple[float, float]]:
    """Yield merged downtime intervals clipped to ``[start, end)``."""
    up = initial_up
    down_since = start
    for event in events:
        if event.at >= end:
            break
        if event.up == up:
            continue
        if event.up and event.at > start:
            yield down_since, event.at
        up = event.up
        down_since = max(event.at, start)
    if not up:
        yield down_since, end


def _downtime(events: list[StatusEvent], start: float, end: float, initial_up: bool) -> float:
    return sum(hi - lo for lo, hi in _down_intervals(events, start, end, initial_up))


def compute_sla(
    events: Sequence[StatusEvent],
    *,
    start: float,
    end: float,
    target_pct: float,
    initial_up: bool = True,
) -> SlaReport:
    """Summarise availability over ``[start, end)`` against ``target_pct``."""
    lo, hi = _require_interval(start, end)
    target = _require_target(target_pct)
    if not isinstance(initial_up, bool):
        raise SlaWindowError("initial_up must be a bool")
    ordered = _sorted_events(events)

    breaches = tuple(BreachWindow(a, b) for a, b in _down_intervals(ordered, lo, hi, initial_up))
    total = hi - lo
    downtime = sum(window.duration_s for window in breaches)
    budget = total * (100 - target) / 100
    return SlaReport(
        start=lo,
        end=hi,
        target_pct=target,
        uptime_s=total - downtime,
        downtime_s=downtime,
        uptime_pct=100 * (total - downtime) / total,
        budget_s=budget,
        remaining_budget_s=budget - downtime,
        breaches=breaches,
    )


def rolling_uptime(
    events: Sequence[StatusEvent],
    *,
    start: float,
    end: float,
    window_s: float,
    step_s: float,
    initial_up: bool = True,
) -> tuple[RollingPoint, ...]:
    """Uptime percentage of each ``window_s`` window inside ``[start, end)``.

    Windows begin at ``start + k * step_s`` and only windows that fit entirely
    inside the interval are reported, so the result may be empty.
    """
    lo, hi = _require_interval(start, end)
    width = _require_positive(window_s, "window_s")
    step = _require_positive(step_s, "step_s")
    if not isinstance(initial_up, bool):
        raise SlaWindowError("initial_up must be a bool")
    ordered = _sorted_events(events)

    points = []
    index = 0
    while (window_start := lo + index * step) + width <= hi:
        window_end = window_start + width
        downtime = _downtime(ordered, window_start, window_end, initial_up)
        points.append(RollingPoint(window_start, window_end, 100 * (width - downtime) / width))
        index += 1
    return tuple(points)
