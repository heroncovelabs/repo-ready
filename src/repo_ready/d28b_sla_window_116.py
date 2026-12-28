"""SLA window maths: uptime percentages, downtime budgets and breach windows.

Service health is described by :class:`StatusEvent` records, each saying the
service went up or down at an integer timestamp (seconds).  A state holds from
its event until the next event.  Before the first event the state is taken
from ``initial_up``.  Events may be supplied in any order; they are sorted by
timestamp so results never depend on input order.  Repeating an identical
event is harmless, but two events with the same timestamp and different
states are ambiguous and rejected.

All intervals are half-open ``[start, end)`` and measured in whole seconds.
An uptime exactly equal to the target is compliant; only strictly lower
uptime counts as a breach.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class StatusEvent:
    """The service changed to ``up`` (``True``) or down at ``timestamp``."""

    timestamp: int
    up: bool

    def __post_init__(self) -> None:
        _require_int(self.timestamp, "timestamp")
        if not isinstance(self.up, bool):
            raise TypeError("up must be a bool")


@dataclass(frozen=True)
class Window:
    """A half-open time interval ``[start, end)`` in seconds."""

    start: int
    end: int

    def __post_init__(self) -> None:
        _require_int(self.start, "start")
        _require_int(self.end, "end")
        if self.end < self.start:
            raise ValueError("end must not be before start")

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class RollingPoint:
    """Uptime measured over one rolling ``window``."""

    window: Window
    downtime_s: int
    uptime_pct: float


@dataclass(frozen=True)
class SlaReport:
    """SLA compliance of a period against ``target_pct``."""

    period: Window
    target_pct: float
    downtime_s: int
    uptime_pct: float
    allowed_downtime_s: float
    remaining_budget_s: float
    breached: bool
    outages: tuple[Window, ...]


def downtime_windows(
    events: Iterable[StatusEvent], start: int, end: int, *, initial_up: bool = True
) -> tuple[Window, ...]:
    """Return the maximal down intervals within ``[start, end)``, in order."""
    period = _period(start, end)
    _require_bool(initial_up, "initial_up")
    ordered = _normalize_events(events)

    outages: list[Window] = []
    up = initial_up
    down_since = None if up else period.start
    for event in ordered:
        if event.timestamp >= period.end:
            break
        if event.up == up:
            continue
        up = event.up
        at = max(event.timestamp, period.start)
        if up:
            if down_since is not None and at > down_since:
                outages.append(Window(down_since, at))
            down_since = None
        else:
            down_since = at
    if down_since is not None and period.end > down_since:
        outages.append(Window(down_since, period.end))
    return tuple(outages)


def uptime_percentage(
    events: Iterable[StatusEvent], start: int, end: int, *, initial_up: bool = True
) -> float:
    """Return the percentage of ``[start, end)`` during which the service was up."""
    outages = downtime_windows(events, start, end, initial_up=initial_up)
    return _uptime_pct(end - start, _total(outages))


def downtime_budget(target_pct: float, duration_s: int) -> float:
    """Return the seconds of downtime ``target_pct`` allows over ``duration_s``."""
    target = _require_target(target_pct)
    _require_int(duration_s, "duration_s")
    if duration_s < 0:
        raise ValueError("duration_s must not be negative")
    return duration_s * (100.0 - target) / 100.0


def evaluate_sla(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    target_pct: float,
    *,
    initial_up: bool = True,
) -> SlaReport:
    """Measure ``[start, end)`` against ``target_pct`` and report the budget."""
    target = _require_target(target_pct)
    outages = downtime_windows(events, start, end, initial_up=initial_up)
    downtime = _total(outages)
    uptime = _uptime_pct(end - start, downtime)
    allowed = downtime_budget(target, end - start)
    return SlaReport(
        period=Window(start, end),
        target_pct=target,
        downtime_s=downtime,
        uptime_pct=uptime,
        allowed_downtime_s=allowed,
        remaining_budget_s=allowed - downtime,
        breached=uptime < target,
        outages=outages,
    )


def rolling_uptime(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_s: int,
    step_s: int,
    *,
    initial_up: bool = True,
) -> tuple[RollingPoint, ...]:
    """Return uptime for each ``window_s`` window stepping by ``step_s``.

    Windows start at ``start`` and every ``step_s`` after it; only windows
    that fit entirely within ``[start, end)`` are produced.
    """
    period = _period(start, end)
    _require_positive_int(window_s, "window_s")
    _require_positive_int(step_s, "step_s")
    if window_s > period.duration:
        raise ValueError("window_s must not exceed the period length")
    outages = downtime_windows(events, start, end, initial_up=initial_up)

    points: list[RollingPoint] = []
    for window_start in range(period.start, period.end - window_s + 1, step_s):
        window = Window(window_start, window_start + window_s)
        downtime = sum(_overlap(outage, window) for outage in outages)
        points.append(RollingPoint(window, downtime, _uptime_pct(window_s, downtime)))
    return tuple(points)


def breach_windows(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_s: int,
    step_s: int,
    target_pct: float,
    *,
    initial_up: bool = True,
) -> tuple[Window, ...]:
    """Return merged spans of rolling windows whose uptime is below target."""
    target = _require_target(target_pct)
    points = rolling_uptime(events, start, end, window_s, step_s, initial_up=initial_up)

    merged: list[Window] = []
    for point in points:
        if point.uptime_pct >= target:
            continue
        window = point.window
        if merged and window.start <= merged[-1].end:
            merged[-1] = Window(merged[-1].start, max(merged[-1].end, window.end))
        else:
            merged.append(window)
    return tuple(merged)


def _normalize_events(events: Iterable[StatusEvent]) -> list[StatusEvent]:
    if isinstance(events, (str, bytes)):
        raise TypeError("events must be an iterable of StatusEvent")
    try:
        items = list(events)
    except TypeError:
        raise TypeError("events must be an iterable of StatusEvent") from None
    by_time: dict[int, StatusEvent] = {}
    for index, event in enumerate(items):
        if not isinstance(event, StatusEvent):
            raise TypeError(f"events[{index}] must be a StatusEvent")
        seen = by_time.setdefault(event.timestamp, event)
        if seen.up != event.up:
            raise ValueError(f"conflicting events at timestamp {event.timestamp}")
    return [by_time[timestamp] for timestamp in sorted(by_time)]


def _period(start: int, end: int) -> Window:
    _require_int(start, "start")
    _require_int(end, "end")
    if end <= start:
        raise ValueError("end must be greater than start")
    return Window(start, end)


def _overlap(a: Window, b: Window) -> int:
    return max(0, min(a.end, b.end) - max(a.start, b.start))


def _total(windows: Iterable[Window]) -> int:
    return sum(window.duration for window in windows)


def _uptime_pct(duration_s: int, downtime_s: int) -> float:
    return 100.0 * (duration_s - downtime_s) / duration_s


def _require_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")


def _require_positive_int(value: object, name: str) -> None:
    _require_int(value, name)
    if value <= 0:  # type: ignore[operator]
        raise ValueError(f"{name} must be positive")


def _require_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")


def _require_target(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("target_pct must be a number")
    target = float(value)
    if not math.isfinite(target) or not 0.0 <= target <= 100.0:
        raise ValueError("target_pct must be between 0 and 100")
    return target
