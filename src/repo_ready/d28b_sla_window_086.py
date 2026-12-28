"""Rolling SLA uptime, downtime budgets and breach windows from status events.

Inputs
------
:class:`StatusEvent` records a service status change at an integer timestamp
(seconds).  A status holds from its timestamp until the next event, and the
last status holds until the end of the evaluated period.  Events may be given
in any order; they are sorted by timestamp.  Two events may not share a
timestamp.  The first event must be at or before the period start, so the
status at every instant of the period is known.

Model
-----
For a period ``[start, end)`` with ``total = end - start`` seconds::

    downtime_seconds   = seconds in the period whose status is "down"
    uptime_percent     = (total - downtime_seconds) * 100 / total
    downtime_budget    = floor(window_seconds * (100 - target_percent) / 100)

A rolling window ``[t, t + window_seconds)`` is in breach when its downtime is
greater than the budget.  Window start instants are integers ``t`` with
``start <= t`` and ``t + window_seconds <= end``.  Breach windows are the
maximal runs of breaching start instants, reported as half-open ranges
``[first_start, last_start + 1)``.  The result is exact: downtime is piecewise
linear in ``t`` with integer breakpoints, so no sampling is needed.

Percentages are rounded half-up to four decimal places.  Only the Python
standard library is used.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from fractions import Fraction

__all__ = [
    "BreachWindow",
    "RollingUptimePoint",
    "SlaReport",
    "StatusEvent",
    "build_sla_report",
    "downtime_budget_seconds",
    "downtime_seconds",
    "find_breach_windows",
    "normalize_events",
    "rolling_uptime",
    "uptime_percent",
]

_STATUSES = ("up", "down")
_PERCENT_UNIT = 10_000  # percentages are kept as integers in units of 1/10000


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _to_target(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(
            f"target_percent must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"target_percent is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError("target_percent must be finite")
    if not Decimal(0) < number <= Decimal(100):
        raise ValueError("target_percent must be greater than 0 and at most 100")
    return number


def _percent(uptime: int, total: int) -> Decimal:
    """Return ``uptime * 100 / total`` rounded half-up to four decimal places."""
    scaled = (uptime * 100 * _PERCENT_UNIT * 2 + total) // (2 * total)
    return Decimal(scaled).scaleb(-4)


@dataclass(frozen=True)
class StatusEvent:
    """A status change: ``status`` (``"up"`` or ``"down"``) starts at ``timestamp``."""

    timestamp: int
    status: str

    def __post_init__(self) -> None:
        _require_int("timestamp", self.timestamp)
        if not isinstance(self.status, str) or self.status not in _STATUSES:
            raise ValueError(f"status must be 'up' or 'down', got {self.status!r}")


@dataclass(frozen=True)
class RollingUptimePoint:
    """Uptime of the rolling window ``[window_start, window_start + window_seconds)``."""

    window_start: int
    uptime_percent: Decimal


@dataclass(frozen=True)
class BreachWindow:
    """Half-open range ``[start, end)`` of rolling window start instants in breach.

    ``peak_downtime_seconds`` is the largest downtime of any window in the range.
    """

    start: int
    end: int
    peak_downtime_seconds: int


@dataclass(frozen=True)
class SlaReport:
    """Summary of one evaluated period against an uptime target."""

    period_start: int
    period_end: int
    window_seconds: int
    target_percent: Decimal
    total_seconds: int
    downtime_seconds: int
    uptime_percent: Decimal
    downtime_budget_seconds: int
    meets_target: bool
    breach_windows: tuple[BreachWindow, ...]


def normalize_events(events: object) -> tuple[StatusEvent, ...]:
    """Validate status events and return them sorted by timestamp.

    Raises ``TypeError`` if ``events`` is not a list or tuple or holds a
    non-:class:`StatusEvent` item, and ``ValueError`` for duplicate timestamps.
    """
    if not isinstance(events, (list, tuple)):
        raise TypeError(f"events must be a list or tuple, got {type(events).__name__}")
    for item in events:
        if not isinstance(item, StatusEvent):
            raise TypeError(f"events must hold StatusEvent items, got {type(item).__name__}")
    ordered = tuple(sorted(events, key=lambda event: event.timestamp))
    for previous, current in zip(ordered, ordered[1:]):
        if previous.timestamp == current.timestamp:
            raise ValueError(f"duplicate status event timestamp: {current.timestamp}")
    return ordered


def _validate_period(start: object, end: object) -> tuple[int, int]:
    start_value = _require_int("start", start)
    end_value = _require_int("end", end)
    if start_value >= end_value:
        raise ValueError("end must be greater than start")
    return start_value, end_value


def _validate_window(window_seconds: object, total: int) -> int:
    value = _require_int("window_seconds", window_seconds)
    if value < 1:
        raise ValueError("window_seconds must be at least 1")
    if value > total:
        raise ValueError("window_seconds must not exceed the period length")
    return value


class _Timeline:
    """Status of ``[start, end)`` as contiguous segments with cumulative downtime."""

    def __init__(self, events: tuple[StatusEvent, ...], start: int, end: int) -> None:
        if not events or events[0].timestamp > start:
            raise ValueError("no status event at or before the period start")
        starts: list[int] = []
        ends: list[int] = []
        down: list[bool] = []
        for index, event in enumerate(events):
            seg_start = max(event.timestamp, start)
            next_ts = events[index + 1].timestamp if index + 1 < len(events) else end
            seg_end = min(next_ts, end)
            if seg_start < seg_end:
                starts.append(seg_start)
                ends.append(seg_end)
                down.append(event.status == "down")
        self._starts = starts
        self._ends = ends
        self._down = down
        self._start = start
        self._end = end
        # cumulative[i] = downtime in [start, starts[i])
        self._cumulative = [0]
        for seg_start, seg_end, is_down in zip(starts, ends, down):
            self._cumulative.append(self._cumulative[-1] + ((seg_end - seg_start) if is_down else 0))

    @property
    def boundaries(self) -> list[int]:
        return self._starts + [self._end]

    def downtime_before(self, point: int) -> int:
        """Downtime in ``[start, point)`` for ``start <= point <= end``."""
        index = bisect_right(self._starts, point) - 1
        if index < 0:
            return 0
        partial = 0
        if self._down[index]:
            partial = min(point, self._ends[index]) - self._starts[index]
        return self._cumulative[index] + partial

    def downtime_between(self, first: int, last: int) -> int:
        return self.downtime_before(last) - self.downtime_before(first)

    def is_down_at(self, point: int) -> bool:
        """Status at ``point`` for ``start <= point < end``."""
        return self._down[bisect_right(self._starts, point) - 1]


def downtime_seconds(events: object, start: object, end: object) -> int:
    """Return the seconds in ``[start, end)`` whose status is ``"down"``."""
    ordered = normalize_events(events)
    start_value, end_value = _validate_period(start, end)
    timeline = _Timeline(ordered, start_value, end_value)
    return timeline.downtime_between(start_value, end_value)


def uptime_percent(events: object, start: object, end: object) -> Decimal:
    """Return the uptime percentage of ``[start, end)``, rounded to four decimals."""
    ordered = normalize_events(events)
    start_value, end_value = _validate_period(start, end)
    total = end_value - start_value
    timeline = _Timeline(ordered, start_value, end_value)
    downtime = timeline.downtime_between(start_value, end_value)
    return _percent(total - downtime, total)


def downtime_budget_seconds(window_seconds: object, target_percent: object) -> int:
    """Return the downtime allowed in one window of ``window_seconds``.

    The budget is ``floor(window_seconds * (100 - target) / 100)``, so it never
    exceeds the allowance implied by the target.
    """
    window = _require_int("window_seconds", window_seconds)
    if window < 1:
        raise ValueError("window_seconds must be at least 1")
    target = _to_target(target_percent)
    allowance = Fraction(window) * (100 - Fraction(target)) / 100
    return math.floor(allowance)


def rolling_uptime(
    events: object,
    start: object,
    end: object,
    window_seconds: object,
    step_seconds: object,
) -> tuple[RollingUptimePoint, ...]:
    """Return uptime for rolling windows starting every ``step_seconds``.

    Windows start at ``start``, ``start + step``, and so on, and must end at or
    before ``end``.  Returns an empty tuple if no full window fits.
    """
    ordered = normalize_events(events)
    start_value, end_value = _validate_period(start, end)
    window = _validate_window(window_seconds, end_value - start_value)
    step = _require_int("step_seconds", step_seconds)
    if step < 1:
        raise ValueError("step_seconds must be at least 1")
    timeline = _Timeline(ordered, start_value, end_value)
    last_start = end_value - window
    points = []
    for window_start in range(start_value, last_start + 1, step):
        downtime = timeline.downtime_between(window_start, window_start + window)
        points.append(
            RollingUptimePoint(window_start, _percent(window - downtime, window))
        )
    return tuple(points)


def find_breach_windows(
    events: object,
    start: object,
    end: object,
    window_seconds: object,
    target_percent: object,
) -> tuple[BreachWindow, ...]:
    """Return the maximal ranges of rolling window starts whose downtime exceeds the budget.

    Exact, without sampling: between consecutive breakpoints the downtime of a
    window changes by a constant integer slope in {-1, 0, 1}, so each piece
    contributes a integer range of breaching starts.
    """
    ordered = normalize_events(events)
    start_value, end_value = _validate_period(start, end)
    window = _validate_window(window_seconds, end_value - start_value)
    target = _to_target(target_percent)
    budget = downtime_budget_seconds(window, target)
    timeline = _Timeline(ordered, start_value, end_value)

    last_start = end_value - window  # inclusive
    limit = last_start + 1  # exclusive
    breakpoints = {start_value, limit}
    for boundary in timeline.boundaries:
        for candidate in (boundary, boundary - window):
            if start_value <= candidate <= limit:
                breakpoints.add(candidate)
    points = sorted(breakpoints)

    ranges: list[tuple[int, int, int]] = []  # (first, end_exclusive, peak)
    for left, right in zip(points, points[1:]):
        base = timeline.downtime_between(left, left + window)
        slope = int(timeline.is_down_at(left + window)) - int(timeline.is_down_at(left))
        if slope == 0:
            if base > budget:
                ranges.append((left, right, base))
        elif slope == 1:
            # downtime(t) = base + (t - left); breach when t > left + budget - base
            first = left + max(0, budget - base + 1)
            if first < right:
                ranges.append((first, right, base + (right - 1 - left)))
        else:
            # downtime(t) = base - (t - left); breach when t < left + base - budget
            until = min(right, left + base - budget)
            if left < until:
                ranges.append((left, until, base))

    merged: list[list[int]] = []
    for first, until, peak in ranges:
        if merged and merged[-1][1] == first:
            merged[-1][1] = until
            merged[-1][2] = max(merged[-1][2], peak)
        else:
            merged.append([first, until, peak])
    return tuple(BreachWindow(first, until, peak) for first, until, peak in merged)


def build_sla_report(
    events: object,
    start: object,
    end: object,
    window_seconds: object,
    target_percent: object,
) -> SlaReport:
    """Evaluate ``[start, end)`` against ``target_percent`` with rolling windows of ``window_seconds``."""
    ordered = normalize_events(events)
    start_value, end_value = _validate_period(start, end)
    window = _validate_window(window_seconds, end_value - start_value)
    target = _to_target(target_percent)
    total = end_value - start_value
    timeline = _Timeline(ordered, start_value, end_value)
    downtime = timeline.downtime_between(start_value, end_value)
    percent = _percent(total - downtime, total)
    return SlaReport(
        period_start=start_value,
        period_end=end_value,
        window_seconds=window,
        target_percent=target,
        total_seconds=total,
        downtime_seconds=downtime,
        uptime_percent=percent,
        downtime_budget_seconds=downtime_budget_seconds(window, target),
        meets_target=percent >= target,
        breach_windows=find_breach_windows(ordered, start_value, end_value, window, target),
    )
