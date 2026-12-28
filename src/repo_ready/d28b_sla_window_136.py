"""Rolling uptime, downtime budgets and SLA breach windows from status events.

Inputs
------
:class:`StatusEvent` records a status change: from ``timestamp`` (integer
seconds) onward the service is ``"up"`` or ``"down"`` until the next event.
The status in effect at a window start is the last event at or before it, so
a window must start at or after the first event.  Events are sorted by
timestamp; duplicate timestamps are rejected so the timeline is unambiguous.

Model
-----
For a window ``[start, end)``::

    uptime_pct     = 100 * up_seconds / total_seconds       (4 decimal places)
    downtime_budget = period_seconds * (100 - slo_target_pct) / 100
    breach         = uptime_pct < slo_target_pct

Rolling windows of ``window_size`` seconds start every ``step`` seconds while
they fit inside the evaluation range.  Consecutive breaching rolling windows
are merged into one :class:`BreachWindow`.

All comparisons are exact (integers and :class:`decimal.Decimal`); floats are
rejected.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

__all__ = [
    "BreachWindow",
    "RollingUptime",
    "StatusEvent",
    "breach_windows",
    "downtime_budget_seconds",
    "downtime_seconds",
    "rolling_uptime",
    "uptime_percentage",
]

Status = Literal["up", "down"]
_VALID_STATUSES: tuple[str, ...] = ("up", "down")
_PCT = Decimal("0.0001")
_HUNDRED = Decimal(100)


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _check_target(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise TypeError(f"slo_target_pct must be an int or Decimal, got {type(value).__name__}")
    target = Decimal(value)
    if not target.is_finite() or target < 0 or target > 100:
        raise ValueError(f"slo_target_pct must be within 0..100, got {value!r}")
    return target


def _check_range(start: object, end: object) -> tuple[int, int]:
    s = _check_int("window_start", start)
    e = _check_int("window_end", end)
    if e <= s:
        raise ValueError(f"window_end ({e}) must be greater than window_start ({s})")
    return s, e


@dataclass(frozen=True, slots=True)
class StatusEvent:
    """A status change at ``timestamp`` (integer seconds) to ``status``."""

    timestamp: int
    status: Status

    def __post_init__(self) -> None:
        _check_int("timestamp", self.timestamp)
        if not isinstance(self.status, str) or self.status not in _VALID_STATUSES:
            raise ValueError(f"status must be one of 'up', 'down', got {self.status!r}")


@dataclass(frozen=True, slots=True)
class RollingUptime:
    """Uptime percentage of one rolling window ``[start, end)``."""

    start: int
    end: int
    uptime_pct: Decimal


@dataclass(frozen=True, slots=True)
class BreachWindow:
    """A maximal run of consecutive breaching windows ``[start, end)``.

    ``worst_uptime_pct`` is the lowest rolling uptime inside the run.
    """

    start: int
    end: int
    worst_uptime_pct: Decimal


def _normalize_events(events: object) -> tuple[StatusEvent, ...]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise TypeError("events must be an iterable of StatusEvent")
    items = tuple(events)
    for item in items:
        if not isinstance(item, StatusEvent):
            raise TypeError(f"every event must be a StatusEvent, got {type(item).__name__}")
    if not items:
        raise ValueError("events must not be empty")
    ordered = tuple(sorted(items, key=lambda ev: ev.timestamp))
    for prev, cur in zip(ordered, ordered[1:]):
        if prev.timestamp == cur.timestamp:
            raise ValueError(f"duplicate event timestamp: {cur.timestamp}")
    return ordered


def _segments(
    events: tuple[StatusEvent, ...], start: int, end: int
) -> list[tuple[int, int, Status]]:
    """Clip the status timeline to ``[start, end)`` as ``(from, to, status)`` runs."""
    if events[0].timestamp > start:
        raise ValueError(
            f"no status known at window_start {start}; first event is at {events[0].timestamp}"
        )
    current: Status = events[0].status
    for ev in events:
        if ev.timestamp <= start:
            current = ev.status
        else:
            break
    segments: list[tuple[int, int, Status]] = []
    cursor = start
    for ev in events:
        if ev.timestamp <= start:
            continue
        if ev.timestamp >= end:
            break
        segments.append((cursor, ev.timestamp, current))
        cursor = ev.timestamp
        current = ev.status
    segments.append((cursor, end, current))
    return segments


def _up_and_total(events: tuple[StatusEvent, ...], start: int, end: int) -> tuple[int, int]:
    up = 0
    for seg_start, seg_end, status in _segments(events, start, end):
        if status == "up":
            up += seg_end - seg_start
    return up, end - start


def _pct(up: int, total: int) -> Decimal:
    return (Decimal(up) * _HUNDRED / Decimal(total)).quantize(_PCT, rounding=ROUND_HALF_UP)


def uptime_percentage(
    events: Iterable[StatusEvent], window_start: int, window_end: int
) -> Decimal:
    """Return the uptime percentage of ``[window_start, window_end)``."""
    evs = _normalize_events(events)
    start, end = _check_range(window_start, window_end)
    up, total = _up_and_total(evs, start, end)
    return _pct(up, total)


def downtime_seconds(
    events: Iterable[StatusEvent], window_start: int, window_end: int
) -> int:
    """Return the number of down seconds inside ``[window_start, window_end)``."""
    evs = _normalize_events(events)
    start, end = _check_range(window_start, window_end)
    up, total = _up_and_total(evs, start, end)
    return total - up


def downtime_budget_seconds(slo_target_pct: int | Decimal, period_seconds: int) -> Decimal:
    """Return the downtime allowed over ``period_seconds`` to meet ``slo_target_pct``."""
    target = _check_target(slo_target_pct)
    period = _check_int("period_seconds", period_seconds)
    if period <= 0:
        raise ValueError(f"period_seconds must be positive, got {period}")
    return Decimal(period) * (_HUNDRED - target) / _HUNDRED


def _rolling_counts(
    events: tuple[StatusEvent, ...],
    start: int,
    end: int,
    window_size: int,
    step: int,
) -> list[tuple[int, int, int, int]]:
    """Return ``(start, end, up, total)`` for every rolling window."""
    size = _check_int("window_size", window_size)
    stride = _check_int("step", step)
    if size <= 0:
        raise ValueError(f"window_size must be positive, got {size}")
    if stride <= 0:
        raise ValueError(f"step must be positive, got {stride}")
    if size > end - start:
        raise ValueError(f"window_size ({size}) exceeds the evaluation range ({end - start})")
    out: list[tuple[int, int, int, int]] = []
    w_start = start
    while w_start + size <= end:
        w_end = w_start + size
        up, total = _up_and_total(events, w_start, w_end)
        out.append((w_start, w_end, up, total))
        w_start += stride
    return out


def rolling_uptime(
    events: Iterable[StatusEvent],
    window_start: int,
    window_end: int,
    window_size: int,
    step: int,
) -> list[RollingUptime]:
    """Return rolling uptime for windows of ``window_size`` every ``step`` seconds."""
    evs = _normalize_events(events)
    start, end = _check_range(window_start, window_end)
    return [
        RollingUptime(w_start, w_end, _pct(up, total))
        for w_start, w_end, up, total in _rolling_counts(evs, start, end, window_size, step)
    ]


def breach_windows(
    events: Iterable[StatusEvent],
    window_start: int,
    window_end: int,
    slo_target_pct: int | Decimal,
    window_size: int,
    step: int,
) -> list[BreachWindow]:
    """Return merged runs of rolling windows whose uptime is below the SLO target."""
    evs = _normalize_events(events)
    start, end = _check_range(window_start, window_end)
    target = _check_target(slo_target_pct)
    runs: list[BreachWindow] = []
    open_start: int | None = None
    open_end = 0
    worst = _HUNDRED + 1
    for w_start, w_end, up, total in _rolling_counts(evs, start, end, window_size, step):
        # Exact comparison: uptime < target  <=>  100 * up < target * total.
        breaching = _HUNDRED * up < target * total
        if breaching:
            pct = _pct(up, total)
            if open_start is None:
                open_start = w_start
                worst = pct
            elif pct < worst:
                worst = pct
            open_end = w_end
        elif open_start is not None:
            runs.append(BreachWindow(open_start, open_end, worst))
            open_start = None
    if open_start is not None:
        runs.append(BreachWindow(open_start, open_end, worst))
    return runs
