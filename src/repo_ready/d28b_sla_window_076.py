"""Rolling SLA uptime, downtime budgets and breach windows from status events.

Inputs
------
:class:`StatusEvent` records that a service switched to ``"up"`` or ``"down"``
at an integer ``timestamp`` (seconds).  A status holds from its event until
the next event; the last status holds until the end of the window being
measured.  Time before the first event is unknown, so windows may not start
before it.

Model
-----
For a window ``[start, end)`` with ``width = end - start``::

    downtime     = seconds inside the window whose status is "down"
    uptime_pct   = (width - downtime) * 100 / width        (4 dp, half-up)
    budget       = floor((100 - slo_percent) * window_seconds / 100)

A rolling window of ``window_seconds`` starts at the first event and advances
by ``step_seconds``; only windows that end at or before ``end`` are produced.
A rolling window *breaches* when its uptime is strictly below the SLO.
Consecutive breached windows that overlap or touch are merged into one
:class:`BreachWindow`.

All arithmetic is exact (:class:`decimal.Decimal` or ``int``); floats are
rejected.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from typing import Iterable

__all__ = [
    "UP",
    "DOWN",
    "StatusEvent",
    "RollingUptime",
    "BreachWindow",
    "normalize_events",
    "uptime_percentage",
    "downtime_budget_seconds",
    "rolling_uptime",
    "breach_windows",
]

UP = "up"
DOWN = "down"
_STATUSES = (UP, DOWN)
_HUNDRED = Decimal(100)
_PERCENT = Decimal("0.0001")


def _check_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _check_slo(slo_percent: object) -> Decimal:
    if isinstance(slo_percent, bool) or not isinstance(slo_percent, (int, Decimal)):
        raise TypeError(
            f"slo_percent must be an int or Decimal, got {type(slo_percent).__name__}"
        )
    slo = Decimal(slo_percent)
    if not slo.is_finite():
        raise ValueError(f"slo_percent must be finite, got {slo_percent!r}")
    if not Decimal(0) < slo <= _HUNDRED:
        raise ValueError(f"slo_percent must be in (0, 100], got {slo_percent!r}")
    return slo


@dataclass(frozen=True, slots=True)
class StatusEvent:
    """A service status change at ``timestamp`` seconds."""

    timestamp: int
    status: str

    def __post_init__(self) -> None:
        _check_int("timestamp", self.timestamp, 0)
        if not isinstance(self.status, str) or self.status not in _STATUSES:
            raise ValueError(f"status must be 'up' or 'down', got {self.status!r}")


@dataclass(frozen=True, slots=True)
class RollingUptime:
    """Uptime of one rolling window ``[start, end)``."""

    start: int
    end: int
    uptime_percent: Decimal
    downtime_seconds: int


@dataclass(frozen=True, slots=True)
class BreachWindow:
    """A merged span ``[start, end)`` in which rolling uptime fell below the SLO."""

    start: int
    end: int
    downtime_seconds: int
    worst_uptime_percent: Decimal


def normalize_events(events: Iterable[StatusEvent]) -> tuple[StatusEvent, ...]:
    """Return ``events`` sorted by timestamp.

    Raises ``TypeError`` for non-:class:`StatusEvent` items and ``ValueError``
    when two events share a timestamp.
    """
    items = list(events)
    for item in items:
        if not isinstance(item, StatusEvent):
            raise TypeError(f"expected StatusEvent, got {type(item).__name__}")
    ordered = tuple(sorted(items, key=lambda e: e.timestamp))
    for previous, current in zip(ordered, ordered[1:]):
        if previous.timestamp == current.timestamp:
            raise ValueError(f"duplicate status event timestamp {current.timestamp}")
    return ordered


def _require_events(events: Iterable[StatusEvent]) -> tuple[StatusEvent, ...]:
    ordered = normalize_events(events)
    if not ordered:
        raise ValueError("at least one status event is required")
    return ordered


def _downtime_seconds(events: tuple[StatusEvent, ...], start: int, end: int) -> int:
    """Seconds in ``[start, end)`` covered by "down" status.

    ``events`` must be normalized, non-empty, and start no later than ``start``.
    """
    total = 0
    for index, event in enumerate(events):
        if event.status != DOWN:
            continue
        seg_start = event.timestamp
        seg_end = events[index + 1].timestamp if index + 1 < len(events) else end
        lo = max(seg_start, start)
        hi = min(seg_end, end)
        if hi > lo:
            total += hi - lo
    return total


def _check_window(events: tuple[StatusEvent, ...], start: int, end: int) -> None:
    _check_int("start", start, 0)
    _check_int("end", end, 0)
    if end <= start:
        raise ValueError(f"end ({end}) must be greater than start ({start})")
    if start < events[0].timestamp:
        raise ValueError(
            f"window start {start} precedes first status event {events[0].timestamp}"
        )


def _percent(width: int, downtime: int) -> Decimal:
    uptime = Decimal(width - downtime) * _HUNDRED / Decimal(width)
    return uptime.quantize(_PERCENT, rounding=ROUND_HALF_UP)


def uptime_percentage(events: Iterable[StatusEvent], start: int, end: int) -> Decimal:
    """Uptime percentage of ``[start, end)``, rounded to four decimal places."""
    ordered = _require_events(events)
    _check_window(ordered, start, end)
    width = end - start
    return _percent(width, _downtime_seconds(ordered, start, end))


def downtime_budget_seconds(slo_percent: object, window_seconds: int) -> int:
    """Allowed downtime in whole seconds for an SLO over ``window_seconds``.

    The budget is rounded down so it never exceeds what the SLO permits.
    """
    slo = _check_slo(slo_percent)
    _check_int("window_seconds", window_seconds, 1)
    budget = (_HUNDRED - slo) * Decimal(window_seconds) / _HUNDRED
    return int(budget.to_integral_value(rounding=ROUND_DOWN))


def _rolling_raw(
    events: tuple[StatusEvent, ...],
    window_seconds: int,
    step_seconds: int,
    end: int,
) -> list[tuple[int, int, int]]:
    _check_int("window_seconds", window_seconds, 1)
    _check_int("step_seconds", step_seconds, 1)
    _check_int("end", end, 0)
    first = events[0].timestamp
    return [
        (start, start + window_seconds, _downtime_seconds(events, start, start + window_seconds))
        for start in range(first, end - window_seconds + 1, step_seconds)
    ]


def rolling_uptime(
    events: Iterable[StatusEvent],
    *,
    window_seconds: int,
    step_seconds: int,
    end: int,
) -> tuple[RollingUptime, ...]:
    """Uptime of each rolling window that fits entirely before ``end``.

    Windows start at the first event and advance by ``step_seconds``.
    """
    ordered = _require_events(events)
    raw = _rolling_raw(ordered, window_seconds, step_seconds, end)
    return tuple(
        RollingUptime(start, stop, _percent(stop - start, down), down)
        for start, stop, down in raw
    )


def breach_windows(
    events: Iterable[StatusEvent],
    *,
    slo_percent: object,
    window_seconds: int,
    step_seconds: int,
    end: int,
) -> tuple[BreachWindow, ...]:
    """Merged spans where rolling uptime is strictly below ``slo_percent``.

    A rolling window with downtime ``d`` of width ``w`` breaches when
    ``100 * d > (100 - slo) * w``, which is evaluated exactly.
    """
    slo = _check_slo(slo_percent)
    ordered = _require_events(events)
    raw = _rolling_raw(ordered, window_seconds, step_seconds, end)
    allowed = (_HUNDRED - slo) * Decimal(window_seconds)

    merged: list[list[int]] = []  # [start, end] of each breach span
    worst: list[Decimal] = []
    for start, stop, down in raw:
        if Decimal(down) * _HUNDRED <= allowed:
            continue
        uptime_ratio = Decimal(window_seconds - down) * _HUNDRED / Decimal(window_seconds)
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
            worst[-1] = min(worst[-1], uptime_ratio)
        else:
            merged.append([start, stop])
            worst.append(uptime_ratio)

    result = []
    for (start, stop), ratio in zip(merged, worst):
        result.append(
            BreachWindow(
                start=start,
                end=stop,
                downtime_seconds=_downtime_seconds(ordered, start, stop),
                worst_uptime_percent=ratio.quantize(_PERCENT, rounding=ROUND_HALF_UP),
            )
        )
    return tuple(result)
