"""Compute SLA uptime, downtime budgets, and breach windows from status events.

A ``StatusEvent`` records that a service became up (``up=True``) or down
(``up=False``) at an integer timestamp in seconds; the state holds until the
next event.  Before the first event the service is assumed to be in
``initial_up`` state.  Windows are half-open ``[start, end)`` intervals.

``compute_sla`` reports one window: its downtime, uptime percentage, the
downtime budget allowed by a target percentage, and the individual outages.
``rolling_uptime`` slides a fixed-size window across a range in fixed steps,
and ``breach_windows`` keeps only the rolling windows whose downtime exceeds
the budget.  Events may be given in any order; they are sorted by timestamp so
the same inputs always produce identical results.  Invalid inputs raise
``SlaWindowError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


class SlaWindowError(ValueError):
    """Raised when events, window bounds, or the target are invalid."""


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlaWindowError(f"{name} must be an integer")
    return value


def _check_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise SlaWindowError(f"{name} must be a bool")


@dataclass(frozen=True)
class StatusEvent:
    """The service changed to ``up`` at ``timestamp`` (seconds)."""

    timestamp: int
    up: bool

    def __post_init__(self) -> None:
        _check_int("timestamp", self.timestamp)
        _check_bool("up", self.up)


@dataclass(frozen=True)
class Outage:
    """A maximal down interval ``[start, end)`` clipped to the window."""

    start: int
    end: int

    @property
    def duration_s(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class SlaReport:
    """SLA figures for the window ``[window_start, window_end)``.

    ``budget_remaining_s`` is negative when the budget is overspent, and
    ``breached`` is true exactly when downtime exceeds the budget.
    """

    window_start: int
    window_end: int
    target_percent: float
    downtime_s: int
    uptime_percent: float
    budget_s: float
    budget_remaining_s: float
    breached: bool
    outages: tuple[Outage, ...]

    @property
    def duration_s(self) -> int:
        return self.window_end - self.window_start


def _normalize_events(events: Iterable[StatusEvent]) -> tuple[StatusEvent, ...]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise SlaWindowError("events must be an iterable of StatusEvent")
    items = tuple(events)
    for event in items:
        if not isinstance(event, StatusEvent):
            raise SlaWindowError("events must contain only StatusEvent instances")
    ordered = tuple(sorted(items, key=lambda event: event.timestamp))
    for previous, current in zip(ordered, ordered[1:]):
        if previous.timestamp == current.timestamp:
            raise SlaWindowError(f"duplicate event timestamp {current.timestamp}")
    return ordered


def _check_target(target_percent: object) -> float:
    if isinstance(target_percent, bool) or not isinstance(target_percent, (int, float)):
        raise SlaWindowError("target_percent must be a number")
    if not math.isfinite(target_percent) or not 0 <= target_percent <= 100:
        raise SlaWindowError("target_percent must be between 0 and 100")
    return float(target_percent)


def _check_window(window_start: object, window_end: object) -> None:
    if _check_int("window_end", window_end) <= _check_int("window_start", window_start):
        raise SlaWindowError("window_end must be greater than window_start")


def _find_outages(
    events: tuple[StatusEvent, ...], window_start: int, window_end: int, initial_up: bool
) -> tuple[Outage, ...]:
    up = initial_up
    down_since = window_start
    outages: list[Outage] = []
    for event in events:
        if event.timestamp >= window_end:
            break
        if event.timestamp <= window_start:
            up = event.up
            continue
        if up and not event.up:
            down_since = event.timestamp
        elif not up and event.up:
            outages.append(Outage(down_since, event.timestamp))
        up = event.up
    if not up:
        outages.append(Outage(down_since, window_end))
    return tuple(outages)


def _report(
    events: tuple[StatusEvent, ...],
    window_start: int,
    window_end: int,
    target: float,
    initial_up: bool,
) -> SlaReport:
    outages = _find_outages(events, window_start, window_end, initial_up)
    total_s = window_end - window_start
    downtime_s = sum(outage.duration_s for outage in outages)
    budget_s = total_s * (100.0 - target) / 100.0
    return SlaReport(
        window_start=window_start,
        window_end=window_end,
        target_percent=target,
        downtime_s=downtime_s,
        uptime_percent=100.0 * (total_s - downtime_s) / total_s,
        budget_s=budget_s,
        budget_remaining_s=budget_s - downtime_s,
        breached=downtime_s > budget_s,
        outages=outages,
    )


def compute_sla(
    events: Iterable[StatusEvent],
    window_start: int,
    window_end: int,
    target_percent: float,
    initial_up: bool = True,
) -> SlaReport:
    """Report uptime and downtime budget for ``[window_start, window_end)``."""
    ordered = _normalize_events(events)
    _check_window(window_start, window_end)
    target = _check_target(target_percent)
    _check_bool("initial_up", initial_up)
    return _report(ordered, window_start, window_end, target, initial_up)


def rolling_uptime(
    events: Iterable[StatusEvent],
    range_start: int,
    range_end: int,
    window_s: int,
    step_s: int,
    target_percent: float,
    initial_up: bool = True,
) -> tuple[SlaReport, ...]:
    """Report every ``window_s`` window starting at ``range_start`` every ``step_s``.

    Only windows lying entirely within ``[range_start, range_end)`` are
    reported, in increasing start order; a range shorter than one window
    yields an empty tuple.
    """
    ordered = _normalize_events(events)
    if _check_int("range_end", range_end) < _check_int("range_start", range_start):
        raise SlaWindowError("range_end must not be before range_start")
    if _check_int("window_s", window_s) <= 0:
        raise SlaWindowError("window_s must be positive")
    if _check_int("step_s", step_s) <= 0:
        raise SlaWindowError("step_s must be positive")
    target = _check_target(target_percent)
    _check_bool("initial_up", initial_up)
    last_start = range_end - window_s
    return tuple(
        _report(ordered, start, start + window_s, target, initial_up)
        for start in range(range_start, last_start + 1, step_s)
    )


def breach_windows(
    events: Iterable[StatusEvent],
    range_start: int,
    range_end: int,
    window_s: int,
    step_s: int,
    target_percent: float,
    initial_up: bool = True,
) -> tuple[SlaReport, ...]:
    """Return the ``rolling_uptime`` windows whose downtime exceeds the budget."""
    reports = rolling_uptime(
        events, range_start, range_end, window_s, step_s, target_percent, initial_up
    )
    return tuple(report for report in reports if report.breached)
