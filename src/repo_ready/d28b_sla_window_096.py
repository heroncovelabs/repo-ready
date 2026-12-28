"""Deterministic SLA window calculations from service status events (variant d28b-096).

A service's history is a sequence of :class:`StatusEvent` values, each marking
the instant (integer seconds) at which the service became up or down.  The
state before the first event is given by ``initial_up``.  Windows are half-open
``[start, end)``: an event exactly at ``start`` applies to the whole window and
an event exactly at ``end`` is ignored.

* :func:`downtime_budget` returns the downtime allowed by an uptime target.
* :func:`compute_sla` reports uptime, downtime budget and outages for one window.
* :func:`rolling_sla` slides a fixed-size window across a time range.
* :func:`breach_windows` keeps only the rolling windows that exceed their budget.

Events may be given in any order; they are sorted by timestamp, so results do
not depend on input ordering.  Two events at the same timestamp with different
states are ambiguous and rejected.  Invalid input raises :class:`SlaWindowError`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


class SlaWindowError(ValueError):
    """Raised when SLA window inputs are malformed."""


@dataclass(frozen=True)
class StatusEvent:
    """The service became up (``up=True``) or down (``up=False``) at ``at``."""

    at: int
    up: bool

    def __post_init__(self) -> None:
        _require_int(self.at, "event timestamp")
        _require_bool(self.up, "event state")


@dataclass(frozen=True)
class Outage:
    """A contiguous down interval ``[start, end)`` clipped to its window."""

    start: int
    end: int

    @property
    def duration_s(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class SlaReport:
    """SLA figures for the window ``[window_start, window_end)``.

    ``budget_remaining_s`` is negative when the window is in breach.
    """

    window_start: int
    window_end: int
    target_pct: float
    downtime_s: int
    uptime_pct: float
    budget_s: float
    budget_remaining_s: float
    breached: bool
    outages: tuple[Outage, ...]

    @property
    def total_s(self) -> int:
        return self.window_end - self.window_start


def downtime_budget(total_s: int, target_pct: float) -> float:
    """Return the seconds of downtime ``target_pct`` allows over ``total_s``."""
    _require_int(total_s, "total_s")
    if total_s <= 0:
        raise SlaWindowError("total_s must be positive")
    return total_s * (100 - _validate_target(target_pct)) / 100


def compute_sla(
    events: Sequence[StatusEvent],
    window_start: int,
    window_end: int,
    target_pct: float,
    *,
    initial_up: bool = True,
) -> SlaReport:
    """Report uptime and outages for ``events`` over ``[window_start, window_end)``."""
    _require_window(window_start, window_end)
    target = _validate_target(target_pct)
    _require_bool(initial_up, "initial_up")
    return _report(_sorted_events(events), window_start, window_end, target, initial_up)


def rolling_sla(
    events: Sequence[StatusEvent],
    start: int,
    end: int,
    window_s: int,
    step_s: int,
    target_pct: float,
    *,
    initial_up: bool = True,
) -> tuple[SlaReport, ...]:
    """Report every ``window_s`` window starting at ``start`` and every ``step_s`` after.

    Only windows that fit entirely inside ``[start, end)`` are reported, so a
    range shorter than ``window_s`` yields an empty tuple.
    """
    _require_window(start, end)
    for value, name in ((window_s, "window_s"), (step_s, "step_s")):
        _require_int(value, name)
        if value <= 0:
            raise SlaWindowError(f"{name} must be positive")
    target = _validate_target(target_pct)
    _require_bool(initial_up, "initial_up")
    ordered = _sorted_events(events)
    return tuple(
        _report(ordered, window_start, window_start + window_s, target, initial_up)
        for window_start in range(start, end - window_s + 1, step_s)
    )


def breach_windows(
    events: Sequence[StatusEvent],
    start: int,
    end: int,
    window_s: int,
    step_s: int,
    target_pct: float,
    *,
    initial_up: bool = True,
) -> tuple[SlaReport, ...]:
    """Return the :func:`rolling_sla` windows whose downtime exceeds the budget."""
    reports = rolling_sla(events, start, end, window_s, step_s, target_pct, initial_up=initial_up)
    return tuple(report for report in reports if report.breached)


def _report(
    events: tuple[StatusEvent, ...],
    window_start: int,
    window_end: int,
    target: float,
    initial_up: bool,
) -> SlaReport:
    up = initial_up
    for event in events:
        if event.at > window_start:
            break
        up = event.up

    outages: list[Outage] = []
    down_since = None if up else window_start
    for event in events:
        if event.at <= window_start:
            continue
        if event.at >= window_end:
            break
        if event.up and down_since is not None:
            outages.append(Outage(down_since, event.at))
            down_since = None
        elif not event.up and down_since is None:
            down_since = event.at
    if down_since is not None:
        outages.append(Outage(down_since, window_end))

    total = window_end - window_start
    downtime = sum(outage.duration_s for outage in outages)
    budget = downtime_budget(total, target)
    return SlaReport(
        window_start=window_start,
        window_end=window_end,
        target_pct=target,
        downtime_s=downtime,
        uptime_pct=100 * (total - downtime) / total,
        budget_s=budget,
        budget_remaining_s=budget - downtime,
        breached=downtime > budget,
        outages=tuple(outages),
    )


def _sorted_events(events: Sequence[StatusEvent]) -> tuple[StatusEvent, ...]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise SlaWindowError("events must be a sequence of StatusEvent")
    seen: dict[int, bool] = {}
    for event in events:
        if not isinstance(event, StatusEvent):
            raise SlaWindowError("events must be a sequence of StatusEvent")
        if seen.setdefault(event.at, event.up) != event.up:
            raise SlaWindowError("conflicting states at the same timestamp")
    return tuple(StatusEvent(at, up) for at, up in sorted(seen.items()))


def _validate_target(target_pct: float) -> float:
    if isinstance(target_pct, bool) or not isinstance(target_pct, (int, float)):
        raise SlaWindowError("target_pct must be a number")
    if not math.isfinite(target_pct) or not 0 <= target_pct <= 100:
        raise SlaWindowError("target_pct must be between 0 and 100")
    return float(target_pct)


def _require_window(start: int, end: int) -> None:
    _require_int(start, "window start")
    _require_int(end, "window end")
    if end <= start:
        raise SlaWindowError("window end must be after window start")


def _require_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlaWindowError(f"{name} must be an int")


def _require_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise SlaWindowError(f"{name} must be a bool")
