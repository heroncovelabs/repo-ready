"""SLA window arithmetic over service status events (variant d28b-006).

A :class:`StatusEvent` records that a service became up or down at an integer
``timestamp`` (seconds).  The status is a step function: each event holds
until the next one, and before the first event the service is assumed to be
in the ``initial_up`` state.  Windows are half-open ``[start, end)``.

:func:`downtime_intervals` lists the outages inside a window,
:func:`compute_sla` summarises one window against an uptime target,
:func:`rolling_uptime` evaluates fixed-size windows stepped across a range and
:func:`breach_windows` keeps only the rolling windows that exceeded their
downtime budget.  Events may be given in any order; results are always sorted
by time.  Invalid input raises :class:`SlaWindowError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


class SlaWindowError(ValueError):
    """Raised for malformed events, windows or targets."""


@dataclass(frozen=True, order=True)
class StatusEvent:
    """The service became up (``up=True``) or down at ``timestamp``."""

    timestamp: int
    up: bool

    def __post_init__(self) -> None:
        _require_int("timestamp", self.timestamp, minimum=0)
        if not isinstance(self.up, bool):
            raise SlaWindowError(f"up must be a bool, got {type(self.up).__name__}")


@dataclass(frozen=True)
class Outage:
    """A half-open ``[start, end)`` interval during which the service was down."""

    start: int
    end: int

    @property
    def duration_s(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class SlaReport:
    """Uptime summary of the window ``[window_start, window_end)``.

    ``budget_s`` is the downtime allowed by ``target_pct`` and
    ``budget_remaining_s`` is negative once the budget is overspent, which is
    exactly when ``breached`` is true.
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
    def duration_s(self) -> int:
        return self.window_end - self.window_start


def downtime_budget(window_s: int, target_pct: float) -> float:
    """Return the seconds of downtime ``target_pct`` allows in ``window_s``."""
    _require_int("window_s", window_s, minimum=1)
    target = _validate_target(target_pct)
    return window_s * (100.0 - target) / 100.0


def downtime_intervals(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    *,
    initial_up: bool = True,
) -> tuple[Outage, ...]:
    """Return the outages within ``[start, end)``, clipped to the window."""
    _validate_range(start, end)
    _validate_initial_up(initial_up)
    return _outages(_normalize_events(events), start, end, initial_up)


def compute_sla(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    target_pct: float,
    *,
    initial_up: bool = True,
) -> SlaReport:
    """Summarise uptime in ``[start, end)`` against ``target_pct``."""
    _validate_range(start, end)
    _validate_initial_up(initial_up)
    target = _validate_target(target_pct)
    return _report(_normalize_events(events), start, end, target, initial_up)


def rolling_uptime(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_s: int,
    step_s: int,
    target_pct: float,
    *,
    initial_up: bool = True,
) -> tuple[SlaReport, ...]:
    """Return reports for windows of ``window_s`` stepped by ``step_s``.

    The first window is ``[start, start + window_s)``; windows advance by
    ``step_s`` while they still fit inside ``[start, end)``.
    """
    _validate_range(start, end)
    _require_int("window_s", window_s, minimum=1)
    _require_int("step_s", step_s, minimum=1)
    if window_s > end - start:
        raise SlaWindowError(
            f"window_s ({window_s}) exceeds the range length ({end - start})"
        )
    _validate_initial_up(initial_up)
    target = _validate_target(target_pct)
    ordered = _normalize_events(events)
    return tuple(
        _report(ordered, window_start, window_start + window_s, target, initial_up)
        for window_start in range(start, end - window_s + 1, step_s)
    )


def breach_windows(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_s: int,
    step_s: int,
    target_pct: float,
    *,
    initial_up: bool = True,
) -> tuple[SlaReport, ...]:
    """Return the :func:`rolling_uptime` windows that breached ``target_pct``."""
    reports = rolling_uptime(
        events, start, end, window_s, step_s, target_pct, initial_up=initial_up
    )
    return tuple(report for report in reports if report.breached)


def _report(
    ordered: tuple[StatusEvent, ...],
    start: int,
    end: int,
    target: float,
    initial_up: bool,
) -> SlaReport:
    outages = _outages(ordered, start, end, initial_up)
    total = end - start
    downtime = sum(outage.duration_s for outage in outages)
    budget = total * (100.0 - target) / 100.0
    return SlaReport(
        window_start=start,
        window_end=end,
        target_pct=target,
        downtime_s=downtime,
        uptime_pct=100.0 * (total - downtime) / total,
        budget_s=budget,
        budget_remaining_s=budget - downtime,
        breached=downtime > budget,
        outages=outages,
    )


def _outages(
    ordered: tuple[StatusEvent, ...], start: int, end: int, initial_up: bool
) -> tuple[Outage, ...]:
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
        if not event.up and down_since is None:
            down_since = event.timestamp
        elif event.up and down_since is not None:
            outages.append(Outage(down_since, event.timestamp))
            down_since = None
    if down_since is not None:
        outages.append(Outage(down_since, end))
    return tuple(outages)


def _normalize_events(events: Iterable[StatusEvent]) -> tuple[StatusEvent, ...]:
    """Sort events by time, collapsing exact duplicates.

    Two events at the same timestamp with different states are contradictory
    and rejected.
    """
    if isinstance(events, (str, bytes)):
        raise SlaWindowError("events must be an iterable of StatusEvent")
    try:
        items = list(events)
    except TypeError:
        raise SlaWindowError("events must be an iterable of StatusEvent") from None
    by_time: dict[int, StatusEvent] = {}
    for event in items:
        if not isinstance(event, StatusEvent):
            raise SlaWindowError(f"expected StatusEvent, got {type(event).__name__}")
        previous = by_time.setdefault(event.timestamp, event)
        if previous.up != event.up:
            raise SlaWindowError(
                f"conflicting status events at timestamp {event.timestamp}"
            )
    return tuple(by_time[timestamp] for timestamp in sorted(by_time))


def _require_int(name: str, value: object, *, minimum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlaWindowError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise SlaWindowError(f"{name} must be >= {minimum}, got {value}")


def _validate_range(start: int, end: int) -> None:
    _require_int("start", start, minimum=0)
    _require_int("end", end, minimum=0)
    if end <= start:
        raise SlaWindowError(f"end ({end}) must be greater than start ({start})")


def _validate_initial_up(initial_up: bool) -> None:
    if not isinstance(initial_up, bool):
        raise SlaWindowError(
            f"initial_up must be a bool, got {type(initial_up).__name__}"
        )


def _validate_target(target_pct: float) -> float:
    if isinstance(target_pct, bool) or not isinstance(target_pct, (int, float)):
        raise SlaWindowError(
            f"target_pct must be a number, got {type(target_pct).__name__}"
        )
    if not math.isfinite(target_pct) or not 0 <= target_pct <= 100:
        raise SlaWindowError(f"target_pct must be within [0, 100], got {target_pct}")
    return float(target_pct)
