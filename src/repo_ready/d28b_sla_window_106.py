"""Rolling SLA uptime, downtime budgets and breach windows (variant d28b-106).

Service status is described by a sequence of :class:`StatusEvent` transitions:
each event marks the service as up or down from its ``timestamp`` (seconds)
until the next event.  The state before the earliest event is ``initial_up``.

:func:`compute_sla` measures one half-open window ``[start, end)`` against an
uptime target and reports the downtime budget.  :func:`rolling_sla` slides a
fixed-length window across a range and merges overlapping or touching
breaching windows into breach windows.

Inputs are validated strictly (``TypeError`` for wrong types, ``ValueError``
for bad values), input order does not matter and results are deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

_Timeline = tuple[tuple[float, bool], ...]


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _check_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


@dataclass(frozen=True)
class StatusEvent:
    """The service is ``up`` (or down) from ``timestamp`` until the next event."""

    timestamp: float
    up: bool

    def __post_init__(self) -> None:
        _check_number(self.timestamp, "timestamp")
        _check_bool(self.up, "up")


@dataclass(frozen=True)
class Interval:
    """Half-open time span ``[start, end)`` in seconds."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if _check_number(self.start, "start") > _check_number(self.end, "end"):
            raise ValueError("start must not be after end")

    @property
    def duration_s(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class SlaReport:
    """Uptime and downtime budget for one window.

    ``budget_s`` is the downtime allowed by ``target_pct``;
    ``remaining_budget_s`` is negative once the budget is overspent, which is
    exactly when ``breached`` is true.  ``outages`` is sorted by start time.
    """

    window: Interval
    target_pct: float
    uptime_s: float
    downtime_s: float
    uptime_pct: float
    budget_s: float
    remaining_budget_s: float
    breached: bool
    outages: tuple[Interval, ...]


@dataclass(frozen=True)
class RollingSlaReport:
    """Result of :func:`rolling_sla`; ``reports`` are ordered by window start."""

    reports: tuple[SlaReport, ...]
    breach_windows: tuple[Interval, ...]


def _normalize(events: object) -> _Timeline:
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise TypeError("events must be a sequence of StatusEvent")
    by_time: dict[float, bool] = {}
    for event in events:
        if not isinstance(event, StatusEvent):
            raise TypeError("events must contain only StatusEvent instances")
        if by_time.setdefault(float(event.timestamp), event.up) != event.up:
            raise ValueError("conflicting status events share a timestamp")
    return tuple(sorted(by_time.items()))


def _check_window(start: object, end: object) -> tuple[float, float]:
    start_s = _check_number(start, "start")
    end_s = _check_number(end, "end")
    if start_s >= end_s:
        raise ValueError("start must be before end")
    return start_s, end_s


def _check_target(target_pct: object) -> float:
    target = _check_number(target_pct, "target_pct")
    if not 0.0 <= target <= 100.0:
        raise ValueError("target_pct must be between 0 and 100")
    return target


def _outages(
    timeline: _Timeline, start: float, end: float, initial_up: bool
) -> tuple[Interval, ...]:
    state = initial_up
    index = 0
    while index < len(timeline) and timeline[index][0] <= start:
        state = timeline[index][1]
        index += 1
    down_since = None if state else start
    outages: list[Interval] = []
    for timestamp, up in timeline[index:]:
        if timestamp >= end:
            break
        if up and down_since is not None:
            outages.append(Interval(down_since, timestamp))
            down_since = None
        elif not up and down_since is None:
            down_since = timestamp
    if down_since is not None:
        outages.append(Interval(down_since, end))
    return tuple(outages)


def _report(
    timeline: _Timeline, start: float, end: float, target_pct: float, initial_up: bool
) -> SlaReport:
    outages = _outages(timeline, start, end, initial_up)
    total = end - start
    downtime = math.fsum(outage.duration_s for outage in outages)
    budget = total * (100.0 - target_pct) / 100.0
    return SlaReport(
        window=Interval(start, end),
        target_pct=target_pct,
        uptime_s=total - downtime,
        downtime_s=downtime,
        uptime_pct=100.0 * (total - downtime) / total,
        budget_s=budget,
        remaining_budget_s=budget - downtime,
        breached=downtime > budget,
        outages=outages,
    )


def compute_sla(
    events: Sequence[StatusEvent],
    *,
    start: float,
    end: float,
    target_pct: float,
    initial_up: bool = True,
) -> SlaReport:
    """Measure uptime in ``[start, end)`` against ``target_pct`` (0-100).

    Events before ``start`` set the state at ``start``; events at or after
    ``end`` are ignored.  Duplicate events are collapsed, while events that
    disagree at the same timestamp raise ``ValueError``.
    """
    start_s, end_s = _check_window(start, end)
    target = _check_target(target_pct)
    _check_bool(initial_up, "initial_up")
    return _report(_normalize(events), start_s, end_s, target, initial_up)


def rolling_sla(
    events: Sequence[StatusEvent],
    *,
    start: float,
    end: float,
    window_s: float,
    step_s: float,
    target_pct: float,
    initial_up: bool = True,
) -> RollingSlaReport:
    """Evaluate every ``window_s`` window starting at ``start + k * step_s``.

    Only windows that fit entirely inside ``[start, end)`` are reported.
    Overlapping or touching breaching windows are merged into
    ``breach_windows``.
    """
    start_s, end_s = _check_window(start, end)
    window = _check_number(window_s, "window_s")
    step = _check_number(step_s, "step_s")
    if window <= 0.0 or step <= 0.0:
        raise ValueError("window_s and step_s must be positive")
    if window > end_s - start_s:
        raise ValueError("window_s must not exceed the range")
    target = _check_target(target_pct)
    _check_bool(initial_up, "initial_up")
    timeline = _normalize(events)

    count = int((end_s - start_s - window) // step) + 1
    reports = tuple(
        _report(timeline, start_s + k * step, start_s + k * step + window, target, initial_up)
        for k in range(count)
    )
    breaches: list[Interval] = []
    for report in reports:
        if not report.breached:
            continue
        if breaches and report.window.start <= breaches[-1].end:
            breaches[-1] = Interval(breaches[-1].start, report.window.end)
        else:
            breaches.append(report.window)
    return RollingSlaReport(reports=reports, breach_windows=tuple(breaches))
