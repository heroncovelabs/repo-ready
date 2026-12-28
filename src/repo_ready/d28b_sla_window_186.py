"""Compute SLA uptime, downtime budgets and breach windows from status events.

A service's availability is described by ``StatusEvent`` records: at
``timestamp`` (integer seconds) the service became up (``up=True``) or down
(``up=False``) and stayed that way until the next event.  The state before the
first event is given by ``initial_up``.

- ``downtime_intervals`` lists the down periods clipped to ``[start, end)``.
- ``downtime_budget`` gives the allowed downtime for a window and target.
- ``evaluate_window`` summarises one window as an ``SlaReport``.
- ``rolling_uptime`` evaluates fixed-size windows stepped across a range.
- ``breach_windows`` merges breached rolling windows into disjoint intervals.

Events may be supplied in any order; they are sorted by timestamp so the same
inputs always produce identical results.  Repeated events at one timestamp
must agree on the state.  Malformed input raises ``SlaWindowError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# Budgets are rounded so float targets such as 99.9 compare as intended.
_BUDGET_PRECISION = 9


class SlaWindowError(ValueError):
    """Raised when events, windows or targets are malformed."""


@dataclass(frozen=True)
class StatusEvent:
    """The service changed to ``up`` (or down) at ``timestamp`` seconds."""

    timestamp: int
    up: bool


@dataclass(frozen=True)
class Interval:
    """A half-open time span ``[start, end)`` in seconds."""

    start: int
    end: int

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class SlaReport:
    """Availability of one window measured against a target percentage."""

    window: Interval
    uptime_seconds: int
    downtime_seconds: int
    uptime_percent: float
    budget_seconds: float
    budget_remaining_seconds: float
    breached: bool


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlaWindowError(f"{name} must be an integer")
    return value


def _check_positive(value: object, name: str) -> int:
    number = _check_int(value, name)
    if number <= 0:
        raise SlaWindowError(f"{name} must be positive")
    return number


def _check_range(start: object, end: object) -> None:
    if _check_int(start, "start") >= _check_int(end, "end"):
        raise SlaWindowError("start must be before end")


def _check_target(target_percent: object) -> float:
    if isinstance(target_percent, bool) or not isinstance(target_percent, (int, float)):
        raise SlaWindowError("target_percent must be a number")
    if not math.isfinite(target_percent) or not 0 <= target_percent <= 100:
        raise SlaWindowError("target_percent must be between 0 and 100")
    return float(target_percent)


def _check_initial_up(initial_up: object) -> None:
    if not isinstance(initial_up, bool):
        raise SlaWindowError("initial_up must be a boolean")


def _normalise_events(events: Iterable[StatusEvent]) -> list[StatusEvent]:
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise SlaWindowError("events must be an iterable of StatusEvent")
    by_time: dict[int, bool] = {}
    for index, event in enumerate(events):
        if not isinstance(event, StatusEvent):
            raise SlaWindowError(f"events[{index}] is not a StatusEvent")
        _check_int(event.timestamp, f"events[{index}].timestamp")
        if not isinstance(event.up, bool):
            raise SlaWindowError(f"events[{index}].up must be a boolean")
        if by_time.setdefault(event.timestamp, event.up) != event.up:
            raise SlaWindowError(f"conflicting states at timestamp {event.timestamp}")
    return [StatusEvent(ts, by_time[ts]) for ts in sorted(by_time)]


def _down_spans(
    events: list[StatusEvent], start: int, end: int, initial_up: bool
) -> tuple[Interval, ...]:
    spans: list[Interval] = []
    up = initial_up
    cursor = start
    for event in events:
        if event.timestamp >= end:
            break
        if event.timestamp > cursor:
            if not up:
                spans.append(Interval(cursor, event.timestamp))
            cursor = event.timestamp
        up = event.up
    if not up:
        spans.append(Interval(cursor, end))
    merged: list[Interval] = []
    for span in spans:
        if merged and merged[-1].end == span.start:
            merged[-1] = Interval(merged[-1].start, span.end)
        else:
            merged.append(span)
    return tuple(merged)


def _report(
    events: list[StatusEvent], start: int, end: int, target: float, initial_up: bool
) -> SlaReport:
    total = end - start
    downtime = sum(span.duration for span in _down_spans(events, start, end, initial_up))
    budget = round(total * (100 - target) / 100, _BUDGET_PRECISION)
    return SlaReport(
        window=Interval(start, end),
        uptime_seconds=total - downtime,
        downtime_seconds=downtime,
        uptime_percent=(total - downtime) * 100 / total,
        budget_seconds=budget,
        budget_remaining_seconds=round(budget - downtime, _BUDGET_PRECISION),
        breached=downtime > budget,
    )


def downtime_intervals(
    events: Iterable[StatusEvent], start: int, end: int, *, initial_up: bool = True
) -> tuple[Interval, ...]:
    """Return the disjoint down periods within ``[start, end)``, in time order."""
    _check_range(start, end)
    _check_initial_up(initial_up)
    return _down_spans(_normalise_events(events), start, end, initial_up)


def downtime_budget(window_seconds: int, target_percent: float) -> float:
    """Return the downtime allowed in ``window_seconds`` at ``target_percent`` uptime."""
    window_seconds = _check_positive(window_seconds, "window_seconds")
    target = _check_target(target_percent)
    return round(window_seconds * (100 - target) / 100, _BUDGET_PRECISION)


def evaluate_window(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    target_percent: float,
    *,
    initial_up: bool = True,
) -> SlaReport:
    """Measure uptime in ``[start, end)`` against ``target_percent``."""
    _check_range(start, end)
    target = _check_target(target_percent)
    _check_initial_up(initial_up)
    return _report(_normalise_events(events), start, end, target, initial_up)


def rolling_uptime(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_seconds: int,
    step_seconds: int,
    target_percent: float,
    *,
    initial_up: bool = True,
) -> tuple[SlaReport, ...]:
    """Evaluate every full window of ``window_seconds`` stepped across ``[start, end)``.

    Windows begin at ``start``, ``start + step_seconds``, ... and only windows
    ending at or before ``end`` are reported.
    """
    _check_range(start, end)
    window_seconds = _check_positive(window_seconds, "window_seconds")
    step_seconds = _check_positive(step_seconds, "step_seconds")
    target = _check_target(target_percent)
    _check_initial_up(initial_up)
    if window_seconds > end - start:
        raise SlaWindowError("window_seconds must not exceed end - start")
    ordered = _normalise_events(events)
    return tuple(
        _report(ordered, begin, begin + window_seconds, target, initial_up)
        for begin in range(start, end - window_seconds + 1, step_seconds)
    )


def breach_windows(reports: Sequence[SlaReport]) -> tuple[Interval, ...]:
    """Merge the windows of breached reports into disjoint intervals in time order."""
    if isinstance(reports, (str, bytes)) or not isinstance(reports, Sequence):
        raise SlaWindowError("reports must be a sequence of SlaReport")
    windows: list[Interval] = []
    for index, report in enumerate(reports):
        if not isinstance(report, SlaReport):
            raise SlaWindowError(f"reports[{index}] is not an SlaReport")
        if report.breached:
            windows.append(report.window)
    merged: list[Interval] = []
    for window in sorted(windows, key=lambda w: (w.start, w.end)):
        if merged and window.start <= merged[-1].end:
            last = merged[-1]
            merged[-1] = Interval(last.start, max(last.end, window.end))
        else:
            merged.append(window)
    return tuple(merged)
