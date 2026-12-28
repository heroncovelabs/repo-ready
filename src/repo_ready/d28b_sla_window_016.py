"""SLA window: rolling uptime percentages, downtime budgets and breach windows.

A :class:`StatusEvent` marks the second at which a service changed state:
``StatusEvent(t, up)`` means the service is up (or down) from ``t`` until the
next event.  Before the first event the service is in the ``initial_up``
state.  Windows are half-open ``[start, end)`` ranges of integer seconds, so
adjacent windows never count the same second twice.

All functions are pure and deterministic: events are validated, sorted by
timestamp and de-duplicated before use, so input order never changes a
result.  Every validation failure raises :class:`SlaWindowError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction


class SlaWindowError(ValueError):
    """Raised when events, windows or SLA targets are malformed."""


@dataclass(frozen=True)
class StatusEvent:
    """The service is ``up`` (or down) from ``timestamp`` until the next event."""

    timestamp: int
    up: bool

    def __post_init__(self) -> None:
        _check_timestamp(self.timestamp, "timestamp")
        _check_bool(self.up, "up")


@dataclass(frozen=True)
class BreachWindow:
    """A contiguous half-open ``[start, end)`` interval of downtime."""

    start: int
    end: int

    def __post_init__(self) -> None:
        _check_window(self.start, self.end)

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class SlaReport:
    """Uptime and downtime budget for one ``[start, end)`` window."""

    start: int
    end: int
    target_percent: float
    uptime_seconds: int
    downtime_seconds: int
    uptime_percent: float
    budget_seconds: float
    budget_remaining_seconds: float
    breached: bool
    breaches: tuple[BreachWindow, ...]


def normalize_events(events: Iterable[StatusEvent]) -> tuple[StatusEvent, ...]:
    """Return ``events`` sorted by timestamp with exact duplicates removed.

    Raises :class:`SlaWindowError` when ``events`` is not an iterable of
    :class:`StatusEvent` or when two events at the same timestamp disagree.
    """
    if isinstance(events, (str, bytes)) or not isinstance(events, Iterable):
        raise SlaWindowError("events must be an iterable of StatusEvent")
    by_time: dict[int, StatusEvent] = {}
    for event in events:
        if not isinstance(event, StatusEvent):
            raise SlaWindowError("events must contain only StatusEvent items")
        seen = by_time.setdefault(event.timestamp, event)
        if seen.up != event.up:
            raise SlaWindowError(f"conflicting states at timestamp {event.timestamp}")
    return tuple(by_time[timestamp] for timestamp in sorted(by_time))


def downtime_budget(target_percent: float, window_seconds: int) -> float:
    """Return the seconds of downtime ``target_percent`` allows in a window.

    ``target_percent`` is interpreted as the decimal it is written as, so
    ``downtime_budget(99.9, 86400)`` is exactly ``86.4``.
    """
    _check_target(target_percent)
    _check_positive_int(window_seconds, "window_seconds")
    allowed = Fraction(100) - Fraction(str(target_percent))
    return float(window_seconds * allowed / 100)


def breach_windows(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    *,
    initial_up: bool = True,
    min_duration: int = 0,
) -> tuple[BreachWindow, ...]:
    """Return the downtime intervals inside ``[start, end)`` in time order.

    Consecutive down events are merged and intervals are clipped to the
    window.  Intervals shorter than ``min_duration`` seconds are omitted.
    """
    _check_window(start, end)
    _check_bool(initial_up, "initial_up")
    _check_non_negative_int(min_duration, "min_duration")
    outages = _outages(normalize_events(events), start, end, initial_up)
    return tuple(window for window in outages if window.duration >= min_duration)


def evaluate_window(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    target_percent: float,
    *,
    initial_up: bool = True,
) -> SlaReport:
    """Return the :class:`SlaReport` for ``[start, end)`` against ``target_percent``."""
    _check_window(start, end)
    _check_target(target_percent)
    _check_bool(initial_up, "initial_up")
    return _report(normalize_events(events), start, end, target_percent, initial_up)


def rolling_windows(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_seconds: int,
    step_seconds: int,
    target_percent: float,
    *,
    initial_up: bool = True,
) -> tuple[SlaReport, ...]:
    """Return reports for each full window of ``window_seconds`` in ``[start, end)``.

    Windows begin at ``start`` and advance by ``step_seconds``; a trailing
    window that would extend past ``end`` is not reported, so a span shorter
    than one window yields an empty tuple.
    """
    _check_window(start, end)
    _check_positive_int(window_seconds, "window_seconds")
    _check_positive_int(step_seconds, "step_seconds")
    _check_target(target_percent)
    _check_bool(initial_up, "initial_up")
    ordered = normalize_events(events)
    return tuple(
        _report(ordered, window_start, window_start + window_seconds, target_percent, initial_up)
        for window_start in range(start, end - window_seconds + 1, step_seconds)
    )


def _report(
    ordered: tuple[StatusEvent, ...],
    start: int,
    end: int,
    target_percent: float,
    initial_up: bool,
) -> SlaReport:
    duration = end - start
    breaches = _outages(ordered, start, end, initial_up)
    downtime = sum(window.duration for window in breaches)
    budget = downtime_budget(target_percent, duration)
    return SlaReport(
        start=start,
        end=end,
        target_percent=target_percent,
        uptime_seconds=duration - downtime,
        downtime_seconds=downtime,
        uptime_percent=(duration - downtime) * 100 / duration,
        budget_seconds=budget,
        budget_remaining_seconds=budget - downtime,
        breached=downtime > budget,
        breaches=breaches,
    )


def _outages(
    ordered: tuple[StatusEvent, ...], start: int, end: int, initial_up: bool
) -> tuple[BreachWindow, ...]:
    up = initial_up
    for event in ordered:
        if event.timestamp > start:
            break
        up = event.up
    outages: list[BreachWindow] = []
    down_since = None if up else start
    for event in ordered:
        if event.timestamp <= start:
            continue
        if event.timestamp >= end:
            break
        if event.up and down_since is not None:
            outages.append(BreachWindow(down_since, event.timestamp))
            down_since = None
        elif not event.up and down_since is None:
            down_since = event.timestamp
    if down_since is not None:
        outages.append(BreachWindow(down_since, end))
    return tuple(outages)


def _check_timestamp(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlaWindowError(f"{name} must be an int")
    if value < 0:
        raise SlaWindowError(f"{name} must be non-negative")


def _check_window(start: object, end: object) -> None:
    _check_timestamp(start, "start")
    _check_timestamp(end, "end")
    if end <= start:
        raise SlaWindowError("end must be greater than start")


def _check_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise SlaWindowError(f"{name} must be a bool")


def _check_positive_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SlaWindowError(f"{name} must be a positive int")


def _check_non_negative_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SlaWindowError(f"{name} must be a non-negative int")


def _check_target(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SlaWindowError("target_percent must be a number")
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise SlaWindowError("target_percent must be between 0 and 100")
