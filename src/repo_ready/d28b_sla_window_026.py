"""SLA window arithmetic over service status events (variant d28b-026).

A :class:`StatusEvent` records that a service changed to ``up`` or down at an
integer ``timestamp`` (seconds).  The status holds until the next event; before
the first event the service is assumed to be in ``initial_up`` state (up by
default).  Windows are half-open ``[start, end)`` intervals.

* :func:`downtime_seconds` and :func:`uptime_percentage` measure one window.
* :func:`downtime_budget` compares used downtime with the allowance implied by
  an uptime target.
* :func:`rolling_uptime` samples fixed-size windows at a regular step.
* :func:`breach_windows` merges overlapping rolling windows whose uptime falls
  below a target.

Events may be supplied in any order; results are always ordered by time.
Malformed input raises :class:`SlaWindowError`.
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
        _check_int("timestamp", self.timestamp, minimum=0)
        if not isinstance(self.up, bool):
            raise SlaWindowError(f"up must be a bool, got {type(self.up).__name__}")


@dataclass(frozen=True)
class UptimeSample:
    """Measured downtime and uptime percentage for the window ``[start, end)``."""

    start: int
    end: int
    downtime_s: int
    uptime_pct: float


@dataclass(frozen=True)
class DowntimeBudget:
    """Downtime allowance for a window under an uptime target.

    ``remaining_s`` never goes below zero; ``breached`` is true once the used
    downtime exceeds the allowance.
    """

    target_pct: float
    window_s: int
    allowed_s: float
    used_s: int
    remaining_s: float
    breached: bool


@dataclass(frozen=True)
class BreachWindow:
    """A span ``[start, end)`` covered by rolling windows below the target."""

    start: int
    end: int
    worst_uptime_pct: float


def downtime_seconds(
    events: Iterable[StatusEvent], start: int, end: int, *, initial_up: bool = True
) -> int:
    """Return the seconds the service was down within ``[start, end)``."""
    _check_window(start, end)
    return _downtime(_down_intervals(events, initial_up), start, end)


def uptime_percentage(
    events: Iterable[StatusEvent], start: int, end: int, *, initial_up: bool = True
) -> float:
    """Return the uptime of ``[start, end)`` as a percentage in ``[0, 100]``."""
    _check_window(start, end)
    if end == start:
        raise SlaWindowError("window must have a positive length")
    return _percentage(_downtime(_down_intervals(events, initial_up), start, end), end - start)


def downtime_budget(target_pct: float, window_s: int, used_s: int = 0) -> DowntimeBudget:
    """Return the downtime budget of a ``window_s`` window at ``target_pct``."""
    target = _check_target(target_pct)
    _check_int("window_s", window_s, minimum=1)
    _check_int("used_s", used_s, minimum=0)
    if used_s > window_s:
        raise SlaWindowError("used_s must not exceed window_s")
    allowed = window_s * (100.0 - target) / 100.0
    return DowntimeBudget(
        target_pct=target,
        window_s=window_s,
        allowed_s=allowed,
        used_s=used_s,
        remaining_s=max(0.0, allowed - used_s),
        breached=used_s > allowed,
    )


def rolling_uptime(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_s: int,
    step_s: int | None = None,
    *,
    initial_up: bool = True,
) -> tuple[UptimeSample, ...]:
    """Sample windows ``[s, s + window_s)`` for ``s = start, start + step_s, ...``.

    Only windows that fit entirely inside ``[start, end)`` are returned, so a
    range shorter than ``window_s`` yields ``()``.  ``step_s`` defaults to
    ``window_s`` (tumbling windows).
    """
    _check_window(start, end)
    _check_int("window_s", window_s, minimum=1)
    step = window_s if step_s is None else step_s
    _check_int("step_s", step, minimum=1)
    intervals = _down_intervals(events, initial_up)
    samples = []
    for sample_start in range(start, end - window_s + 1, step):
        sample_end = sample_start + window_s
        down = _downtime(intervals, sample_start, sample_end)
        samples.append(UptimeSample(sample_start, sample_end, down, _percentage(down, window_s)))
    return tuple(samples)


def breach_windows(
    events: Iterable[StatusEvent],
    start: int,
    end: int,
    window_s: int,
    target_pct: float,
    step_s: int | None = None,
    *,
    initial_up: bool = True,
) -> tuple[BreachWindow, ...]:
    """Return merged spans of rolling windows whose uptime is below ``target_pct``.

    Rolling windows are produced as by :func:`rolling_uptime`; breaching
    windows that overlap or touch are merged into one :class:`BreachWindow`.
    """
    target = _check_target(target_pct)
    samples = rolling_uptime(events, start, end, window_s, step_s, initial_up=initial_up)
    merged: list[BreachWindow] = []
    for sample in samples:
        if sample.uptime_pct >= target:
            continue
        if merged and sample.start <= merged[-1].end:
            last = merged[-1]
            merged[-1] = BreachWindow(
                last.start, sample.end, min(last.worst_uptime_pct, sample.uptime_pct)
            )
        else:
            merged.append(BreachWindow(sample.start, sample.end, sample.uptime_pct))
    return tuple(merged)


def _check_int(name: str, value: object, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlaWindowError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise SlaWindowError(f"{name} must be >= {minimum}, got {value}")


def _check_window(start: int, end: int) -> None:
    _check_int("start", start, minimum=0)
    _check_int("end", end, minimum=0)
    if end < start:
        raise SlaWindowError(f"end ({end}) must not be before start ({start})")


def _check_target(target_pct: object) -> float:
    if isinstance(target_pct, bool) or not isinstance(target_pct, (int, float)):
        raise SlaWindowError(f"target_pct must be a number, got {type(target_pct).__name__}")
    if not math.isfinite(target_pct) or not 0 <= target_pct <= 100:
        raise SlaWindowError(f"target_pct must be within [0, 100], got {target_pct}")
    return float(target_pct)


def _down_intervals(
    events: Iterable[StatusEvent], initial_up: bool
) -> tuple[tuple[int, int | None], ...]:
    """Return sorted down intervals ``(start, end)``; ``end`` is ``None`` if open."""
    if not isinstance(initial_up, bool):
        raise SlaWindowError(f"initial_up must be a bool, got {type(initial_up).__name__}")
    if isinstance(events, (str, bytes)):
        raise SlaWindowError("events must be an iterable of StatusEvent")
    try:
        items = list(events)
    except TypeError:
        raise SlaWindowError("events must be an iterable of StatusEvent") from None
    by_time: dict[int, bool] = {}
    for event in items:
        if not isinstance(event, StatusEvent):
            raise SlaWindowError(f"expected StatusEvent, got {type(event).__name__}")
        if by_time.get(event.timestamp, event.up) != event.up:
            raise SlaWindowError(f"conflicting statuses at timestamp {event.timestamp}")
        by_time[event.timestamp] = event.up

    intervals: list[tuple[int, int | None]] = []
    # A service that starts down has been down since time zero.
    down_since: int | None = None if initial_up else 0
    for timestamp in sorted(by_time):
        if by_time[timestamp]:
            if down_since is not None and timestamp > down_since:
                intervals.append((down_since, timestamp))
            down_since = None
        elif down_since is None:
            down_since = timestamp
    if down_since is not None:
        intervals.append((down_since, None))
    return tuple(intervals)


def _downtime(intervals: tuple[tuple[int, int | None], ...], start: int, end: int) -> int:
    total = 0
    for down_start, down_end in intervals:
        overlap_end = end if down_end is None else min(end, down_end)
        total += max(0, overlap_end - max(start, down_start))
    return total


def _percentage(downtime_s: int, length_s: int) -> float:
    return 100.0 * (length_s - downtime_s) / length_s
