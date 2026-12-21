"""Rolling service availability from downtime interval logs.

``calculate_uptime`` takes a list of :class:`DowntimeInterval` records (epoch
seconds, half-open ``[start, end)``) and reports the availability percentage
over the rolling windows that end at ``now``:

- ``24h``: the last 86 400 seconds;
- ``7d``: the last 604 800 seconds;
- ``30d``: the last 2 592 000 seconds.

Overlapping or touching intervals are merged before measuring, so downtime is
never counted twice, and intervals are clipped to each window, so downtime
before the window start or after ``now`` is ignored.  Only the Python standard
library is used and results are rounded deterministically, so identical inputs
always yield identical reports.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_WINDOWS",
    "DowntimeInterval",
    "UptimeReport",
    "WindowAvailability",
    "calculate_uptime",
    "merge_intervals",
]

DEFAULT_WINDOWS: tuple[tuple[str, int], ...] = (
    ("24h", 24 * 60 * 60),
    ("7d", 7 * 24 * 60 * 60),
    ("30d", 30 * 24 * 60 * 60),
)


def _check_timestamp(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return value


@dataclass(frozen=True)
class DowntimeInterval:
    """One outage, from ``start`` (inclusive) to ``end`` (exclusive), in epoch seconds."""

    start: float
    end: float

    def __post_init__(self) -> None:
        _check_timestamp(self.start, "start")
        _check_timestamp(self.end, "end")
        if self.end < self.start:
            raise ValueError("end must not be earlier than start")

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class WindowAvailability:
    """Availability over one rolling window."""

    label: str
    window_seconds: int
    downtime_seconds: float
    availability_percent: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "window_seconds": self.window_seconds,
            "downtime_seconds": self.downtime_seconds,
            "availability_percent": self.availability_percent,
        }


@dataclass(frozen=True)
class UptimeReport:
    """Availability for every requested window, measured up to ``now``."""

    now: float
    windows: tuple[WindowAvailability, ...]

    def get(self, label: str) -> WindowAvailability:
        for window in self.windows:
            if window.label == label:
                return window
        raise KeyError(label)

    def to_dict(self) -> dict[str, Any]:
        return {"now": self.now, "windows": [window.to_dict() for window in self.windows]}


def merge_intervals(intervals: Iterable[DowntimeInterval]) -> list[DowntimeInterval]:
    """Return ``intervals`` sorted and with overlapping or touching ones merged.

    Zero-length intervals carry no downtime and are dropped.
    """
    items = list(intervals)
    if not all(isinstance(item, DowntimeInterval) for item in items):
        raise TypeError("intervals must contain DowntimeInterval instances")
    merged: list[DowntimeInterval] = []
    for interval in sorted(items, key=lambda item: (item.start, item.end)):
        if interval.duration == 0:
            continue
        if merged and interval.start <= merged[-1].end:
            last = merged[-1]
            merged[-1] = DowntimeInterval(last.start, max(last.end, interval.end))
        else:
            merged.append(interval)
    return merged


def _check_windows(windows: Iterable[tuple[str, int]]) -> tuple[tuple[str, int], ...]:
    checked = tuple(windows)
    if not checked:
        raise ValueError("windows must not be empty")
    labels: set[str] = set()
    for label, seconds in checked:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("window label must be a non-empty string")
        if label in labels:
            raise ValueError(f"duplicate window label {label!r}")
        labels.add(label)
        if isinstance(seconds, bool) or not isinstance(seconds, int):
            raise TypeError("window length must be an integer number of seconds")
        if seconds <= 0:
            raise ValueError("window length must be positive")
    return checked


def calculate_uptime(
    intervals: Iterable[DowntimeInterval],
    now: float,
    windows: Iterable[tuple[str, int]] = DEFAULT_WINDOWS,
    *,
    precision: int = 4,
) -> UptimeReport:
    """Compute availability percentages for each rolling window ending at ``now``.

    ``windows`` is a sequence of ``(label, length_in_seconds)`` pairs and
    defaults to :data:`DEFAULT_WINDOWS`.  Percentages are rounded to
    ``precision`` decimal places.
    """
    _check_timestamp(now, "now")
    if isinstance(precision, bool) or not isinstance(precision, int):
        raise TypeError("precision must be an integer")
    if precision < 0:
        raise ValueError("precision must be non-negative")
    checked_windows = _check_windows(windows)
    if isinstance(intervals, (str, bytes)):
        raise TypeError("intervals must be an iterable of DowntimeInterval")
    merged = merge_intervals(intervals)

    results: list[WindowAvailability] = []
    for label, seconds in checked_windows:
        window_start = now - seconds
        downtime = 0.0
        for interval in merged:
            overlap = min(interval.end, now) - max(interval.start, window_start)
            if overlap > 0:
                downtime += overlap
        availability = round(100.0 * (seconds - downtime) / seconds, precision)
        results.append(WindowAvailability(label, seconds, downtime, availability))
    return UptimeReport(now, tuple(results))
