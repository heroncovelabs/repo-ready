"""Half-open UTC timestamp interval utilities (variant d30b-119).

An interval ``[start, end)`` includes ``start`` and excludes ``end``. All
timestamps are timezone-aware ``datetime`` objects; they are normalised to UTC
on construction. Naive datetimes are rejected. Intervals must be non-empty
(``start < end``).

Functions return new lists sorted by ``(start, end)`` and never mutate their
inputs. Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from collections.abc import Iterable
from typing import Optional, Union

__all__ = [
    "Interval",
    "IntervalRecord",
    "merge_intervals",
    "intersect_intervals",
    "subtract_intervals",
    "gap_intervals",
    "total_duration",
]


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, not {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} is out of range for UTC: {exc}") from exc


@dataclass(frozen=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if not start < end:
            raise ValueError("interval must be non-empty: start must be before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def contains(self, moment: datetime) -> bool:
        """Return True when ``moment`` lies in ``[start, end)``."""
        point = _to_utc(moment, "moment")
        return self.start <= point < self.end


IntervalRecord = Union[Interval, tuple]


def _coerce(record: object, index: int) -> Interval:
    if isinstance(record, Interval):
        return record
    if isinstance(record, tuple):
        if len(record) != 2:
            raise ValueError(
                f"record {index} must be a (start, end) pair, got length {len(record)}"
            )
        return Interval(record[0], record[1])
    raise TypeError(
        f"record {index} must be an Interval or (start, end) tuple, "
        f"not {type(record).__name__}"
    )


def _normalise(records: object, name: str) -> list[Interval]:
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Iterable):
        raise TypeError(f"{name} must be an iterable of intervals")
    return [_coerce(record, i) for i, record in enumerate(records)]


def _merged(intervals: list[Interval]) -> list[Interval]:
    ordered = sorted(intervals, key=lambda iv: (iv.start, iv.end))
    out: list[Interval] = []
    for iv in ordered:
        if out and iv.start <= out[-1].end:
            if iv.end > out[-1].end:
                out[-1] = Interval(out[-1].start, iv.end)
        else:
            out.append(iv)
    return out


def merge_intervals(intervals: object) -> list[Interval]:
    """Merge overlapping or touching intervals into disjoint sorted intervals.

    Touching intervals such as ``[a, b)`` and ``[b, c)`` are joined into
    ``[a, c)``. An empty input yields an empty list.
    """
    return _merged(_normalise(intervals, "intervals"))


def intersect_intervals(first: object, second: object) -> list[Interval]:
    """Return the disjoint sorted intervals covered by both inputs."""
    a = _merged(_normalise(first, "first"))
    b = _merged(_normalise(second, "second"))
    out: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i].start, b[j].start)
        end = min(a[i].end, b[j].end)
        if start < end:
            out.append(Interval(start, end))
        if a[i].end < b[j].end:
            i += 1
        else:
            j += 1
    return out


def subtract_intervals(minuend: object, subtrahend: object) -> list[Interval]:
    """Return the parts of ``minuend`` not covered by ``subtrahend``."""
    a = _merged(_normalise(minuend, "minuend"))
    b = _merged(_normalise(subtrahend, "subtrahend"))
    out: list[Interval] = []
    j = 0
    for iv in a:
        cursor = iv.start
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < iv.end:
            if b[k].start > cursor:
                out.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            if cursor >= iv.end:
                break
            k += 1
        if cursor < iv.end:
            out.append(Interval(cursor, iv.end))
    return out


def gap_intervals(
    intervals: object, window: Optional[Interval] = None
) -> list[Interval]:
    """Report the uncovered gaps between intervals.

    With no ``window``, gaps are reported between the earliest start and the
    latest end of the input. With a ``window``, the uncovered parts of the
    window are reported instead. Empty input without a window has no gaps.
    """
    if window is not None and not isinstance(window, Interval):
        raise TypeError(
            f"window must be an Interval or None, not {type(window).__name__}"
        )
    merged = _merged(_normalise(intervals, "intervals"))
    if window is None:
        if not merged:
            return []
        window = Interval(merged[0].start, merged[-1].end)
    return subtract_intervals([window], merged)


def total_duration(intervals: object) -> timedelta:
    """Return the total length covered by the intervals, overlaps counted once."""
    merged = _merged(_normalise(intervals, "intervals"))
    total = timedelta(0)
    for iv in merged:
        total += iv.duration
    return total
