"""Half-open UTC interval utilities (variant d29a-089).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and
``end`` is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not overlap.
Both bounds must be timezone-aware :class:`datetime.datetime` values; they are
normalised to UTC on construction.  Zero-length and reversed intervals are
rejected because they carry no time span.

Public functions accept any iterable of records, where a record is an
:class:`Interval` or a two-item ``(start, end)`` tuple.  Malformed records raise
:class:`TypeError` (wrong container or type) or :class:`ValueError` (wrong
value).  Results are tuples of canonical, non-overlapping intervals sorted by
start, so identical input always produces identical output.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple, Union

__all__ = [
    "Interval",
    "IntervalRecord",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]

IntervalRecord = Union["Interval", Tuple[datetime, datetime]]


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{field} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError(f"{field} is out of range for UTC") from exc


@dataclass(frozen=True)
class Interval:
    """A half-open UTC time span ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError("interval start must be strictly before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start

    def contains(self, moment: datetime) -> bool:
        """Return True when ``moment`` lies in ``[start, end)``."""
        point = _to_utc(moment, "moment")
        return self.start <= point < self.end


def _coerce(record: object, index: int) -> Interval:
    if isinstance(record, Interval):
        return record
    if isinstance(record, tuple):
        if len(record) != 2:
            raise ValueError(
                f"record {index} must have exactly 2 items, got {len(record)}"
            )
        return Interval(record[0], record[1])
    raise TypeError(
        f"record {index} must be an Interval or (start, end) tuple, "
        f"got {type(record).__name__}"
    )


def _coerce_all(records: object, name: str) -> Tuple[Interval, ...]:
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(
        records, Iterable
    ):
        raise TypeError(f"{name} must be an iterable of interval records")
    return tuple(_coerce(rec, i) for i, rec in enumerate(records))


def _canonical(intervals: Iterable[Interval]) -> Tuple[Interval, ...]:
    ordered = sorted(intervals, key=lambda iv: (iv.start, iv.end))
    merged: list[Interval] = []
    for iv in ordered:
        if merged and iv.start <= merged[-1].end:
            if iv.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, iv.end)
        else:
            merged.append(iv)
    return tuple(merged)


def merge_intervals(records: Iterable[IntervalRecord]) -> Tuple[Interval, ...]:
    """Merge overlapping and touching intervals into a canonical sorted tuple.

    Empty input yields an empty tuple.
    """
    return _canonical(_coerce_all(records, "records"))


def intersect_intervals(
    left: Iterable[IntervalRecord], right: Iterable[IntervalRecord]
) -> Tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    a = _canonical(_coerce_all(left, "left"))
    b = _canonical(_coerce_all(right, "right"))
    out: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i].start, b[j].start)
        end = min(a[i].end, b[j].end)
        if start < end:
            out.append(Interval(start, end))
        if a[i].end <= b[j].end:
            i += 1
        else:
            j += 1
    return tuple(out)


def subtract_intervals(
    minuend: Iterable[IntervalRecord], subtrahend: Iterable[IntervalRecord]
) -> Tuple[Interval, ...]:
    """Return the time covered by ``minuend`` but not by ``subtrahend``."""
    a = _canonical(_coerce_all(minuend, "minuend"))
    b = _canonical(_coerce_all(subtrahend, "subtrahend"))
    out: list[Interval] = []
    j = 0
    for iv in a:
        while j < len(b) and b[j].end <= iv.start:
            j += 1
        cursor = iv.start
        k = j
        while k < len(b) and b[k].start < iv.end:
            if b[k].start > cursor:
                out.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < iv.end:
            out.append(Interval(cursor, iv.end))
    return tuple(out)


def find_gaps(
    records: Iterable[IntervalRecord],
    window: Optional[IntervalRecord] = None,
) -> Tuple[Interval, ...]:
    """Report the uncovered spans between intervals.

    Without ``window``, gaps lie strictly between consecutive merged intervals.
    With ``window`` (an :class:`Interval` or ``(start, end)`` tuple; ``None``
    means not given), the result is every uncovered part of the window,
    including leading and trailing gaps.
    """
    covered = _canonical(_coerce_all(records, "records"))
    if window is None:
        return tuple(
            Interval(covered[i].end, covered[i + 1].start)
            for i in range(len(covered) - 1)
        )
    return subtract_intervals((_coerce(window, 0),), covered)


def total_duration(records: Iterable[IntervalRecord]) -> timedelta:
    """Total covered time; overlapping time is counted once."""
    total = timedelta(0)
    for iv in _canonical(_coerce_all(records, "records")):
        total += iv.duration
    return total
