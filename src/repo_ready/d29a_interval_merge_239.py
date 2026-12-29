"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: ``start``
is included and ``end`` is excluded, so ``[0, 1)`` and ``[1, 2)`` touch and
their union is ``[0, 2)``.

Both bounds must be timezone-aware :class:`datetime.datetime` values.  They are
converted to UTC on construction, so intervals written in different offsets
compare equal when they describe the same instant range.  Naive datetimes,
non-datetime bounds, empty intervals (``start >= end``) and non-:class:`Interval`
items raise immediately.

Public functions:

- :func:`merge_intervals`: sorted, non-overlapping, non-touching union.
- :func:`intersect_intervals`: the instants covered by both inputs.
- :func:`subtract_intervals`: the instants covered by the first input but not
  by the second.
- :func:`find_gaps`: the uncovered stretches inside a window, or between the
  merged intervals when no window is given.
- :func:`total_duration`: the exact total length of the merged union.

Every result is a list of :class:`Interval` sorted by ``start``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]

_UTC = timezone.utc


def _to_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, not {type(value).__name__}")
    if value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    try:
        return value.astimezone(_UTC)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} is out of range when converted to UTC") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise ValueError("interval must satisfy start < end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval; always positive."""
        return self.end - self.start


def _check_intervals(values: object, field: str) -> list[Interval]:
    if isinstance(values, (str, bytes, bytearray, Interval)) or not isinstance(
        values, Iterable
    ):
        raise TypeError(f"{field} must be an iterable of Interval")
    items: list[Interval] = []
    for index, item in enumerate(values):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{field}[{index}] must be an Interval, not {type(item).__name__}"
            )
        items.append(item)
    return items


def _check_window(window: object) -> Interval | None:
    if window is None:
        return None
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval or None, not {type(window).__name__}")
    return window


def _merged(items: list[Interval]) -> list[Interval]:
    ordered = sorted(items, key=lambda iv: (iv.start, iv.end))
    result: list[Interval] = []
    for iv in ordered:
        if result and iv.start <= result[-1].end:
            if iv.end > result[-1].end:
                result[-1] = Interval(result[-1].start, iv.end)
        else:
            result.append(iv)
    return result


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals."""
    return _merged(_check_intervals(intervals, "intervals"))


def _pairwise_intersect(a: list[Interval], b: list[Interval]) -> list[Interval]:
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i].start, b[j].start)
        end = min(a[i].end, b[j].end)
        if start < end:
            result.append(Interval(start, end))
        if a[i].end <= b[j].end:
            i += 1
        else:
            j += 1
    return result


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by both ``first`` and ``second``."""
    a = _merged(_check_intervals(first, "first"))
    b = _merged(_check_intervals(second, "second"))
    return _pairwise_intersect(a, b)


def _subtract_merged(a: list[Interval], b: list[Interval]) -> list[Interval]:
    result: list[Interval] = []
    j = 0
    for iv in a:
        start = iv.start
        while j < len(b) and b[j].end <= start:
            j += 1
        k = j
        while k < len(b) and b[k].start < iv.end:
            if b[k].start > start:
                result.append(Interval(start, b[k].start))
            start = max(start, b[k].end)
            k += 1
        if start < iv.end:
            result.append(Interval(start, iv.end))
    return result


def subtract_intervals(
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> list[Interval]:
    """Return the instants covered by ``minuend`` but not by ``subtrahend``."""
    a = _merged(_check_intervals(minuend, "minuend"))
    b = _merged(_check_intervals(subtrahend, "subtrahend"))
    return _subtract_merged(a, b)


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> list[Interval]:
    """Report the uncovered stretches.

    With ``window``, return the parts of the window that no interval covers.
    Without it, return the gaps between consecutive merged intervals, which
    is empty when the input is empty or forms a single contiguous block.
    """
    merged = _merged(_check_intervals(intervals, "intervals"))
    checked_window = _check_window(window)
    if checked_window is not None:
        return _subtract_merged([checked_window], merged)
    return [
        Interval(prev.end, nxt.start) for prev, nxt in _pairs(merged)
    ]


def _pairs(items: list[Interval]) -> Iterator[tuple[Interval, Interval]]:
    for index in range(len(items) - 1):
        yield items[index], items[index + 1]


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the exact total length of the union of ``intervals``."""
    total = timedelta(0)
    for iv in _merged(_check_intervals(intervals, "intervals")):
        total += iv.duration
    return total
