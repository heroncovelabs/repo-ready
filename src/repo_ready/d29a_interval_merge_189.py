"""Merge, intersect and subtract half-open UTC time intervals (variant d29a-189).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not overlap.  Both
bounds must be timezone-aware datetimes; they are normalised to UTC.  An
interval with ``end < start`` is malformed and rejected, while an interval with
``start == end`` is empty and is dropped by every operation that normalises.

Public functions take any iterable of :class:`Interval` and return tuples
sorted by start time, so output is deterministic regardless of input order:

* :func:`merge_intervals` - union as disjoint, non-touching intervals.
* :func:`intersect_intervals` - overlap of two interval collections.
* :func:`subtract_intervals` - parts of one collection not covered by another.
* :func:`find_gaps` - uncovered time inside a window (or the overall span).
* :func:`total_duration` - covered time, counting overlaps only once.

Only the standard library is used.  Wrong types raise :class:`TypeError`;
wrong values (naive datetimes, reversed bounds) raise :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Iterable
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


@dataclass(frozen=True)
class Interval:
    """Half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if not isinstance(value, datetime):
                raise TypeError(f"Interval.{name} must be a datetime")
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"Interval.{name} must be timezone-aware")
        try:
            start = self.start.astimezone(timezone.utc)
            end = self.end.astimezone(timezone.utc)
        except OverflowError as exc:
            raise ValueError("Interval bound is out of range once set to UTC") from exc
        if end < start:
            raise ValueError("Interval.end must not be before Interval.start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (zero for an empty interval)."""
        return self.end - self.start

    @property
    def is_empty(self) -> bool:
        """True when ``start == end``."""
        return self.start == self.end


def _coerce_intervals(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, bytearray)) or not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval")
    result: list[Interval] = []
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(f"every item in {name} must be an Interval")
        result.append(item)
    return result


def _check_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval")
    return value


def _normalise(intervals: Iterable[Interval], name: str) -> list[tuple[datetime, datetime]]:
    """Sort, drop empty intervals and merge overlapping or touching ones."""
    pairs = sorted(
        ((iv.start, iv.end) for iv in _coerce_intervals(intervals, name) if not iv.is_empty),
    )
    merged: list[tuple[datetime, datetime]] = []
    for start, end in pairs:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _to_intervals(pairs: Iterable[tuple[datetime, datetime]]) -> tuple[Interval, ...]:
    return tuple(Interval(start, end) for start, end in pairs)


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union as sorted, disjoint, non-touching non-empty intervals."""
    return _to_intervals(_normalise(intervals, "intervals"))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by both collections."""
    a = _normalise(first, "first")
    b = _normalise(second, "second")
    result: list[tuple[datetime, datetime]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if start < end:
            result.append((start, end))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return _to_intervals(result)


def subtract_intervals(
    base: Iterable[Interval], removed: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the parts of ``base`` not covered by ``removed``."""
    a = _normalise(base, "base")
    b = _normalise(removed, "removed")
    result: list[tuple[datetime, datetime]] = []
    j = 0
    for start, end in a:
        cursor = start
        while j < len(b) and b[j][1] <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k][0] < end:
            if b[k][0] > cursor:
                result.append((cursor, b[k][0]))
            cursor = max(cursor, b[k][1])
            if cursor >= end:
                break
            k += 1
        if cursor < end:
            result.append((cursor, end))
    return _to_intervals(result)


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> tuple[Interval, ...]:
    """Return the uncovered parts of ``window``.

    With ``window=None`` the window is the span from the earliest start to the
    latest end of the non-empty intervals, so gaps lie strictly between them.
    With no non-empty intervals and no window there are no gaps.
    """
    merged = _normalise(intervals, "intervals")
    if window is None:
        if not merged:
            return ()
        window_iv = Interval(merged[0][0], merged[-1][1])
    else:
        window_iv = _check_interval(window, "window")
    if window_iv.is_empty:
        return ()
    return subtract_intervals((window_iv,), _to_intervals(merged))


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the covered time, counting overlapping parts only once."""
    total = timedelta(0)
    for start, end in _normalise(intervals, "intervals"):
        total += end - start
    return total
