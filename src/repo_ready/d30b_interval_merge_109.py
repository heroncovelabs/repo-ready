"""Half-open UTC interval utilities (variant d30b-109).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and
``end`` is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not overlap.
All timestamps are timezone-aware and are normalised to UTC. Naive datetimes
and non-UTC offsets are rejected with ``ValueError``; wrong types raise
``TypeError``. Every public function returns tuples sorted by ``(start, end)``
and holds no hidden state, so results are deterministic.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Sequence

__all__ = [
    "Interval",
    "merge_intervals",
    "intersect_intervals",
    "subtract_intervals",
    "find_gaps",
    "total_duration",
]

_ZERO = timedelta(0)


def _check_utc_datetime(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, not {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    if value.utcoffset() != _ZERO:
        raise ValueError(f"{name} must be in UTC")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _check_utc_datetime("start", self.start)
        end = _check_utc_datetime("end", self.end)
        if not start < end:
            raise ValueError("start must be strictly before end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


def _check_intervals(name: str, intervals: object) -> tuple[Interval, ...]:
    if not isinstance(intervals, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of Interval")
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name} items must be Interval, not {type(item).__name__}"
            )
    return tuple(intervals)


def _check_interval(name: str, value: object) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, not {type(value).__name__}")
    return value


def _normalize(intervals: Sequence[Interval]) -> list[Interval]:
    """Return sorted, merged, non-touching intervals."""
    merged: list[Interval] = []
    for item in sorted(intervals, key=lambda i: (i.start, i.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Union of intervals: overlapping and touching intervals are combined."""
    return tuple(_normalize(_check_intervals("intervals", intervals)))


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Intersection of two unions of intervals."""
    a = _normalize(_check_intervals("left", left))
    b = _normalize(_check_intervals("right", right))
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i].start, b[j].start)
        end = min(a[i].end, b[j].end)
        if start < end:
            result.append(Interval(start, end))
        if a[i].end < b[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract_intervals(
    base: Iterable[Interval], remove: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Parts of ``base`` not covered by ``remove``."""
    a = _normalize(_check_intervals("base", base))
    b = _normalize(_check_intervals("remove", remove))
    result: list[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        # Skip removal intervals that end before this item starts.
        while j < len(b) and b[j].end <= item.start:
            j += 1
        k = j
        while k < len(b) and b[k].start < item.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> tuple[Interval, ...]:
    """Uncovered stretches inside ``window``.

    When ``window`` is None the gaps lie between the earliest start and the
    latest end of ``intervals``. With no intervals and no window there are no
    gaps to report and an empty tuple is returned.
    """
    merged = _normalize(_check_intervals("intervals", intervals))
    if window is None:
        if not merged:
            return ()
        window = Interval(merged[0].start, merged[-1].end)
    else:
        _check_interval("window", window)
    return subtract_intervals((window,), merged)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Total covered time of the union (overlaps counted once)."""
    result = _ZERO
    for item in _normalize(_check_intervals("intervals", intervals)):
        result += item.duration
    return result
