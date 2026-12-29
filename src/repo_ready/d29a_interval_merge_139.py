"""Merge, intersect and subtract half-open UTC timestamp intervals (d29a-139).

Pure standard library.  An :class:`Interval` is the half-open span
``[start, end)`` between two timezone-aware timestamps.  Timestamps may be
``datetime`` objects or ISO 8601 strings that carry an explicit UTC offset
(``Z`` is accepted); naive values are rejected because they cannot be placed
on a UTC timeline.  Every stored timestamp is normalised to UTC.

Public functions take any iterable of :class:`Interval` objects and return
tuples sorted by ``(start, end)``, so the output is deterministic:

- :func:`merge_intervals`: the union as disjoint, non-touching intervals.
  Intervals that overlap or touch (``a.end == b.start``) are joined.
- :func:`intersect_intervals`: the overlap of two collections.
- :func:`subtract_intervals`: the time covered by the first collection but
  not by the second.
- :func:`find_gaps`: the uncovered spans between merged intervals, optionally
  restricted to a ``window``.
- :func:`total_duration`: the summed length of the merged union.

Invalid arguments raise :class:`TypeError` when the type is wrong and
:class:`ValueError` when the value is malformed (naive or unparsable
timestamps, empty or reversed intervals).  ``None`` is never treated as an
empty collection.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Union

__all__ = [
    "Interval",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "subtract_intervals",
    "total_duration",
]

TimestampLike = Union[datetime, str]


def _coerce_timestamp(value: object, field: str) -> datetime:
    """Return ``value`` as an aware UTC datetime or raise a clear error."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} is not an ISO 8601 timestamp: {value!r}") from exc
    else:
        raise TypeError(
            f"{field} must be a datetime or ISO 8601 str, not {type(value).__name__}"
        )
    if parsed.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware, got naive {value!r}")
    try:
        return parsed.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} is out of the representable UTC range") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _coerce_timestamp(self.start, "start")
        end = _coerce_timestamp(self.end, "end")
        if start >= end:
            raise ValueError(
                f"interval must satisfy start < end, got start={start.isoformat()} "
                f"end={end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


def _as_intervals(intervals: object, name: str) -> list[Interval]:
    """Validate a collection argument and return it as a list of intervals."""
    if intervals is None:
        raise TypeError(f"{name} must be an iterable of Interval, not None")
    if isinstance(intervals, (str, bytes, Mapping)):
        raise TypeError(f"{name} must be an iterable of Interval, not {type(intervals).__name__}")
    if not isinstance(intervals, Iterable):
        raise TypeError(f"{name} must be an iterable of Interval, not {type(intervals).__name__}")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, not {type(item).__name__}"
            )
    return items


def _merged(intervals: object, name: str) -> list[Interval]:
    """Return the validated, sorted, disjoint union of ``intervals``."""
    ordered = sorted(_as_intervals(intervals, name), key=lambda iv: (iv.start, iv.end))
    merged: list[Interval] = []
    for iv in ordered:
        if merged and iv.start <= merged[-1].end:
            last = merged[-1]
            if iv.end > last.end:
                merged[-1] = Interval(last.start, iv.end)
        else:
            merged.append(iv)
    return merged


def _require_interval(value: object, name: str) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, not {type(value).__name__}")
    return value


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching spans."""
    return tuple(_merged(intervals, "intervals"))


def intersect_intervals(
    first: Iterable[Interval], second: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by both collections."""
    a = _merged(first, "first")
    b = _merged(second, "second")
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i].start, b[j].start)
        hi = min(a[i].end, b[j].end)
        if lo < hi:
            result.append(Interval(lo, hi))
        if a[i].end <= b[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract_intervals(
    minuend: Iterable[Interval], subtrahend: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by ``minuend`` but not by ``subtrahend``."""
    a = _merged(minuend, "minuend")
    b = _merged(subtrahend, "subtrahend")
    result: list[Interval] = []
    for piece in a:
        cursor = piece.start
        for cut in b:
            if cut.end <= cursor:
                continue
            if cut.start >= piece.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= piece.end:
                break
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return tuple(result)


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> tuple[Interval, ...]:
    """Return the uncovered spans of ``intervals``.

    With ``window`` the result is the part of ``window`` not covered by any
    interval.  Without it, the gaps lie between the first and last covered
    instants.  An empty collection has no gaps unless a window is given, in
    which case the whole window is one gap.
    """
    if window is not None:
        _require_interval(window, "window")
        return subtract_intervals([window], intervals)
    merged = _merged(intervals, "intervals")
    return tuple(
        Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])
    )


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the summed length of the union of ``intervals``.

    Overlapping time is counted once.
    """
    return sum((iv.duration for iv in _merged(intervals, "intervals")), timedelta(0))
