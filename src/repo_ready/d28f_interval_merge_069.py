"""Half-open UTC timestamp interval algebra (variant d28f-069).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[a, b)`` and ``[b, c)`` touch but do not overlap.  Both ends
must be timezone-aware datetimes; they are normalised to UTC and must satisfy
``start < end``.

Public functions take sequences of :class:`Interval` (``list`` or ``tuple``)
and return tuples of normalised, sorted, non-overlapping intervals:

* :func:`merge_intervals` - union of the inputs (touching intervals coalesce).
* :func:`intersect_intervals` - points covered by both input sets.
* :func:`subtract_intervals` - points in the first set not in the second.
* :func:`find_gaps` - uncovered parts of a bounding window.
* :func:`total_duration` - exact total covered time as a ``timedelta``.

Wrong types raise :class:`TypeError`; malformed values (naive datetimes,
empty or reversed intervals, out-of-range timestamps) raise
:class:`ValueError`.  Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Sequence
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


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open ``[start, end)`` span of UTC time."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _normalise_utc("start", self.start)
        end = _normalise_utc("end", self.end)
        if start >= end:
            raise ValueError(
                f"interval must satisfy start < end, got {start.isoformat()} "
                f"to {end.isoformat()}"
            )
        # Frozen dataclass: normalised values are stored via object.__setattr__.
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval (always positive)."""
        return self.end - self.start


def _normalise_utc(name: str, value: object) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is out of the representable UTC range") from exc


def _validate_intervals(name: str, intervals: object) -> tuple[Interval, ...]:
    if not isinstance(intervals, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of Interval")
    result: list[Interval] = []
    for index, item in enumerate(intervals):
        if not isinstance(item, Interval):
            raise TypeError(
                f"{name}[{index}] must be an Interval, got {type(item).__name__}"
            )
        result.append(item)
    return tuple(result)


def _merged(intervals: Sequence[Interval]) -> list[Interval]:
    """Sort and coalesce overlapping or touching intervals."""
    out: list[Interval] = []
    for iv in sorted(intervals, key=lambda i: (i.start, i.end)):
        if out and iv.start <= out[-1].end:
            if iv.end > out[-1].end:
                out[-1] = Interval(out[-1].start, iv.end)
        else:
            out.append(iv)
    return out


def _check_interval(name: str, value: object) -> Interval:
    if not isinstance(value, Interval):
        raise TypeError(f"{name} must be an Interval, got {type(value).__name__}")
    return value


def merge_intervals(intervals: Sequence[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching spans.

    An empty input yields an empty tuple.
    """
    return tuple(_merged(_validate_intervals("intervals", intervals)))


def intersect_intervals(
    first: Sequence[Interval], second: Sequence[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by both ``first`` and ``second``."""
    a = _merged(_validate_intervals("first", first))
    b = _merged(_validate_intervals("second", second))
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
    first: Sequence[Interval], second: Sequence[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by ``first`` but not by ``second``."""
    a = _merged(_validate_intervals("first", first))
    b = _merged(_validate_intervals("second", second))
    out: list[Interval] = []
    j = 0
    for iv in a:
        cursor = iv.start
        # Skip cut-outs that end before this interval starts.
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
    return tuple(out)


def find_gaps(
    intervals: Sequence[Interval], window: Interval
) -> tuple[Interval, ...]:
    """Return the parts of ``window`` not covered by ``intervals``."""
    _check_interval("window", window)
    return subtract_intervals([window], intervals)


def total_duration(intervals: Sequence[Interval]) -> timedelta:
    """Return the exact total time covered by ``intervals``, counting overlaps once."""
    merged = _merged(_validate_intervals("intervals", intervals))
    total = timedelta(0)
    for iv in merged:
        total += iv.duration
    return total
