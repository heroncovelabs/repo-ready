"""Merge, intersect and subtract half-open UTC time intervals.

Pure standard library (variant d30a-099).

An :class:`Interval` covers the half-open range ``[start, end)`` of UTC
instants.  Its bounds are timezone-aware datetimes or ISO 8601 strings that
carry an explicit offset; they are normalised to aware UTC datetimes.  Naive
datetimes are rejected because their meaning is ambiguous.  Empty or reversed
intervals (``end <= start``) are malformed and raise :class:`ValueError`.

Public functions accept any non-string iterable of :class:`Interval` objects
or ``(start, end)`` pairs.  Every record is validated before any work is done,
so a single malformed record always fails the call.  Results are tuples sorted
by start, then end, which keeps the output deterministic.

Errors:

- wrong Python type for an argument or record: :class:`TypeError`;
- right type but invalid value (naive or unparsable timestamp, empty or
  reversed interval, out-of-range instant): :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Union

__all__ = [
    "Interval",
    "IntervalLike",
    "as_interval",
    "merge_intervals",
    "intersect_intervals",
    "subtract_intervals",
    "gaps",
    "total_duration",
]

TimestampLike = Union[datetime, str]
IntervalLike = Union["Interval", tuple[TimestampLike, TimestampLike]]


def _to_utc(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field}: not an ISO 8601 timestamp: {value!r}") from exc
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError(
            f"{field}: expected datetime or ISO 8601 str, got {type(value).__name__}"
        )
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field}: timestamp must be timezone-aware: {value!r}")
    try:
        return parsed.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field}: timestamp out of range: {value!r}") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if end <= start:
            raise ValueError(f"interval must satisfy start < end: {start} .. {end}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


def as_interval(record: object) -> Interval:
    """Coerce an :class:`Interval` or a ``(start, end)`` pair into an Interval."""
    if isinstance(record, Interval):
        return record
    if isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise ValueError(
                f"interval record must have exactly 2 items, got {len(record)}"
            )
        return Interval(record[0], record[1])
    raise TypeError(
        f"interval record must be Interval or (start, end) pair, "
        f"got {type(record).__name__}"
    )


def _coerce_all(records: object, name: str) -> tuple[Interval, ...]:
    if records is None or isinstance(records, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"{name} must be an iterable of intervals, not {type(records).__name__}")
    if not isinstance(records, Iterable):
        raise TypeError(f"{name} must be an iterable of intervals, not {type(records).__name__}")
    return tuple(as_interval(r) for r in records)


def _sorted_key(interval: Interval) -> tuple[datetime, datetime]:
    return (interval.start, interval.end)


def _merged(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge already-validated intervals; touching intervals are joined."""
    result: list[Interval] = []
    for current in sorted(intervals, key=_sorted_key):
        if result and current.start <= result[-1].end:
            if current.end > result[-1].end:
                result[-1] = Interval(result[-1].start, current.end)
        else:
            result.append(current)
    return result


def merge_intervals(intervals: Iterable[IntervalLike]) -> tuple[Interval, ...]:
    """Return the union of the intervals as sorted, disjoint, non-touching parts.

    Overlapping and adjacent intervals (``[a, b)`` and ``[b, c)``) are joined.
    An empty input gives an empty tuple.
    """
    return tuple(_merged(_coerce_all(intervals, "intervals")))


def intersect_intervals(
    first: Iterable[IntervalLike], second: Iterable[IntervalLike]
) -> tuple[Interval, ...]:
    """Return the parts covered by both inputs, as merged intervals."""
    a = _merged(_coerce_all(first, "first"))
    b = _merged(_coerce_all(second, "second"))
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
    return tuple(result)


def subtract_intervals(
    minuend: Iterable[IntervalLike], subtrahend: Iterable[IntervalLike]
) -> tuple[Interval, ...]:
    """Return the parts covered by ``minuend`` but not by ``subtrahend``."""
    a = _merged(_coerce_all(minuend, "minuend"))
    b = _merged(_coerce_all(subtrahend, "subtrahend"))
    result: list[Interval] = []
    j = 0
    for part in a:
        cursor = part.start
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < part.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            if cursor >= part.end:
                break
            k += 1
        if cursor < part.end:
            result.append(Interval(cursor, part.end))
    return tuple(result)


def gaps(
    intervals: Iterable[IntervalLike], window: IntervalLike | None = None
) -> tuple[Interval, ...]:
    """Report the uncovered parts between the intervals.

    Without ``window`` only the gaps between consecutive merged intervals are
    returned.  With ``window`` the uncovered parts of the window are returned,
    including any leading or trailing gap.  ``None`` means no window was given.
    """
    merged = merge_intervals(intervals)
    if window is None:
        return tuple(
            Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])
        )
    return subtract_intervals([as_interval(window)], merged)


def total_duration(intervals: Iterable[IntervalLike]) -> timedelta:
    """Return the total length of the union of the intervals (overlaps counted once)."""
    total = timedelta(0)
    for part in merge_intervals(intervals):
        total += part.duration
    return total
