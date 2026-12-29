"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library (variant d29a-099).

An :class:`Interval` covers the half-open range ``[start, end)``: ``start`` is
included, ``end`` is excluded, so ``[a, b)`` and ``[b, c)`` touch without
overlapping. Both bounds are normalised to timezone-aware UTC datetimes.
Accepted bound values are timezone-aware :class:`datetime.datetime` objects or
ISO-8601 strings that carry a UTC offset (for example ``"2026-01-01T00:00:00Z"``).
Naive datetimes are rejected because their UTC meaning is unknown.

Public functions take any iterable of records. A record is an :class:`Interval`
or a two-item ``(start, end)`` tuple or list. Every record is validated before
any work is done. Malformed values raise :class:`TypeError` (wrong type) or
:class:`ValueError` (right type, wrong value).

Results are tuples of :class:`Interval` sorted by ``(start, end)``, with
overlapping and touching intervals merged, so output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Union

__all__ = [
    "Interval",
    "IntervalLike",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_utc_timestamp",
    "subtract_intervals",
    "total_duration",
]

TimestampLike = Union[datetime, str]
IntervalLike = Union["Interval", tuple, list]

_UTC = timezone.utc


def parse_utc_timestamp(value: object) -> datetime:
    """Return ``value`` as a timezone-aware UTC datetime.

    Accepts an aware :class:`datetime` or an ISO-8601 string with a UTC offset.
    Raises :class:`TypeError` for any other type, and :class:`ValueError` for
    naive, unparseable or out-of-range values.
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"invalid ISO-8601 timestamp: {value!r}") from exc
    else:
        raise TypeError(
            f"timestamp must be a datetime or str, not {type(value).__name__}"
        )
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"timestamp must be timezone-aware: {value!r}")
    try:
        return parsed.astimezone(_UTC)
    except (OverflowError, OSError) as exc:
        raise ValueError(f"timestamp out of range: {value!r}") from exc


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = parse_utc_timestamp(self.start)
        end = parse_utc_timestamp(self.end)
        if not start < end:
            raise ValueError(
                f"interval start must be before end: {start.isoformat()} "
                f"!< {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start

    def overlaps(self, other: Interval) -> bool:
        """True when the two intervals share at least one instant."""
        return self.start < other.end and other.start < self.end


def _coerce_record(record: object) -> Interval:
    if isinstance(record, Interval):
        return record
    if isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise ValueError(
                f"interval record must have 2 items, got {len(record)}"
            )
        return Interval(record[0], record[1])
    raise TypeError(
        "interval record must be an Interval or a (start, end) pair, "
        f"not {type(record).__name__}"
    )


def _coerce_intervals(intervals: object, name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(
        intervals, Iterable
    ):
        raise TypeError(f"{name} must be an iterable of intervals")
    return [_coerce_record(record) for record in intervals]


def _merged(items: list[Interval]) -> list[Interval]:
    """Sort and merge overlapping or touching intervals."""
    merged: list[Interval] = []
    for item in sorted(items, key=lambda i: (i.start, i.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge_intervals(intervals: Iterable[IntervalLike]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals.

    An empty input gives an empty tuple.
    """
    return tuple(_merged(_coerce_intervals(intervals, "intervals")))


def intersect_intervals(
    first: Iterable[IntervalLike], second: Iterable[IntervalLike]
) -> tuple[Interval, ...]:
    """Return the instants covered by both inputs, as merged intervals."""
    left = _merged(_coerce_intervals(first, "first"))
    right = _merged(_coerce_intervals(second, "second"))
    result: list[Interval] = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        start = max(a.start, b.start)
        end = min(a.end, b.end)
        if start < end:
            result.append(Interval(start, end))
        if a.end < b.end:
            i += 1
        else:
            j += 1
    return tuple(_merged(result))


def subtract_intervals(
    base: Iterable[IntervalLike], removals: Iterable[IntervalLike]
) -> tuple[Interval, ...]:
    """Return the instants in ``base`` that are not in ``removals``."""
    kept = _merged(_coerce_intervals(base, "base"))
    cuts = _merged(_coerce_intervals(removals, "removals"))
    result: list[Interval] = []
    for item in kept:
        cursor = item.start
        for cut in cuts:
            if cut.end <= cursor or cut.start >= item.end:
                continue
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= item.end:
                break
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)


def find_gaps(
    intervals: Iterable[IntervalLike], window: IntervalLike
) -> tuple[Interval, ...]:
    """Return the parts of ``window`` that no interval in ``intervals`` covers.

    ``window`` is an :class:`Interval` or a ``(start, end)`` pair. Gaps are
    returned sorted and merged, and an empty tuple means full coverage.
    """
    bounds = _coerce_record(window)
    return subtract_intervals((bounds,), intervals)


def total_duration(intervals: Iterable[IntervalLike]) -> timedelta:
    """Return the total time covered by ``intervals``, counting overlaps once."""
    total = timedelta(0)
    for item in merge_intervals(intervals):
        total += item.duration
    return total
