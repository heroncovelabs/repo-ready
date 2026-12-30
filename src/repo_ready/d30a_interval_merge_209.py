"""Set operations on half-open UTC timestamp intervals (variant d30a-209).

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is not.  :func:`merge_intervals`, :func:`intersect_intervals`,
:func:`subtract_intervals` and :func:`find_gaps` accept intervals in any order
and return a sorted tuple of disjoint, non-adjacent intervals.  Durations are
exact ``timedelta`` values.

Validation is fail-closed: anything not recognised raises
:class:`IntervalError`.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_intervals",
    "parse_timestamp",
    "subtract_intervals",
    "total_duration",
]

_RECORD_KEYS = frozenset({"start", "end"})
_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?(?:Z|\+00:00)"
)


class IntervalError(ValueError):
    """Raised for any invalid timestamp, record, interval or collection."""


@dataclass(frozen=True, order=True)
class Interval:
    """The half-open interval ``[start, end)`` between two UTC datetimes.

    Both bounds must be timezone-aware with a zero UTC offset, and ``start``
    must be strictly before ``end``.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
                raise IntervalError(f"{name} must be a UTC datetime, got {value!r}")
            object.__setattr__(self, name, value.replace(tzinfo=timezone.utc))
        if self.start >= self.end:
            raise IntervalError("start must be before end")

    @property
    def duration(self) -> timedelta:
        """The exact length of the interval."""
        return self.end - self.start


def parse_timestamp(text: str) -> datetime:
    """Parse ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by ``Z`` or ``+00:00``."""
    match = _TIMESTAMP_RE.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        raise IntervalError(f"invalid UTC timestamp: {text!r}")
    *fields, fraction = match.groups()
    microsecond = int((fraction or "").ljust(6, "0"))
    try:
        return datetime(*map(int, fields), microsecond, tzinfo=timezone.utc)
    except ValueError as exc:
        raise IntervalError(f"invalid UTC timestamp: {text!r}: {exc}") from exc


def parse_intervals(records: Iterable[Mapping[str, str]]) -> tuple[Interval, ...]:
    """Parse ``{"start": ..., "end": ...}`` records, keeping their order."""
    parsed = []
    for index, record in enumerate(_iterate(records, "records")):
        if not isinstance(record, Mapping) or set(record) != _RECORD_KEYS:
            raise IntervalError(f"record {index}: expected exactly the keys 'start' and 'end'")
        try:
            interval = Interval(parse_timestamp(record["start"]), parse_timestamp(record["end"]))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from exc
        parsed.append(interval)
    return tuple(parsed)


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union, joining overlapping and adjacent intervals."""
    items = list(_iterate(intervals, "intervals"))
    for item in items:
        if not isinstance(item, Interval):
            raise IntervalError(f"expected an Interval, got {item!r}")
    merged: list[Interval] = []
    for item in sorted(items):
        if merged and item.start <= merged[-1].end:
            merged[-1] = Interval(merged[-1].start, max(merged[-1].end, item.end))
        else:
            merged.append(item)
    return tuple(merged)


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    others = merge_intervals(right)
    shared = []
    for item in merge_intervals(left):
        for other in others:
            start = max(item.start, other.start)
            end = min(item.end, other.end)
            if start < end:
                shared.append(Interval(start, end))
    return tuple(shared)


def subtract_intervals(
    base: Iterable[Interval], removed: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``removed``."""
    holes = merge_intervals(removed)
    remaining = []
    for item in merge_intervals(base):
        cursor = item.start
        for hole in holes:
            if hole.end <= cursor or hole.start >= item.end:
                continue
            if hole.start > cursor:
                remaining.append(Interval(cursor, hole.start))
            cursor = hole.end
        if cursor < item.end:
            remaining.append(Interval(cursor, item.end))
    return tuple(remaining)


def find_gaps(
    intervals: Iterable[Interval], window: Interval | None = None
) -> tuple[Interval, ...]:
    """Return the uncovered time inside ``window``.

    Without a ``window``, report only the gaps between the first start and the
    last end; an empty input then has no gaps.
    """
    merged = merge_intervals(intervals)
    if window is None:
        if not merged:
            return ()
        window = Interval(merged[0].start, merged[-1].end)
    return subtract_intervals((window,), merged)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the exact covered time, counting overlaps only once."""
    return sum((item.duration for item in merge_intervals(intervals)), timedelta(0))


def _iterate(values: object, name: str) -> Iterable:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise IntervalError(f"{name} must be an iterable of items, got {type(values).__name__}")
    return values
