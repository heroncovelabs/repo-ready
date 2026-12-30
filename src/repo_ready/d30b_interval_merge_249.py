"""Merge, intersect and subtract half-open UTC timestamp intervals.

An :class:`Interval` covers ``[start, end)``: ``start`` is included and
``end`` is excluded, so ``start`` must be strictly earlier than ``end``.  Both
bounds are timezone-aware UTC :class:`~datetime.datetime` values.  Records can
be parsed from mappings of the form::

    {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:30:00.5Z"}

Timestamp strings must match ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z`` exactly.

Every set operation returns a tuple of disjoint, non-touching intervals sorted
by start, independent of input ordering.  Touching intervals such as
``[a, b)`` and ``[b, c)`` merge into ``[a, c)`` because no instant separates
them.  Invalid input raises :class:`IntervalError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

_ZERO = timedelta(0)
_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?Z"
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised when a timestamp, interval or record is invalid."""


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _require_utc(self.start, "start"))
        object.__setattr__(self, "end", _require_utc(self.end, "end"))
        if self.start >= self.end:
            raise IntervalError("interval start must be earlier than end")

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """Result of :func:`summarize`.

    ``merged`` and ``gaps`` are sorted by start.  ``span`` is the smallest
    interval containing every input, or ``None`` when there was no input, so
    ``covered + gap_total == span.duration`` whenever ``span`` is set.
    """

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta
    span: Interval | None


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z`` UTC timestamp."""
    if not isinstance(text, str):
        raise IntervalError("timestamp must be a string")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError("timestamp must match YYYY-MM-DDTHH:MM:SS[.ffffff]Z")
    year, month, day, hour, minute, second, fraction = match.groups()
    microsecond = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year),
            int(month),
            int(day),
            int(hour),
            int(minute),
            int(second),
            microsecond,
            tzinfo=timezone.utc,
        )
    except ValueError:
        raise IntervalError("timestamp is out of range") from None


def parse_interval(record: Mapping[str, Any]) -> Interval:
    """Build an :class:`Interval` from a mapping with exactly ``start``/``end``.

    Each bound may be a timestamp string or a UTC-aware datetime.
    """
    if not isinstance(record, Mapping):
        raise IntervalError("interval record must be a mapping")
    if set(record.keys()) != _RECORD_KEYS:
        raise IntervalError("interval record must have exactly 'start' and 'end'")
    return Interval(_coerce_bound(record["start"]), _coerce_bound(record["end"]))


def parse_intervals(records: Iterable[Mapping[str, Any]]) -> tuple[Interval, ...]:
    """Parse every record, preserving input order."""
    return tuple(parse_interval(record) for record in _require_iterable(records))


def merge(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Coalesce overlapping and touching intervals."""
    merged: list[Interval] = []
    for interval in sorted(_require_intervals(intervals)):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return tuple(merged)


def gaps(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the uncovered intervals between the first start and last end."""
    return _gaps_between(merge(intervals))


def intersect(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by both ``left`` and ``right``."""
    a, b = merge(left), merge(right)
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


def subtract(
    base: Iterable[Interval], removed: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the instants covered by ``base`` but not by ``removed``."""
    cuts = merge(removed)
    result: list[Interval] = []
    j = 0
    for interval in merge(base):
        cursor = interval.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < interval.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the length of the union, counting overlaps once."""
    return sum((interval.duration for interval in merge(intervals)), _ZERO)


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Merge ``intervals`` and report gaps and duration totals."""
    merged = merge(intervals)
    gap_list = _gaps_between(merged)
    span = Interval(merged[0].start, merged[-1].end) if merged else None
    return MergeReport(
        merged=merged,
        gaps=gap_list,
        covered=sum((interval.duration for interval in merged), _ZERO),
        gap_total=sum((gap.duration for gap in gap_list), _ZERO),
        span=span,
    )


def _gaps_between(merged: tuple[Interval, ...]) -> tuple[Interval, ...]:
    return tuple(
        Interval(left.end, right.start) for left, right in zip(merged, merged[1:])
    )


def _require_utc(value: Any, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"interval {field} must be a datetime")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"interval {field} must be timezone-aware")
    if offset != _ZERO:
        raise IntervalError(f"interval {field} must be in UTC")
    return value.astimezone(timezone.utc)


def _coerce_bound(value: Any) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    if isinstance(value, datetime):
        return value
    raise IntervalError("interval bound must be a timestamp string or datetime")


def _require_iterable(values: Any) -> Iterable[Any]:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise IntervalError("expected an iterable of intervals or records")
    return values


def _require_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    items = list(_require_iterable(intervals))
    for item in items:
        if not isinstance(item, Interval):
            raise IntervalError("expected Interval instances")
    return items
