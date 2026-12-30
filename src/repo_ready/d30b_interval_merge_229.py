"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library (variant d30b-229).  An :class:`Interval` covers
``[start, end)``: it contains ``start`` but not ``end``, so ``[a, b)`` and
``[b, c)`` touch without overlapping and merge into ``[a, c)``.

Endpoints are timezone-aware :class:`~datetime.datetime` values whose UTC
offset is zero.  :func:`parse_timestamp` reads the strict text form
``YYYY-MM-DDTHH:MM:SS[.ffffff]Z`` and :func:`parse_interval` reads a record
mapping with exactly the keys ``start`` and ``end``.

Every operation returns intervals sorted by start, merged and non-empty, so
results do not depend on input order.  Invalid input raises
:class:`IntervalError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "MergeResult",
    "intersect",
    "merge",
    "parse_interval",
    "parse_timestamp",
    "subtract",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?Z"
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised for malformed timestamps, intervals or interval collections."""


def _check_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{name} must be timezone-aware UTC, got naive {value!r}")
    if offset != timedelta(0):
        raise IntervalError(f"{name} must have a zero UTC offset, got {offset}")
    return value


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        _check_utc(self.start, "start")
        _check_utc(self.end, "end")
        if self.start >= self.end:
            raise IntervalError(
                f"start must be before end, got [{self.start.isoformat()}, "
                f"{self.end.isoformat()})"
            )

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeResult:
    """Merged intervals, the gaps between them and their total duration."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta

    @property
    def gap_total(self) -> timedelta:
        return sum((gap.duration for gap in self.gaps), timedelta(0))


def parse_timestamp(text: str) -> datetime:
    """Parse ``YYYY-MM-DDTHH:MM:SS[.ffffff]Z`` into an aware UTC datetime."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"malformed UTC timestamp: {text!r}")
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
    except ValueError as exc:
        raise IntervalError(f"out-of-range UTC timestamp {text!r}: {exc}") from None


def parse_interval(record: Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` record.

    Values may be timestamp strings or aware UTC datetimes.
    """
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise IntervalError(f"record keys invalid: missing={missing} unexpected={extra}")
    return Interval(_coerce(record["start"], "start"), _coerce(record["end"], "end"))


def _coerce(value: object, name: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    return _check_utc(value, name)


def _normalize(intervals: Iterable[Interval], name: str) -> list[Interval]:
    """Validate ``intervals`` and return them merged and sorted by start."""
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(intervals, Iterable):
        raise IntervalError(f"{name} must be an iterable of Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(
                f"{name}[{index}] must be an Interval, got {type(item).__name__}"
            )
    merged: list[Interval] = []
    for item in sorted(items):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the covered duration, counting overlapping time once."""
    return sum((item.duration for item in _normalize(intervals, "intervals")), timedelta(0))


def merge(intervals: Iterable[Interval]) -> MergeResult:
    """Merge overlapping or touching intervals and report the gaps between them."""
    merged = _normalize(intervals, "intervals")
    gaps = tuple(
        Interval(left.end, right.start) for left, right in zip(merged, merged[1:])
    )
    total = sum((item.duration for item in merged), timedelta(0))
    return MergeResult(intervals=tuple(merged), gaps=gaps, total=total)


def intersect(first: Iterable[Interval], second: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the time covered by both ``first`` and ``second``."""
    left = _normalize(first, "first")
    right = _normalize(second, "second")
    result: list[Interval] = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i].start, right[j].start)
        end = min(left[i].end, right[j].end)
        if start < end:
            result.append(Interval(start, end))
        if left[i].end <= right[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract(base: Iterable[Interval], removed: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = _normalize(removed, "removed")
    result: list[Interval] = []
    j = 0
    for item in _normalize(base, "base"):
        cursor = item.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < item.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return tuple(result)
