"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library (variant d30b-179).  An :class:`Interval` covers
``[start, end)``: it contains ``start`` but not ``end``, so ``[a, b)`` and
``[b, c)`` touch without overlapping and merge into ``[a, c)``.

Records accepted by the public functions are:

- an :class:`Interval`;
- a mapping with exactly the keys ``start`` and ``end``;
- a two-item tuple or list ``(start, end)``.

Each bound is a timezone-aware :class:`~datetime.datetime` with a zero UTC
offset, or a string of the form ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by
``Z`` or ``+00:00``.  Naive or non-UTC datetimes, other offsets, empty or
reversed intervals and any other shape raise :class:`IntervalError`.

Results are always sorted by start and coalesced, so output is deterministic
regardless of input order.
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
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_timestamp",
    "subtract_intervals",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?(?:Z|\+00:00)",
    re.ASCII,
)

_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised for malformed timestamps, intervals or interval records."""


def parse_timestamp(value: object, field: str = "timestamp") -> datetime:
    """Return ``value`` as a UTC-aware datetime, validating it strictly."""
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise IntervalError(f"{field} must be timezone-aware, got {value!r}")
        if value.utcoffset() != timedelta(0):
            raise IntervalError(f"{field} must be in UTC, got {value!r}")
        return value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        raise IntervalError(f"{field} must be a UTC timestamp string, got {value!r}")
    match = _TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise IntervalError(f"{field} is not a UTC ISO timestamp: {value!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    try:
        return datetime(
            int(year),
            int(month),
            int(day),
            int(hour),
            int(minute),
            int(second),
            int((fraction or "0").ljust(6, "0")),
            tzinfo=timezone.utc,
        )
    except ValueError:
        raise IntervalError(f"{field} is out of range: {value!r}") from None


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = parse_timestamp(self.start, "start")
        end = parse_timestamp(self.end, "end")
        if start >= end:
            raise IntervalError(
                f"interval start must be before end, got {start.isoformat()} >= {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeResult:
    """Coalesced intervals, the gaps between them and duration totals."""

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta
    gap_total: timedelta

    @property
    def span(self) -> Interval | None:
        """The interval from the first start to the last end, if any."""
        if not self.intervals:
            return None
        return Interval(self.intervals[0].start, self.intervals[-1].end)


def parse_interval(record: object) -> Interval:
    """Build an :class:`Interval` from one accepted record shape."""
    if isinstance(record, Interval):
        return record
    if isinstance(record, Mapping):
        keys = set(record)
        if keys != _RECORD_KEYS:
            raise IntervalError(
                f"interval mapping must have exactly the keys 'end' and 'start', got {sorted(map(repr, keys))}"
            )
        return Interval(record["start"], record["end"])
    if isinstance(record, (tuple, list)):
        if len(record) != 2:
            raise IntervalError(f"interval pair must have 2 items, got {len(record)}")
        return Interval(record[0], record[1])
    raise IntervalError(f"unsupported interval record: {record!r}")


def _parse_all(records: Iterable[object], name: str) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise IntervalError(f"{name} must be an iterable of interval records, got {records!r}")
    parsed = []
    for index, record in enumerate(records):
        try:
            parsed.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"{name}[{index}]: {exc}") from None
    return parsed


def _coalesce(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for interval in sorted(intervals):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return merged


def _total(intervals: Iterable[Interval]) -> timedelta:
    return sum((interval.duration for interval in intervals), timedelta(0))


def merge_intervals(records: Iterable[object]) -> MergeResult:
    """Coalesce overlapping or touching intervals and report the gaps."""
    merged = _coalesce(_parse_all(records, "intervals"))
    gaps = tuple(Interval(left.end, right.start) for left, right in zip(merged, merged[1:]))
    return MergeResult(
        intervals=tuple(merged),
        gaps=gaps,
        total=_total(merged),
        gap_total=_total(gaps),
    )


def total_duration(records: Iterable[object]) -> timedelta:
    """Return the length of the union of the intervals (overlaps counted once)."""
    return _total(_coalesce(_parse_all(records, "intervals")))


def intersect_intervals(left: Iterable[object], right: Iterable[object]) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``, coalesced."""
    a = _coalesce(_parse_all(left, "left"))
    b = _coalesce(_parse_all(right, "right"))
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


def subtract_intervals(base: Iterable[object], remove: Iterable[object]) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``remove``, coalesced."""
    cuts = _coalesce(_parse_all(remove, "remove"))
    result: list[Interval] = []
    for interval in _coalesce(_parse_all(base, "base")):
        cursor = interval.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= interval.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= interval.end:
                break
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)
