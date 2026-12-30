"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d30a-129).

An :class:`Interval` covers ``[start, end)``: it contains ``start`` but not
``end``, so ``[09:00, 10:00)`` and ``[10:00, 11:00)`` touch without
overlapping and merge into ``[09:00, 11:00)`` with no gap between them.

Both bounds must be timezone-aware datetimes with a zero UTC offset (they are
normalized to :data:`datetime.timezone.utc`) and ``start`` must be strictly
before ``end``; empty or inverted intervals are rejected.  Timestamps given as
text must be strict ISO 8601 UTC, ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by
``Z`` or ``+00:00``, matched against the whole string.

Every operation returns intervals sorted by ``(start, end)`` so results are
deterministic regardless of input order.  Invalid input raises
:class:`IntervalError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_ZERO = timedelta(0)
_TIMESTAMP_RE = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?(?:Z|\+00:00)",
    re.ASCII,
)
_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised for malformed timestamps, intervals or records."""


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError(
                f"start must be before end: {start.isoformat()} >= {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeResult:
    """Union of a set of intervals, the gaps between them and totals.

    ``gaps`` are the uncovered stretches strictly between consecutive merged
    intervals; ``covered`` is the total merged duration and ``gap_total`` the
    total gap duration.
    """

    intervals: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp into an aware datetime."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"invalid UTC timestamp: {text!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    micro = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second),
            micro, tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise IntervalError(f"invalid UTC timestamp: {text!r}: {exc}") from None


def interval_from_record(record: Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` mapping.

    Values may be aware UTC datetimes or strict ISO 8601 UTC strings; any
    missing or extra key is rejected.
    """
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(repr(key) for key in keys - _RECORD_KEYS)
        raise IntervalError(f"record keys must be start and end (missing={missing}, extra={extra})")
    return Interval(_coerce_bound(record["start"], "start"), _coerce_bound(record["end"], "end"))


def intervals_from_records(records: Iterable[Mapping[str, object]]) -> tuple[Interval, ...]:
    """Convert records with :func:`interval_from_record`, naming the bad index."""
    _reject_non_collection(records, "records")
    result = []
    for index, record in enumerate(records):
        try:
            result.append(interval_from_record(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from None
    return tuple(result)


def merge_intervals(intervals: Iterable[Interval]) -> MergeResult:
    """Merge overlapping or touching intervals and report the gaps between them."""
    merged = _union(intervals, "intervals")
    gaps = tuple(Interval(left.end, right.start) for left, right in zip(merged, merged[1:]))
    return MergeResult(
        intervals=merged,
        gaps=gaps,
        covered=_sum(merged),
        gap_total=_sum(gaps),
    )


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the stretches covered by both ``left`` and ``right``."""
    a = _union(left, "left")
    b = _union(right, "right")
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
    base: Iterable[Interval], removed: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the stretches covered by ``base`` but not by ``removed``."""
    cuts = _union(removed, "removed")
    result: list[Interval] = []
    j = 0
    for interval in _union(base, "base"):
        cursor = interval.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < interval.end:
            if cursor < cuts[k].start:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the duration covered by the union of ``intervals``."""
    return _sum(_union(intervals, "intervals"))


def _union(intervals: Iterable[Interval], name: str) -> tuple[Interval, ...]:
    _reject_non_collection(intervals, name)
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
    return tuple(merged)


def _sum(intervals: tuple[Interval, ...]) -> timedelta:
    return sum((interval.duration for interval in intervals), _ZERO)


def _reject_non_collection(value: object, name: str) -> None:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise IntervalError(f"{name} must be an iterable of items, got {type(value).__name__}")


def _coerce_bound(value: object, name: str) -> datetime:
    if isinstance(value, str):
        try:
            return parse_timestamp(value)
        except IntervalError as exc:
            raise IntervalError(f"{name}: {exc}") from None
    return _require_utc(value, name)


def _require_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise IntervalError(f"{name} must be timezone-aware UTC: {value.isoformat()}")
    if value.utcoffset() != _ZERO:
        raise IntervalError(f"{name} must have a zero UTC offset: {value.isoformat()}")
    return value.replace(tzinfo=timezone.utc)
