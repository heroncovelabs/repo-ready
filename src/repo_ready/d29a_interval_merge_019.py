"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d29a-019).

Pure standard library.  An :class:`Interval` covers ``[start, end)``: the
start instant is included, the end instant is not, and ``start < end``.
Both bounds are timezone-aware :class:`~datetime.datetime` values in UTC.

Records may be given as :class:`Interval` instances or as mappings with
exactly the keys ``start`` and ``end``.  Each bound is either an aware
``datetime`` whose UTC offset is zero, or an ISO 8601 string of the form
``YYYY-MM-DDTHH:MM:SS[.ffffff]`` followed by ``Z`` or ``+00:00``.  Anything
else raises :class:`IntervalError`, a :class:`ValueError` subclass.

- :func:`merge_intervals` coalesces overlapping and touching intervals and
  reports the gaps between them and the total covered duration;
- :func:`intersect_intervals` returns the time covered by both inputs;
- :func:`subtract_intervals` returns the time covered by the first input
  but not by the second.

Every result is sorted by start (then end) so the output is deterministic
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
    """Raised when a timestamp or interval record is malformed."""


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _check_datetime(self.start, "start"))
        object.__setattr__(self, "end", _check_datetime(self.end, "end"))
        if self.start >= self.end:
            raise IntervalError(
                f"interval start {self.start.isoformat()} must be before "
                f"end {self.end.isoformat()}"
            )

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeResult:
    """Merged intervals, the gaps between them and the total covered time."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total: timedelta


def parse_timestamp(value: object) -> datetime:
    """Return ``value`` as an aware UTC datetime or raise :class:`IntervalError`."""
    if isinstance(value, datetime):
        return _check_datetime(value, "timestamp")
    if not isinstance(value, str):
        raise IntervalError(
            f"timestamp must be a str or datetime, got {type(value).__name__}"
        )
    match = _TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise IntervalError(f"malformed UTC timestamp: {value!r}")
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
    except ValueError as exc:
        raise IntervalError(f"out-of-range UTC timestamp: {value!r}") from exc


def parse_interval(record: object) -> Interval:
    """Return ``record`` as an :class:`Interval` or raise :class:`IntervalError`."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise IntervalError(
            f"interval record must be a mapping, got {type(record).__name__}"
        )
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        extra = sorted(map(repr, keys - _RECORD_KEYS))
        raise IntervalError(
            f"interval record needs exactly 'start' and 'end' "
            f"(missing: {missing}, unexpected: {extra})"
        )
    return Interval(parse_timestamp(record["start"]), parse_timestamp(record["end"]))


def merge_intervals(records: Iterable[Interval | Mapping[str, object]]) -> MergeResult:
    """Coalesce overlapping or touching intervals and report the gaps between them."""
    merged = _merge(_parse_all(records))
    gaps = tuple(
        Interval(left.end, right.start) for left, right in zip(merged, merged[1:])
    )
    return MergeResult(merged=merged, gaps=gaps, total=total_duration(merged))


def intersect_intervals(
    left: Iterable[Interval | Mapping[str, object]],
    right: Iterable[Interval | Mapping[str, object]],
) -> tuple[Interval, ...]:
    """Return the merged time covered by both ``left`` and ``right``."""
    a = _merge(_parse_all(left))
    b = _merge(_parse_all(right))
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
    left: Iterable[Interval | Mapping[str, object]],
    right: Iterable[Interval | Mapping[str, object]],
) -> tuple[Interval, ...]:
    """Return the merged time covered by ``left`` but not by ``right``."""
    removals = _merge(_parse_all(right))
    result: list[Interval] = []
    for interval in _merge(_parse_all(left)):
        cursor = interval.start
        for removal in removals:
            if removal.end <= cursor:
                continue
            if removal.start >= interval.end:
                break
            if removal.start > cursor:
                result.append(Interval(cursor, removal.start))
            cursor = max(cursor, removal.end)
            if cursor >= interval.end:
                break
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return tuple(result)


def total_duration(records: Iterable[Interval | Mapping[str, object]]) -> timedelta:
    """Return the time covered by the union of ``records``, overlaps counted once."""
    return sum(
        (interval.duration for interval in _merge(_parse_all(records))), timedelta()
    )


def _check_datetime(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(
            f"{field} must be a datetime, got {type(value).__name__}"
        )
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field} must be timezone-aware: {value.isoformat()}")
    if offset != timedelta(0):
        raise IntervalError(f"{field} must be in UTC: {value.isoformat()}")
    return value.replace(tzinfo=timezone.utc)


def _parse_all(records: Iterable[Interval | Mapping[str, object]]) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise IntervalError(
            f"intervals must be an iterable of records, got {type(records).__name__}"
        )
    parsed: list[Interval] = []
    for index, record in enumerate(records):
        try:
            parsed.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from exc
    return parsed


def _merge(intervals: list[Interval]) -> tuple[Interval, ...]:
    merged: list[Interval] = []
    for interval in sorted(intervals):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return tuple(merged)
