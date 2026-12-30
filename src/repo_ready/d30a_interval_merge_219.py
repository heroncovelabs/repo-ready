"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: the
start instant is included and the end instant is not, so ``[09:00, 10:00)``
and ``[10:00, 11:00)`` touch without overlapping and merge into one interval.

Intervals can be given as :class:`Interval` objects or as mappings with
exactly the keys ``start`` and ``end``, each either a timezone-aware UTC
:class:`~datetime.datetime` or a strict ISO 8601 string such as
``2026-12-30T09:00:00Z`` (``+00:00`` and up to six fractional digits are
also accepted).  Naive datetimes, non-UTC offsets, out-of-range fields,
empty or reversed intervals and unknown keys raise :class:`IntervalError`.

Every function returns intervals sorted by start then end, so the output is
deterministic regardless of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalError",
    "IntervalReport",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_timestamp",
    "subtract_intervals",
    "summarize_intervals",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"T([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?"
    r"(?:Z|\+00:00)"
)

_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised when a timestamp, interval or interval collection is invalid."""


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field} must be timezone-aware UTC, got a naive datetime")
    if offset != timedelta(0):
        raise IntervalError(f"{field} must be UTC, got offset {offset}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError(
                f"start must be before end, got {start.isoformat()} >= {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        """Length of the interval."""
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """Merged coverage of a set of intervals, its gaps and their totals."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp into an aware datetime."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"invalid UTC timestamp: {text!r}")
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
        raise IntervalError(f"invalid UTC timestamp: {text!r} ({exc})") from None


def _coerce_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    return _require_utc(value, field)


def parse_interval(record: Interval | Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from an interval or a ``start``/``end`` mapping."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise IntervalError(
            f"interval must be an Interval or a mapping, got {type(record).__name__}"
        )
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(map(repr, keys - _RECORD_KEYS))
        details = []
        if missing:
            details.append(f"missing {', '.join(missing)}")
        if unknown:
            details.append(f"unknown {', '.join(unknown)}")
        raise IntervalError(f"interval record has {'; '.join(details)}")
    return Interval(
        _coerce_timestamp(record["start"], "start"),
        _coerce_timestamp(record["end"], "end"),
    )


def _parse_all(intervals: Iterable[Interval | Mapping[str, object]]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(intervals, Iterable):
        raise IntervalError(
            f"intervals must be an iterable of intervals, got {type(intervals).__name__}"
        )
    parsed = []
    for index, record in enumerate(intervals):
        try:
            parsed.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"interval {index}: {exc}") from None
    return sorted(parsed)


def merge_intervals(intervals: Iterable[Interval | Mapping[str, object]]) -> list[Interval]:
    """Coalesce overlapping and touching intervals into a sorted disjoint list."""
    merged: list[Interval] = []
    for interval in _parse_all(intervals):
        if merged and interval.start <= merged[-1].end:
            last = merged[-1]
            if interval.end > last.end:
                merged[-1] = Interval(last.start, interval.end)
        else:
            merged.append(interval)
    return merged


def find_gaps(
    intervals: Iterable[Interval | Mapping[str, object]],
    window: Interval | Mapping[str, object] | None = None,
) -> list[Interval]:
    """Return the uncovered stretches between the merged intervals.

    Without ``window`` only the gaps between the first start and the last end
    are reported.  With ``window`` the gaps are those inside the window,
    including any leading or trailing stretch not covered by an interval.
    """
    merged = merge_intervals(intervals)
    if window is None:
        return [
            Interval(before.end, after.start)
            for before, after in zip(merged, merged[1:])
        ]
    bounds = parse_interval(window)
    return subtract_intervals([bounds], merged)


def intersect_intervals(
    left: Iterable[Interval | Mapping[str, object]],
    right: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Return the instants covered by both ``left`` and ``right``."""
    first = merge_intervals(left)
    second = merge_intervals(right)
    result: list[Interval] = []
    i = j = 0
    while i < len(first) and j < len(second):
        start = max(first[i].start, second[j].start)
        end = min(first[i].end, second[j].end)
        if start < end:
            result.append(Interval(start, end))
        if first[i].end <= second[j].end:
            i += 1
        else:
            j += 1
    return result


def subtract_intervals(
    base: Iterable[Interval | Mapping[str, object]],
    removed: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Return the instants covered by ``base`` but not by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    j = 0
    for interval in merge_intervals(base):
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
    return result


def total_duration(intervals: Iterable[Interval | Mapping[str, object]]) -> timedelta:
    """Return the length of the union of ``intervals``; overlaps count once."""
    return sum((interval.duration for interval in merge_intervals(intervals)), timedelta(0))


def summarize_intervals(
    intervals: Iterable[Interval | Mapping[str, object]],
    window: Interval | Mapping[str, object] | None = None,
) -> IntervalReport:
    """Merge ``intervals`` and report their gaps and covered/uncovered totals.

    With ``window`` the coverage is clipped to the window and gaps include the
    uncovered stretches at either end of it.
    """
    merged = merge_intervals(intervals)
    if window is not None:
        merged = intersect_intervals(merged, [parse_interval(window)])
    gaps = find_gaps(merged, window)
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(gaps),
        covered=total_duration(merged),
        uncovered=total_duration(gaps),
    )
