"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d30b-239).

Every interval is ``[start, end)``: ``start`` is included, ``end`` is not, and
``start`` must be strictly before ``end``.  Timestamps must be timezone-aware
UTC ``datetime`` values or strict ISO 8601 strings such as
``2024-01-01T00:00:00Z`` / ``2024-01-01T00:00:00.250+00:00``.

All set operations return a new list of non-overlapping, non-adjacent
intervals sorted by start, so results are deterministic regardless of input
order.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalReport",
    "gaps",
    "intersect",
    "merge",
    "parse_interval",
    "parse_intervals",
    "parse_timestamp",
    "subtract",
    "summarize",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"T([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]{1,6}))?"
    r"(?:Z|\+00:00)"
)
_RECORD_KEYS = frozenset({"start", "end"})


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{field} must be timezone-aware UTC, got naive datetime")
    if offset != timedelta(0):
        raise ValueError(f"{field} must be UTC, got offset {offset}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise ValueError(
                f"start must be before end, got {start.isoformat()} >= {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """Merged coverage of a set of intervals with the gaps between them."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    uncovered: timedelta


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp (``Z`` or ``+00:00`` suffix)."""
    if not isinstance(text, str):
        raise TypeError(f"timestamp must be a str, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid UTC timestamp: {text!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    micros = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year),
            int(month),
            int(day),
            int(hour),
            int(minute),
            int(second),
            micros,
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise ValueError(f"invalid UTC timestamp: {text!r} ({exc})") from None


def _coerce_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    return _require_utc(value, field)


def parse_interval(record: Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from a ``{"start": ..., "end": ...}`` record."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise ValueError(f"record keys must be start and end (missing={missing}, extra={extra})")
    return Interval(
        _coerce_timestamp(record["start"], "start"),
        _coerce_timestamp(record["end"], "end"),
    )


def parse_intervals(records: Iterable[Mapping[str, object]]) -> list[Interval]:
    """Parse every record, reporting the index of the first malformed one."""
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    intervals = []
    for index, record in enumerate(records):
        try:
            intervals.append(parse_interval(record))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return intervals


def _validated(intervals: Iterable[Interval], name: str) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Interval)):
        raise TypeError(f"{name} must be an iterable of Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise TypeError(f"{name}[{index}] must be an Interval, got {type(item).__name__}")
    return items


def _merge_sorted(items: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for item in sorted(items):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def merge(intervals: Iterable[Interval]) -> list[Interval]:
    """Union of ``intervals``; overlapping and touching intervals are coalesced."""
    return _merge_sorted(_validated(intervals, "intervals"))


def intersect(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Time covered by both ``left`` and ``right``."""
    a = merge(_validated(left, "left"))
    b = merge(_validated(right, "right"))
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
    return result


def subtract(base: Iterable[Interval], removed: Iterable[Interval]) -> list[Interval]:
    """Time covered by ``base`` but not by ``removed``."""
    a = merge(_validated(base, "base"))
    b = merge(_validated(removed, "removed"))
    result: list[Interval] = []
    j = 0
    for item in a:
        cursor = item.start
        while j < len(b) and b[j].end <= cursor:
            j += 1
        k = j
        while k < len(b) and b[k].start < item.end:
            if b[k].start > cursor:
                result.append(Interval(cursor, b[k].start))
            cursor = max(cursor, b[k].end)
            k += 1
        if cursor < item.end:
            result.append(Interval(cursor, item.end))
    return result


def gaps(intervals: Iterable[Interval], window: Interval | None = None) -> list[Interval]:
    """Uncovered spans between merged intervals.

    Without ``window`` only interior gaps (between the first start and the last
    end) are reported; with ``window`` every uncovered span inside it is.
    """
    merged = merge(intervals)
    if window is not None:
        return subtract([_validated_window(window)], merged)
    return [Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])]


def _validated_window(window: object) -> Interval:
    if not isinstance(window, Interval):
        raise TypeError(f"window must be an Interval, got {type(window).__name__}")
    return window


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Total time covered by ``intervals``, counting overlaps once."""
    return sum((item.duration for item in merge(intervals)), timedelta(0))


def summarize(intervals: Iterable[Interval], window: Interval | None = None) -> IntervalReport:
    """Merge ``intervals`` and report gaps and covered/uncovered totals.

    With ``window`` the coverage is clipped to it and gaps span the whole window.
    """
    merged = merge(intervals)
    if window is not None:
        merged = intersect(merged, [_validated_window(window)])
    found = gaps(merged, window)
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(found),
        covered=total_duration(merged),
        uncovered=total_duration(found),
    )
