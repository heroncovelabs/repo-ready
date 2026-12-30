"""Merge, intersect and subtract half-open UTC timestamp intervals (variant d30a-189).

Every interval is half-open, ``[start, end)``, and both bounds must be
timezone-aware UTC datetimes with ``start < end``.  Interval collections are
normalised into a sorted, non-overlapping list in which touching intervals
(``a.end == b.start``) are coalesced, so every result is deterministic
regardless of input order.

Records may be given as :class:`Interval` instances or as mappings with
exactly the keys ``"start"`` and ``"end"``, whose values are UTC datetimes or
strict ISO 8601 strings such as ``2024-01-02T03:04:05Z`` or
``2024-01-02T03:04:05.250+00:00``.

Stdlib only.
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
    "gaps",
    "intersect",
    "merge",
    "parse_interval",
    "parse_timestamp",
    "subtract",
    "summarize",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?(?:Z|\+00:00)",
    re.ASCII,
)
_RECORD_KEYS = frozenset({"start", "end"})
_ZERO = timedelta(0)


class IntervalError(ValueError):
    """Raised when a timestamp, interval or record is malformed."""


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() != _ZERO:
        raise IntervalError(f"{field} must be timezone-aware UTC, got {value!r}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError(f"start must be before end, got {start.isoformat()} >= {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """Merged coverage of a collection, the gaps inside its span and totals."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta

    @property
    def span(self) -> Interval | None:
        if not self.merged:
            return None
        return Interval(self.merged[0].start, self.merged[-1].end)


def parse_timestamp(text: str) -> datetime:
    """Parse a strict ISO 8601 UTC timestamp (``Z`` or ``+00:00`` suffix)."""
    if not isinstance(text, str):
        raise IntervalError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise IntervalError(f"invalid UTC timestamp: {text!r}")
    year, month, day, hour, minute, second, fraction = match.groups()
    microsecond = int(fraction.ljust(6, "0")) if fraction else 0
    try:
        return datetime(
            int(year), int(month), int(day), int(hour), int(minute), int(second), microsecond, tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise IntervalError(f"invalid UTC timestamp: {text!r} ({exc})") from None


def _coerce_bound(value: object, field: str) -> datetime:
    if isinstance(value, str):
        return parse_timestamp(value)
    return _require_utc(value, field)


def parse_interval(record: Interval | Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from an instance or a ``{"start", "end"}`` mapping."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise IntervalError(f"interval record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys, key=str)
        extra = sorted(keys - _RECORD_KEYS, key=str)
        raise IntervalError(f"interval record keys mismatch: missing={missing} extra={extra}")
    return Interval(_coerce_bound(record["start"], "start"), _coerce_bound(record["end"], "end"))


def _parse_all(records: Iterable[Interval | Mapping[str, object]]) -> list[Interval]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise IntervalError(f"intervals must be an iterable of records, got {type(records).__name__}")
    parsed = []
    for index, record in enumerate(records):
        try:
            parsed.append(parse_interval(record))
        except IntervalError as exc:
            raise IntervalError(f"record {index}: {exc}") from None
    return parsed


def merge(records: Iterable[Interval | Mapping[str, object]]) -> list[Interval]:
    """Return the sorted union of ``records``; overlapping and touching intervals coalesce."""
    merged: list[Interval] = []
    for interval in sorted(_parse_all(records)):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return merged


def intersect(
    left: Iterable[Interval | Mapping[str, object]],
    right: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Return the instants covered by both ``left`` and ``right``."""
    a, b = merge(left), merge(right)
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


def subtract(
    left: Iterable[Interval | Mapping[str, object]],
    right: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Return the instants covered by ``left`` but not by ``right``."""
    removals = merge(right)
    result: list[Interval] = []
    j = 0
    for interval in merge(left):
        cursor = interval.start
        while j < len(removals) and removals[j].end <= cursor:
            j += 1
        k = j
        while k < len(removals) and removals[k].start < interval.end:
            if removals[k].start > cursor:
                result.append(Interval(cursor, removals[k].start))
            cursor = max(cursor, removals[k].end)
            k += 1
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return result


def gaps(
    records: Iterable[Interval | Mapping[str, object]],
    window: Interval | Mapping[str, object] | None = None,
) -> list[Interval]:
    """Return the uncovered intervals.

    Without ``window`` the gaps lie between the first start and the last end;
    with ``window`` they are the parts of the window not covered by ``records``.
    """
    merged = merge(records)
    if window is not None:
        return subtract([parse_interval(window)], merged)
    return [Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])]


def total_duration(records: Iterable[Interval | Mapping[str, object]]) -> timedelta:
    """Return the length of the union of ``records``; overlaps are counted once."""
    return sum((interval.duration for interval in merge(records)), _ZERO)


def summarize(
    records: Iterable[Interval | Mapping[str, object]],
    window: Interval | Mapping[str, object] | None = None,
) -> IntervalReport:
    """Merge ``records`` and report gaps and totals, optionally clipped to ``window``."""
    merged = merge(records)
    if window is not None:
        merged = intersect(merged, [parse_interval(window)])
    found = gaps(merged, window)
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(found),
        covered=total_duration(merged),
        gap_total=total_duration(found),
    )
