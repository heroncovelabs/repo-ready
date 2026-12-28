"""Merge, intersect and subtract half-open UTC timestamp intervals.

An :class:`Interval` covers ``[start, end)``: ``start`` is included and
``end`` is not, so ``[09:00, 10:00)`` and ``[10:00, 11:00)`` touch without
overlapping and merge into ``[09:00, 11:00)`` with no gap between them.

Both bounds must be timezone-aware datetimes with a zero UTC offset and
``start < end``; empty intervals are rejected rather than silently dropped.
Every function returns intervals as a tuple sorted by ``(start, end)``, so
results are deterministic regardless of input order.  Invalid input raises
:class:`IntervalError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_ZERO = timedelta(0)


class IntervalError(ValueError):
    """Raised for malformed timestamps, intervals or records."""


def _require_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise IntervalError(f"{name} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{name} must be timezone-aware")
    if offset != _ZERO:
        raise IntervalError(f"{name} must be in UTC, got offset {offset}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise IntervalError(f"start must be before end: {start.isoformat()} >= {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class MergeReport:
    """Union of a set of intervals with the gaps between its pieces."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta

    @property
    def span(self) -> Interval | None:
        """The smallest interval containing all input, or ``None`` if empty."""
        if not self.merged:
            return None
        return Interval(self.merged[0].start, self.merged[-1].end)


def parse_timestamp(value: str | datetime) -> datetime:
    """Parse an ISO 8601 UTC timestamp (``Z`` or ``+00:00``) or check a datetime."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip())
        except ValueError as exc:
            raise IntervalError(f"invalid ISO 8601 timestamp: {value!r}") from exc
    return _require_utc(value, "timestamp")


def parse_interval(record: Mapping[str, object]) -> Interval:
    """Build an :class:`Interval` from a mapping with ``start`` and ``end`` keys."""
    if not isinstance(record, Mapping):
        raise IntervalError(f"record must be a mapping, got {type(record).__name__}")
    bounds = []
    for key in ("start", "end"):
        if key not in record:
            raise IntervalError(f"record is missing {key!r}")
        value = record[key]
        if not isinstance(value, (str, datetime)):
            raise IntervalError(f"{key} must be a string or datetime, got {type(value).__name__}")
        try:
            bounds.append(parse_timestamp(value))
        except IntervalError as exc:
            raise IntervalError(f"{key}: {exc}") from exc
    return Interval(bounds[0], bounds[1])


def _checked_sorted(intervals: Iterable[Interval]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)):
        raise IntervalError("intervals must be an iterable of Interval")
    items = list(intervals)
    for index, item in enumerate(items):
        if not isinstance(item, Interval):
            raise IntervalError(f"intervals[{index}] must be an Interval, got {type(item).__name__}")
    return sorted(items)


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Coalesce overlapping and touching intervals into a sorted disjoint tuple."""
    merged: list[Interval] = []
    for item in _checked_sorted(intervals):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def find_gaps(intervals: Iterable[Interval], within: Interval | None = None) -> tuple[Interval, ...]:
    """Return the uncovered stretches between merged intervals.

    Without ``within`` only interior gaps are reported.  With ``within`` the
    gaps are every part of ``within`` not covered by ``intervals``.
    """
    if within is None:
        merged = merge_intervals(intervals)
        return tuple(Interval(a.end, b.start) for a, b in zip(merged, merged[1:]))
    if not isinstance(within, Interval):
        raise IntervalError(f"within must be an Interval, got {type(within).__name__}")
    return subtract_intervals([within], intervals)


def intersect_intervals(left: Iterable[Interval], right: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the stretches covered by both ``left`` and ``right``."""
    a = merge_intervals(left)
    b = merge_intervals(right)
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


def subtract_intervals(base: Iterable[Interval], removed: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the stretches covered by ``base`` but not by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    for piece in merge_intervals(base):
        cursor = piece.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= piece.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= piece.end:
                break
        if cursor < piece.end:
            result.append(Interval(cursor, piece.end))
    return tuple(result)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Total time covered by the union of ``intervals``; overlaps count once."""
    return sum((item.duration for item in merge_intervals(intervals)), _ZERO)


def summarize(intervals: Iterable[Interval]) -> MergeReport:
    """Merge ``intervals`` and report the interior gaps with duration totals."""
    merged = merge_intervals(intervals)
    gaps = find_gaps(merged)
    return MergeReport(
        merged=merged,
        gaps=gaps,
        covered=sum((item.duration for item in merged), _ZERO),
        gap_total=sum((gap.duration for gap in gaps), _ZERO),
    )
