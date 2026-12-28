"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library (variant d28f-159).  An :class:`Interval` covers
``[start, end)``: ``start`` is included and ``end`` is excluded, so two
intervals that merely touch (one ends where the next starts) do not overlap
but do merge into one contiguous span.

Every function accepts an iterable of :class:`Interval` objects or record
mappings with exactly the keys ``start`` and ``end``.  Each bound is either a
timezone-aware :class:`~datetime.datetime` or an ISO 8601 string (``Z`` is
accepted for UTC).  Validation is strict:

- naive timestamps and non-zero UTC offsets are rejected;
- ``start`` must be strictly before ``end`` (empty intervals are malformed);
- records with missing or unknown keys, or bounds of the wrong type, are
  rejected.

Type problems raise :class:`TypeError`; malformed values raise
:class:`IntervalError` (a :class:`ValueError`).  Results are always sorted by
``(start, end)`` and normalised to :data:`datetime.timezone.utc`, so output is
deterministic regardless of input order.
"""

from __future__ import annotations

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
    "subtract_intervals",
    "summarize_intervals",
    "total_duration",
]

_RECORD_KEYS = frozenset({"start", "end"})


class IntervalError(ValueError):
    """Raised when an interval or record holds a malformed value."""


def _to_utc(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise IntervalError(f"{field}: invalid ISO 8601 timestamp {value!r}") from exc
    if not isinstance(value, datetime):
        raise TypeError(f"{field}: expected datetime or ISO string, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise IntervalError(f"{field}: timestamp must be timezone-aware UTC")
    if offset != timedelta(0):
        raise IntervalError(f"{field}: timestamp must be UTC, got offset {offset}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _to_utc(self.start, "start")
        end = _to_utc(self.end, "end")
        if start >= end:
            raise IntervalError(f"start {start.isoformat()} must be before end {end.isoformat()}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """Union of some intervals, the gaps between them and their totals."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta


def parse_interval(record: Interval | Mapping[str, object]) -> Interval:
    """Return ``record`` as an :class:`Interval`, validating it strictly."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise TypeError(f"expected Interval or mapping, got {type(record).__name__}")
    keys = set(record)
    missing = sorted(_RECORD_KEYS - keys)
    if missing:
        raise IntervalError(f"record missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in keys - _RECORD_KEYS)
    if unknown:
        raise IntervalError(f"record has unknown keys: {', '.join(unknown)}")
    return Interval(record["start"], record["end"])  # type: ignore[arg-type]


def _parse_all(intervals: Iterable[Interval | Mapping[str, object]]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)):
        raise TypeError("expected an iterable of intervals, not a single value")
    return sorted(parse_interval(item) for item in intervals)


def merge_intervals(intervals: Iterable[Interval | Mapping[str, object]]) -> list[Interval]:
    """Coalesce overlapping or touching intervals into a sorted disjoint list."""
    merged: list[Interval] = []
    for current in _parse_all(intervals):
        if merged and current.start <= merged[-1].end:
            last = merged[-1]
            if current.end > last.end:
                merged[-1] = Interval(last.start, current.end)
        else:
            merged.append(current)
    return merged


def intersect_intervals(
    left: Iterable[Interval | Mapping[str, object]],
    right: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Return the sorted disjoint spans covered by both ``left`` and ``right``."""
    a, b = merge_intervals(left), merge_intervals(right)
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


def subtract_intervals(
    base: Iterable[Interval | Mapping[str, object]],
    removed: Iterable[Interval | Mapping[str, object]],
) -> list[Interval]:
    """Return the sorted disjoint spans of ``base`` not covered by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    j = 0
    for span in merge_intervals(base):
        cursor = span.start
        while j < len(cuts) and cuts[j].end <= cursor:
            j += 1
        k = j
        while k < len(cuts) and cuts[k].start < span.end:
            if cuts[k].start > cursor:
                result.append(Interval(cursor, cuts[k].start))
            cursor = max(cursor, cuts[k].end)
            k += 1
        if cursor < span.end:
            result.append(Interval(cursor, span.end))
    return result


def find_gaps(
    intervals: Iterable[Interval | Mapping[str, object]],
    window: Interval | Mapping[str, object] | None = None,
) -> list[Interval]:
    """Return the uncovered spans between intervals.

    Without ``window`` only interior gaps between the merged intervals are
    reported.  With ``window`` the gaps are every part of the window that no
    interval covers, including any leading and trailing stretch.
    """
    merged = merge_intervals(intervals)
    if window is not None:
        return subtract_intervals([parse_interval(window)], merged)
    return [Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])]


def total_duration(intervals: Iterable[Interval | Mapping[str, object]]) -> timedelta:
    """Return the total time covered, counting overlapping stretches once."""
    return sum((span.duration for span in merge_intervals(intervals)), timedelta(0))


def summarize_intervals(
    intervals: Iterable[Interval | Mapping[str, object]],
    window: Interval | Mapping[str, object] | None = None,
) -> IntervalReport:
    """Merge ``intervals`` and report gaps (see :func:`find_gaps`) and totals."""
    merged = merge_intervals(intervals)
    gaps = find_gaps(merged, window)
    if window is not None:
        merged = intersect_intervals(merged, [parse_interval(window)])
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(gaps),
        covered=total_duration(merged),
        gap_total=total_duration(gaps),
    )
