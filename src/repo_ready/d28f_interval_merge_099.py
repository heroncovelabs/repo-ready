"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library (variant d28f-099).  An :class:`Interval` covers
``[start, end)``: it contains ``start`` but not ``end``, so ``[a, b)`` and
``[b, c)`` touch without overlapping and merge into ``[a, c)``.

Every function accepts an iterable of :class:`Interval` objects or mappings
with ``start`` and ``end`` keys holding timezone-aware UTC
:class:`~datetime.datetime` values or ISO 8601 strings (``Z`` allowed).
Naive or non-UTC timestamps, empty or reversed intervals, and malformed
records raise :class:`ValueError`.

Results are always merged, sorted by start and free of empty intervals, so
they do not depend on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalRecord",
    "MergeReport",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "subtract_intervals",
    "summarize_intervals",
    "total_duration",
]


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{field} is not a valid ISO 8601 timestamp: {value!r}") from None
    if not isinstance(value, datetime):
        raise ValueError(f"{field} must be a datetime or ISO 8601 string, got {value!r}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{field} must be timezone-aware UTC, got naive {value.isoformat()}")
    if offset != timedelta(0):
        raise ValueError(f"{field} must be UTC, got offset {offset} in {value.isoformat()}")
    return value.replace(tzinfo=timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A non-empty half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _parse_timestamp(self.start, "start")
        end = _parse_timestamp(self.end, "end")
        if start >= end:
            raise ValueError(
                f"interval start must be before end, got [{start.isoformat()}, {end.isoformat()})"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


IntervalRecord = Interval | Mapping[str, object]


@dataclass(frozen=True)
class MergeReport:
    """The merged union of some intervals, the gaps inside it and their totals."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    total_duration: timedelta
    gap_duration: timedelta


def parse_interval(record: IntervalRecord) -> Interval:
    """Return ``record`` as an :class:`Interval`, validating it strictly."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise ValueError(f"interval record must be an Interval or mapping, got {record!r}")
    missing = [key for key in ("start", "end") if key not in record]
    if missing:
        raise ValueError(f"interval record is missing {', '.join(missing)}: {dict(record)!r}")
    return Interval(record["start"], record["end"])  # type: ignore[arg-type]


def merge_intervals(intervals: Iterable[IntervalRecord]) -> list[Interval]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching intervals."""
    merged: list[Interval] = []
    for interval in sorted(parse_interval(record) for record in intervals):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return merged


def find_gaps(intervals: Iterable[IntervalRecord]) -> list[Interval]:
    """Return the uncovered intervals between the first start and the last end."""
    return _gaps_between(merge_intervals(intervals))


def _gaps_between(merged: list[Interval]) -> list[Interval]:
    return [Interval(left.end, right.start) for left, right in zip(merged, merged[1:])]


def intersect_intervals(
    left: Iterable[IntervalRecord], right: Iterable[IntervalRecord]
) -> list[Interval]:
    """Return the time covered by both ``left`` and ``right``."""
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
    base: Iterable[IntervalRecord], removed: Iterable[IntervalRecord]
) -> list[Interval]:
    """Return the time covered by ``base`` but not by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    for interval in merge_intervals(base):
        cursor = interval.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= interval.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return result


def total_duration(intervals: Iterable[IntervalRecord]) -> timedelta:
    """Return the length of the union of ``intervals``; overlaps count once."""
    return sum((interval.duration for interval in merge_intervals(intervals)), timedelta(0))


def summarize_intervals(intervals: Iterable[IntervalRecord]) -> MergeReport:
    """Merge ``intervals`` and report the gaps between them with both totals."""
    merged = merge_intervals(intervals)
    gaps = _gaps_between(merged)
    return MergeReport(
        merged=tuple(merged),
        gaps=tuple(gaps),
        total_duration=sum((m.duration for m in merged), timedelta(0)),
        gap_duration=sum((g.duration for g in gaps), timedelta(0)),
    )
