"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: it
contains ``start`` but not ``end``, so ``[09:00, 10:00)`` and
``[10:00, 11:00)`` touch without overlapping and merge into one interval with
no gap between them.  Both bounds must be timezone-aware UTC datetimes and
``start`` must be strictly before ``end``.

:func:`parse_interval` builds an interval from a record mapping with exactly
the keys ``start`` and ``end``, each an ISO 8601 UTC timestamp string such as
``2026-12-30T09:00:00Z`` (or ``+00:00``, with optional 1-6 digit fractional
seconds) or a UTC datetime.

Every function returns intervals sorted by start, so results do not depend on
input order.  Malformed input raises :class:`ValueError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalReport",
    "find_gaps",
    "intersect_intervals",
    "merge_intervals",
    "parse_interval",
    "parse_intervals",
    "report_intervals",
    "subtract_intervals",
    "total_duration",
]

_TIMESTAMP_RE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)"
)
_RECORD_KEYS = frozenset({"start", "end"})


def _check_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"{field} must be a datetime, got {value!r}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{field} must be timezone-aware UTC, got naive {value!r}")
    if offset != timedelta(0):
        raise ValueError(f"{field} must be in UTC, got offset {offset}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """A half-open ``[start, end)`` span between two UTC datetimes."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        # Normalise any zero-offset tzinfo to timezone.utc so equal spans compare equal.
        object.__setattr__(self, "start", _check_utc(self.start, "start"))
        object.__setattr__(self, "end", _check_utc(self.end, "end"))
        if self.start >= self.end:
            raise ValueError(f"start must be before end, got [{self.start}, {self.end})")

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


@dataclass(frozen=True)
class IntervalReport:
    """Merged coverage of some intervals, the gaps in it, and their totals."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO 8601 UTC timestamp, got {value!r}")
    if not _TIMESTAMP_RE.fullmatch(value):
        raise ValueError(f"{field} is not an ISO 8601 UTC timestamp: {value!r}")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"{field} is not a valid timestamp: {value!r}") from None


def parse_interval(record: Mapping[str, object]) -> Interval:
    """Return the interval described by a ``{"start": ..., "end": ...}`` record."""
    if not isinstance(record, Mapping):
        raise ValueError(f"interval record must be a mapping, got {record!r}")
    if set(record) != _RECORD_KEYS:
        keys = sorted(map(repr, record))
        raise ValueError(f"interval record must have exactly 'start' and 'end', got {keys}")
    return Interval(
        _parse_timestamp(record["start"], "start"),
        _parse_timestamp(record["end"], "end"),
    )


def parse_intervals(records: Iterable[Mapping[str, object]]) -> list[Interval]:
    """Parse every record with :func:`parse_interval`, sorted by start then end."""
    return sorted(parse_interval(record) for record in records)


def _sorted(intervals: Iterable[Interval]) -> list[Interval]:
    items = list(intervals)
    for item in items:
        if not isinstance(item, Interval):
            raise ValueError(f"expected an Interval, got {item!r}")
    return sorted(items)


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Union ``intervals``, joining spans that overlap or touch end to start."""
    merged: list[Interval] = []
    for item in _sorted(intervals):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return merged


def intersect_intervals(left: Iterable[Interval], right: Iterable[Interval]) -> list[Interval]:
    """Return the instants covered by both ``left`` and ``right``."""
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


def subtract_intervals(base: Iterable[Interval], removed: Iterable[Interval]) -> list[Interval]:
    """Return the instants covered by ``base`` but not by ``removed``."""
    cuts = merge_intervals(removed)
    result: list[Interval] = []
    for span in merge_intervals(base):
        cursor = span.start
        for cut in cuts:
            if cut.end <= cursor:
                continue
            if cut.start >= span.end:
                break
            if cut.start > cursor:
                result.append(Interval(cursor, cut.start))
            cursor = max(cursor, cut.end)
            if cursor >= span.end:
                break
        if cursor < span.end:
            result.append(Interval(cursor, span.end))
    return result


def find_gaps(intervals: Iterable[Interval], *, within: Interval | None = None) -> list[Interval]:
    """Return the uncovered spans between ``intervals``.

    Without ``within`` only the gaps between the first start and the last end
    are reported.  With ``within`` the gaps cover that whole window, including
    any leading or trailing uncovered time.
    """
    merged = merge_intervals(intervals)
    if within is not None:
        return subtract_intervals([within], merged)
    return [Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])]


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the length of the union of ``intervals``; overlaps count once."""
    return sum((span.duration for span in merge_intervals(intervals)), timedelta(0))


def report_intervals(intervals: Iterable[Interval], *, within: Interval | None = None) -> IntervalReport:
    """Merge ``intervals`` and report their gaps and totals.

    With ``within`` the coverage is clipped to that window and the gaps span
    the whole window, as in :func:`find_gaps`.
    """
    merged = merge_intervals(intervals)
    if within is not None:
        merged = intersect_intervals(merged, [within])
    gaps = find_gaps(merged, within=within)
    return IntervalReport(
        merged=tuple(merged),
        gaps=tuple(gaps),
        covered=total_duration(merged),
        gap_total=total_duration(gaps),
    )
