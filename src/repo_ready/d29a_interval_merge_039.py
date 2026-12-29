"""Merge, intersect and subtract half-open UTC timestamp intervals.

Pure standard library.  An :class:`Interval` covers ``[start, end)``: it
contains ``start`` but not ``end``, so ``[09:00, 10:00)`` and
``[10:00, 11:00)`` touch without overlapping and merge into one interval with
no gap between them.

Intervals may be given as :class:`Interval` objects or as mappings with exactly
the keys ``start`` and ``end``.  Each bound is either a timezone-aware
:class:`~datetime.datetime` with a zero UTC offset or an ISO 8601 string of the
form ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` ending in ``Z`` or ``+00:00``.  Anything
else -- naive or non-UTC datetimes, other string layouts, out-of-range fields,
empty or inverted intervals, missing or unknown keys -- raises
:class:`ValueError`.

Every function returns merged intervals sorted by start, so results do not
depend on input order.  Durations are exact :class:`~datetime.timedelta`
values.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "Interval",
    "IntervalLike",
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


def parse_timestamp(text: str) -> datetime:
    """Parse ``YYYY-MM-DDTHH:MM:SS[.ffffff]`` with a ``Z`` or ``+00:00`` suffix."""
    if not isinstance(text, str):
        raise ValueError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text)
    if match is None:
        raise ValueError(
            f"invalid UTC timestamp {text!r}; expected YYYY-MM-DDTHH:MM:SS[.ffffff]Z"
        )
    year, month, day, hour, minute, second, fraction = match.groups()
    microsecond = int((fraction or "").ljust(6, "0"))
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
        raise ValueError(f"invalid UTC timestamp {text!r}: {exc}") from None


def _require_utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"{field} must be a datetime, got {type(value).__name__}")
    offset = value.utcoffset()
    if offset is None:
        raise ValueError(f"{field} must be timezone-aware UTC, got naive {value.isoformat()}")
    if offset:
        raise ValueError(f"{field} must be in UTC, got offset {offset} in {value.isoformat()}")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, order=True)
class Interval:
    """Half-open UTC interval ``[start, end)`` with ``start < end``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start = _require_utc(self.start, "start")
        end = _require_utc(self.end, "end")
        if start >= end:
            raise ValueError(
                f"interval start {start.isoformat()} must be before end {end.isoformat()}"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


IntervalLike = Interval | Mapping[str, object]


@dataclass(frozen=True)
class IntervalReport:
    """Merged coverage, the gaps between it and their exact totals."""

    merged: tuple[Interval, ...]
    gaps: tuple[Interval, ...]
    covered: timedelta
    gap_total: timedelta


def parse_interval(record: IntervalLike) -> Interval:
    """Return ``record`` as an :class:`Interval`, validating every field."""
    if isinstance(record, Interval):
        return record
    if not isinstance(record, Mapping):
        raise ValueError(f"interval record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    if keys != _RECORD_KEYS:
        found = ", ".join(sorted(map(repr, keys))) or "none"
        raise ValueError(f"interval record must have exactly the keys 'start' and 'end', got {found}")
    start, end = record["start"], record["end"]
    return Interval(
        parse_timestamp(start) if isinstance(start, str) else start,  # type: ignore[arg-type]
        parse_timestamp(end) if isinstance(end, str) else end,  # type: ignore[arg-type]
    )


def _parse_all(intervals: Iterable[IntervalLike]) -> list[Interval]:
    if isinstance(intervals, (str, bytes, Mapping)) or not isinstance(intervals, Iterable):
        raise ValueError(
            f"intervals must be an iterable of interval records, got {type(intervals).__name__}"
        )
    return [parse_interval(record) for record in intervals]


def merge_intervals(intervals: Iterable[IntervalLike]) -> list[Interval]:
    """Coalesce overlapping and touching intervals, sorted by start."""
    merged: list[Interval] = []
    for interval in sorted(_parse_all(intervals)):
        if merged and interval.start <= merged[-1].end:
            if interval.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, interval.end)
        else:
            merged.append(interval)
    return merged


def intersect_intervals(
    left: Iterable[IntervalLike], right: Iterable[IntervalLike]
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
    base: Iterable[IntervalLike], removed: Iterable[IntervalLike]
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
            cursor = cut.end
            if cursor >= interval.end:
                break
        if cursor < interval.end:
            result.append(Interval(cursor, interval.end))
    return result


def find_gaps(
    intervals: Iterable[IntervalLike], *, within: IntervalLike | None = None
) -> list[Interval]:
    """Return uncovered spans between intervals.

    Without ``within`` only the gaps between the first start and the last end
    are reported; with it, uncovered time at either end of the window counts too.
    """
    merged = merge_intervals(intervals)
    if within is None:
        return [Interval(prev.end, nxt.start) for prev, nxt in zip(merged, merged[1:])]
    return subtract_intervals([within], merged)


def total_duration(intervals: Iterable[IntervalLike]) -> timedelta:
    """Return the exact time covered, counting overlaps once."""
    return sum((interval.duration for interval in merge_intervals(intervals)), timedelta())


def summarize_intervals(
    intervals: Iterable[IntervalLike], *, within: IntervalLike | None = None
) -> IntervalReport:
    """Merge ``intervals`` and report coverage and gaps.

    With ``within`` the coverage is clipped to that window, so ``covered``
    plus ``gap_total`` equals the window's duration.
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
