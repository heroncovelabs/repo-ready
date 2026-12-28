"""Merge, intersect and subtract half-open UTC time intervals.

An :class:`Interval` covers ``[start, end)``: ``start`` is included and ``end``
is excluded, so ``[1, 2)`` and ``[2, 3)`` touch but do not overlap. Both
boundaries must be timezone-aware UTC datetimes and ``start`` must be strictly
before ``end``; empty or reversed intervals are rejected.

All public functions return tuples sorted by ``start`` with no overlapping or
touching members (except :func:`subtract_intervals`, which only ever returns
pieces of its first argument, already normalised). Inputs are never mutated.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_ZERO = timedelta(0)


def parse_timestamp(value: str | datetime) -> datetime:
    """Return ``value`` as an aware UTC datetime.

    Strings must be ISO 8601 with an explicit UTC offset, either ``Z`` or
    ``+00:00``. Naive datetimes and non-UTC offsets are rejected.
    """
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid ISO 8601 timestamp: {value!r}") from exc
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError(f"timestamp must be str or datetime, not {type(value).__name__}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"timestamp must be timezone-aware UTC: {value!r}")
    if parsed.utcoffset() != _ZERO:
        raise ValueError(f"timestamp must be UTC (offset +00:00): {value!r}")
    return parsed.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class Interval:
    """A half-open UTC interval ``[start, end)``."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        for field_name in ("start", "end"):
            value = getattr(self, field_name)
            if not isinstance(value, datetime):
                raise TypeError(f"{field_name} must be a datetime, not {type(value).__name__}")
            if value.tzinfo is None or value.utcoffset() != _ZERO:
                raise ValueError(f"{field_name} must be timezone-aware UTC: {value!r}")
        if self.start >= self.end:
            raise ValueError(f"start must be before end: {self.start!r} >= {self.end!r}")

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


def make_interval(start: str | datetime, end: str | datetime) -> Interval:
    """Build an :class:`Interval` from ISO 8601 strings or datetimes."""
    return Interval(parse_timestamp(start), parse_timestamp(end))


def _collect(intervals: Iterable[Interval], label: str = "intervals") -> list[Interval]:
    items: list[Interval] = []
    for item in intervals:
        if not isinstance(item, Interval):
            raise TypeError(f"{label} must contain Interval objects, not {type(item).__name__}")
        items.append(item)
    return items


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return the union of ``intervals`` as sorted, disjoint, non-touching pieces."""
    merged: list[Interval] = []
    for item in sorted(_collect(intervals), key=lambda i: (i.start, i.end)):
        if merged and item.start <= merged[-1].end:
            if item.end > merged[-1].end:
                merged[-1] = Interval(merged[-1].start, item.end)
        else:
            merged.append(item)
    return tuple(merged)


def intersect_intervals(
    left: Iterable[Interval], right: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by both ``left`` and ``right``."""
    a = merge_intervals(left)
    b = merge_intervals(right)
    result: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i].start, b[j].start)
        hi = min(a[i].end, b[j].end)
        if lo < hi:
            result.append(Interval(lo, hi))
        if a[i].end <= b[j].end:
            i += 1
        else:
            j += 1
    return tuple(result)


def subtract_intervals(
    base: Iterable[Interval], remove: Iterable[Interval]
) -> tuple[Interval, ...]:
    """Return the time covered by ``base`` but not by ``remove``."""
    cuts = merge_intervals(remove)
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


def gaps(
    intervals: Iterable[Interval], within: Interval | None = None
) -> tuple[Interval, ...]:
    """Report the uncovered time.

    Without ``within``, returns the gaps between consecutive merged pieces.
    With ``within``, returns every uncovered part of that window, including
    leading and trailing gaps.
    """
    merged = merge_intervals(intervals)
    if within is None:
        return tuple(
            Interval(earlier.end, later.start) for earlier, later in zip(merged, merged[1:])
        )
    if not isinstance(within, Interval):
        raise TypeError(f"within must be an Interval, not {type(within).__name__}")
    return subtract_intervals((within,), merged)


def total_duration(intervals: Iterable[Interval]) -> timedelta:
    """Return the total covered time, counting overlaps only once."""
    return sum((piece.duration for piece in merge_intervals(intervals)), _ZERO)
