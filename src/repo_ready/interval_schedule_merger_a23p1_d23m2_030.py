"""Merge closed integer intervals and compute uncovered gaps in a window."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

Interval = Tuple[int, int]


class IntervalError(ValueError):
    """Raised for invalid interval or window input."""


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise IntervalError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _normalize(intervals: Iterable[Sequence[int]]) -> List[Interval]:
    if intervals is None or isinstance(intervals, (str, bytes)):
        raise IntervalError("intervals must be an iterable of (start, end) pairs")
    out: List[Interval] = []
    for i, item in enumerate(intervals):
        if isinstance(item, (str, bytes)) or not isinstance(item, (tuple, list)) or len(item) != 2:
            raise IntervalError(f"interval {i} must be a (start, end) pair")
        s = _check_int(item[0], f"interval {i} start")
        e = _check_int(item[1], f"interval {i} end")
        if s > e:
            raise IntervalError(f"interval {i} start {s} is greater than end {e}")
        out.append((s, e))
    return out


def merge_intervals(intervals: Iterable[Sequence[int]]) -> List[Interval]:
    """Merge overlapping closed intervals (sharing at least one integer).

    Intervals that are merely adjacent (e.g. (1, 2) and (3, 4)) stay separate.
    The result is sorted by start.
    """
    items = sorted(_normalize(intervals))
    merged: List[Interval] = []
    for s, e in items:
        if merged and s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def find_gaps(
    intervals: Iterable[Sequence[int]], start: int, end: int
) -> List[Interval]:
    """Return uncovered closed integer ranges inside the window [start, end]."""
    ws = _check_int(start, "start")
    we = _check_int(end, "end")
    if ws > we:
        raise IntervalError(f"window start {ws} is greater than end {we}")
    gaps: List[Interval] = []
    cursor = ws
    for s, e in merge_intervals(intervals):
        if e < ws:
            continue
        if s > we:
            break
        if s > cursor:
            gaps.append((cursor, s - 1))
        cursor = max(cursor, e + 1)
        if cursor > we:
            break
    if cursor <= we:
        gaps.append((cursor, we))
    return gaps
