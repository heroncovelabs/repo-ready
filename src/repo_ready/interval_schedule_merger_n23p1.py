"""Merge closed integer intervals and find uncovered gaps within a window.

Intervals are closed: ``(2, 5)`` covers the integers 2, 3, 4 and 5. Two
intervals are merged when they share at least one integer, e.g. ``(1, 3)``
and ``(3, 6)`` become ``(1, 6)``. Intervals that merely touch, such as
``(1, 2)`` and ``(3, 4)``, stay separate (pass ``merge_adjacent=True`` to
join them). Gaps are reported as closed integer intervals of uncovered points.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

Interval = tuple[int, int]


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _validate_interval(raw: object, index: int) -> Interval:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError(f"interval {index} must be a (start, end) pair, got {type(raw).__name__}")
    if len(raw) != 2:
        raise ValueError(f"interval {index} must have exactly 2 items, got {len(raw)}")
    lo = _require_int(raw[0], f"interval {index} start")
    hi = _require_int(raw[1], f"interval {index} end")
    if lo > hi:
        raise ValueError(f"interval {index} start {lo} is greater than end {hi}")
    return (lo, hi)


def merge_intervals(
    intervals: Iterable[Sequence[int]], *, merge_adjacent: bool = False
) -> list[Interval]:
    """Return the sorted, non-overlapping union of ``intervals``.

    Raises ``TypeError`` for non-pair or non-int items and ``ValueError`` for
    pairs of the wrong length or with ``start > end``.
    """
    if isinstance(intervals, (str, bytes)):
        raise TypeError("intervals must be an iterable of (start, end) pairs")
    validated = sorted(_validate_interval(raw, i) for i, raw in enumerate(intervals))
    reach = 1 if merge_adjacent else 0
    merged: list[Interval] = []
    for lo, hi in validated:
        if merged and lo <= merged[-1][1] + reach:
            prev_lo, prev_hi = merged[-1]
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def find_gaps(intervals: Iterable[Sequence[int]], start: int, end: int) -> list[Interval]:
    """Return the closed integer ranges in ``[start, end]`` not covered by ``intervals``.

    Intervals extending beyond the window are clipped to it. Raises
    ``TypeError``/``ValueError`` for invalid intervals or window bounds,
    including ``start > end``.
    """
    start = _require_int(start, "start")
    end = _require_int(end, "end")
    if start > end:
        raise ValueError(f"window start {start} is greater than end {end}")
    gaps: list[Interval] = []
    cursor = start
    for lo, hi in merge_intervals(intervals, merge_adjacent=True):
        if hi < start:
            continue
        if lo > end:
            break
        if lo > cursor:
            gaps.append((cursor, lo - 1))
        cursor = max(cursor, hi + 1)
        if cursor > end:
            return gaps
    if cursor <= end:
        gaps.append((cursor, end))
    return gaps
