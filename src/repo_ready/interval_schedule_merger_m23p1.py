"""Merge overlapping closed integer intervals and find gaps inside a window.

Pure standard library.  Intervals are ``(start, end)`` pairs of ints with
both ends inclusive, so ``(1, 3)`` covers 1, 2 and 3.

- :func:`merge_intervals` returns the sorted, disjoint intervals covering the
  same integers as the input.  Two intervals are merged only when they share
  at least one integer; ``(1, 2)`` and ``(3, 4)`` stay separate.
- :func:`find_gaps` returns the maximal closed sub-intervals of the caller's
  ``[start, end]`` window that no input interval covers.

Malformed input raises :class:`ValueError`: an interval that is not a pair of
ints, an interval with ``start > end``, booleans, or a window with
``start > end``.
"""

from __future__ import annotations

from collections.abc import Iterable

__all__ = ["find_gaps", "merge_intervals"]


def _check_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int, got {value!r}")
    return value


def _coerce_interval(item: object, index: int) -> tuple[int, int]:
    if not isinstance(item, (tuple, list)) or len(item) != 2:
        raise ValueError(f"interval {index} must be a (start, end) pair, got {item!r}")
    start = _check_int(item[0], f"interval {index} start")
    end = _check_int(item[1], f"interval {index} end")
    if start > end:
        raise ValueError(f"interval {index} has start {start} after end {end}")
    return start, end


def _check_window(start: object, end: object) -> tuple[int, int]:
    window_start = _check_int(start, "window start")
    window_end = _check_int(end, "window end")
    if window_start > window_end:
        raise ValueError(f"window start {window_start} is after window end {window_end}")
    return window_start, window_end


def merge_intervals(intervals: Iterable[object]) -> list[tuple[int, int]]:
    """Return the sorted, disjoint intervals covering the same integers.

    An empty input gives an empty list.  Raises :class:`ValueError` for any
    malformed interval.
    """
    pairs = sorted(_coerce_interval(item, i) for i, item in enumerate(intervals))
    merged: list[tuple[int, int]] = []
    for start, end in pairs:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def find_gaps(intervals: Iterable[object], start: object, end: object) -> list[tuple[int, int]]:
    """Return the uncovered closed sub-intervals of the window ``[start, end]``.

    Intervals extending outside the window are clipped to it.  Gaps are
    returned in ascending order; a fully covered window gives an empty list.
    Raises :class:`ValueError` for a malformed window or interval.
    """
    window_start, window_end = _check_window(start, end)
    merged = merge_intervals(intervals)
    gaps: list[tuple[int, int]] = []
    cursor = window_start
    for item_start, item_end in merged:
        if cursor > window_end:
            break
        if item_end < cursor:
            continue
        if item_start > window_end:
            break
        if item_start > cursor:
            gaps.append((cursor, item_start - 1))
        cursor = item_end + 1
    if cursor <= window_end:
        gaps.append((cursor, window_end))
    return gaps
