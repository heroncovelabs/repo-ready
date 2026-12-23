"""Merge closed integer intervals and find uncovered gaps within a window.

Intervals are closed: ``(2, 5)`` covers the integers 2, 3, 4 and 5. Output is
always a new, sorted list of ``(start, end)`` tuples, independent of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

Interval = tuple[int, int]

__all__ = ["Interval", "merge_intervals", "find_gaps"]


def _require_int(value: object, name: str) -> int:
    # bool is a subclass of int but is never a meaningful bound.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _validate_interval(item: object, index: int) -> Interval:
    if isinstance(item, (str, bytes)) or not isinstance(item, Sequence):
        raise TypeError(
            f"interval at index {index} must be a (start, end) pair, "
            f"got {type(item).__name__}"
        )
    if len(item) != 2:
        raise ValueError(
            f"interval at index {index} must have exactly 2 elements, got {len(item)}"
        )
    start = _require_int(item[0], f"interval[{index}] start")
    end = _require_int(item[1], f"interval[{index}] end")
    if start > end:
        raise ValueError(f"interval at index {index} has start {start} > end {end}")
    return (start, end)


def merge_intervals(intervals: Iterable[Sequence[int]]) -> list[Interval]:
    """Return the sorted union of ``intervals`` with overlapping ones merged.

    Intervals sharing at least one integer are merged. Raises ``TypeError`` for
    non-pair items or non-int bounds and ``ValueError`` for wrong-length pairs
    or reversed bounds.
    """
    if isinstance(intervals, (str, bytes)) or not isinstance(intervals, Iterable):
        raise TypeError("intervals must be an iterable of (start, end) pairs")
    validated = [_validate_interval(item, i) for i, item in enumerate(intervals)]
    validated.sort()

    merged: list[Interval] = []
    for start, end in validated:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def find_gaps(
    intervals: Iterable[Sequence[int]], window_start: int, window_end: int
) -> list[Interval]:
    """Return the integer ranges in ``[window_start, window_end]`` not covered.

    Intervals extending beyond the window are clipped; intervals entirely
    outside it are ignored. Raises ``ValueError`` if ``window_start`` is
    greater than ``window_end``, plus the errors of :func:`merge_intervals`.
    """
    window_start = _require_int(window_start, "window_start")
    window_end = _require_int(window_end, "window_end")
    if window_start > window_end:
        raise ValueError(
            f"window_start {window_start} must not exceed window_end {window_end}"
        )

    gaps: list[Interval] = []
    cursor = window_start  # first integer not yet known to be covered
    for start, end in merge_intervals(intervals):
        if end < cursor:
            continue
        if start > window_end:
            break
        if start > cursor:
            gaps.append((cursor, start - 1))
        cursor = end + 1
        if cursor > window_end:
            return gaps
    gaps.append((cursor, window_end))
    return gaps
