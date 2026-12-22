"""Merge closed integer intervals and find uncovered gaps in a window.

Intervals are closed: ``(2, 5)`` covers the integers 2, 3, 4 and 5.  Because
the values are integers, intervals that merely touch (``(1, 3)`` and
``(4, 6)``) leave no uncovered integer between them and are merged as well as
overlapping ones.

:func:`merge_intervals` returns the sorted, disjoint union of the input and
:func:`find_gaps` returns the closed ranges inside a caller-supplied
``[start, end]`` window that no interval covers.  Both are pure and return the
same output for the same input regardless of input order.  Malformed input
raises :class:`IntervalError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

Interval = tuple[int, int]


class IntervalError(ValueError):
    """Raised for malformed intervals or windows."""


def _require_int(value: object, label: str) -> int:
    # bool is a subclass of int but never a meaningful bound.
    if isinstance(value, bool) or not isinstance(value, int):
        raise IntervalError(f"{label} must be an int, got {type(value).__name__}")
    return value


def _validate_interval(raw: object, index: int) -> Interval:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 2:
        raise IntervalError(f"interval {index} must be a (start, end) pair, got {raw!r}")
    low = _require_int(raw[0], f"interval {index} start")
    high = _require_int(raw[1], f"interval {index} end")
    if low > high:
        raise IntervalError(f"interval {index} start {low} is greater than end {high}")
    return (low, high)


def merge_intervals(intervals: Iterable[Sequence[int]]) -> list[Interval]:
    """Return the sorted union of ``intervals`` as disjoint, non-adjacent pairs."""
    validated = sorted(_validate_interval(raw, index) for index, raw in enumerate(intervals))
    merged: list[Interval] = []
    for low, high in validated:
        if merged and low <= merged[-1][1] + 1:
            previous_low, previous_high = merged[-1]
            merged[-1] = (previous_low, max(previous_high, high))
        else:
            merged.append((low, high))
    return merged


def find_gaps(intervals: Iterable[Sequence[int]], start: int, end: int) -> list[Interval]:
    """Return the closed ranges within ``[start, end]`` not covered by ``intervals``.

    Intervals may extend beyond the window; only the part inside it matters.
    """
    start = _require_int(start, "window start")
    end = _require_int(end, "window end")
    if start > end:
        raise IntervalError(f"window start {start} is greater than end {end}")

    gaps: list[Interval] = []
    cursor = start
    for low, high in merge_intervals(intervals):
        if high < cursor:
            continue
        if low > end:
            break
        if low > cursor:
            gaps.append((cursor, low - 1))
        cursor = high + 1
        if cursor > end:
            return gaps
    gaps.append((cursor, end))
    return gaps
