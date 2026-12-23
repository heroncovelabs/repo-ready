"""Merge closed integer intervals and find uncovered gaps inside a window.

An interval ``(start, end)`` is a closed range of integers that contains both
endpoints, so ``(1, 3)`` covers ``1``, ``2`` and ``3``.  Two intervals are
merged when they overlap *or* touch: ``(1, 3)`` and ``(4, 6)`` together cover
the contiguous integers ``1`` through ``6`` and therefore become ``(1, 6)``.

Both public functions are pure and deterministic: inputs are never mutated,
and results are returned as lists of ``(start, end)`` tuples sorted ascending
by start.  Invalid input raises immediately rather than producing a partial
result:

* ``TypeError`` when an interval or window is not a 2-item sequence of ``int``
  (``bool`` is rejected even though it is an ``int`` subclass).
* ``ValueError`` when an interval or window has ``start > end``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

Interval = tuple[int, int]


def _coerce_interval(value: object, label: str) -> Interval:
    """Return ``value`` as an ``(start, end)`` tuple, validating its shape."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TypeError(f"{label} must be a (start, end) pair, got {value!r}")
    start, end = value
    if not _is_int(start) or not _is_int(end):
        raise TypeError(f"{label} bounds must be int, got {value!r}")
    if start > end:
        raise ValueError(f"{label} has start > end: {value!r}")
    return (start, end)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def merge_intervals(intervals: Iterable[Sequence[int]]) -> list[Interval]:
    """Return the minimal sorted list of intervals covering the same integers.

    Overlapping and adjacent intervals are combined, duplicates collapse, and
    the input order does not affect the output.  An empty input yields ``[]``.

    Raises:
        TypeError: if any interval is not a pair of ints.
        ValueError: if any interval has ``start > end``.
    """
    ordered = sorted(_coerce_interval(item, "interval") for item in intervals)
    merged: list[Interval] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def find_gaps(
    intervals: Iterable[Sequence[int]], start: int, end: int
) -> list[Interval]:
    """Return the integers in ``[start, end]`` not covered by ``intervals``.

    Coverage is computed with :func:`merge_intervals`, so intervals that extend
    outside the window are clipped to it.  Each returned gap is a closed
    interval, maximal and sorted ascending.  A fully covered window yields
    ``[]``; an empty ``intervals`` yields ``[(start, end)]``.

    Raises:
        TypeError: if ``start``/``end`` or any interval is not an int / pair of
            ints.
        ValueError: if ``start > end`` or any interval has ``start > end``.
    """
    window = _coerce_interval((start, end), "window")
    window_start, window_end = window

    gaps: list[Interval] = []
    cursor = window_start
    for covered_start, covered_end in merge_intervals(intervals):
        if covered_end < window_start or covered_start > window_end:
            continue
        if covered_start > cursor:
            gaps.append((cursor, covered_start - 1))
        cursor = max(cursor, covered_end + 1)
        if cursor > window_end:
            break
    if cursor <= window_end:
        gaps.append((cursor, window_end))
    return gaps
