"""FIFO-stable min-priority queue built on :mod:`heapq`.

Items are popped in ascending priority order.  Items that share a priority
are popped in the order they were pushed (first in, first out), so the
output is fully deterministic for a given sequence of operations.

Priorities must be ``int`` or ``float`` values; ``bool`` and ``NaN`` are
rejected because they make ordering ambiguous.  Items themselves are never
compared, so any object can be queued.
"""

from __future__ import annotations

import heapq
import itertools
from typing import Generic, TypeVar

T = TypeVar("T")

__all__ = ["StableMinPriorityQueue", "validate_priority"]


def validate_priority(priority: object) -> int | float:
    """Return ``priority`` unchanged if it is a usable priority.

    Raises ``TypeError`` for anything other than ``int`` or ``float``
    (including ``bool``) and ``ValueError`` for ``NaN``.
    """
    if isinstance(priority, bool) or not isinstance(priority, (int, float)):
        raise TypeError(
            f"priority must be int or float, not {type(priority).__name__}"
        )
    if isinstance(priority, float) and priority != priority:
        raise ValueError("priority must not be NaN")
    return priority


class StableMinPriorityQueue(Generic[T]):
    """Min-priority queue that breaks priority ties in insertion order.

    ``push`` adds an item with a priority, ``pop`` removes and returns the
    item with the smallest priority (oldest first among equals), and ``peek``
    returns that item without removing it.  ``pop`` and ``peek`` raise
    ``IndexError`` on an empty queue.
    """

    def __init__(self) -> None:
        self._heap: list[tuple[int | float, int, T]] = []
        self._counter = itertools.count()

    def push(self, item: T, priority: int | float) -> None:
        """Add ``item`` with ``priority``."""
        checked = validate_priority(priority)
        heapq.heappush(self._heap, (checked, next(self._counter), item))

    def pop(self) -> T:
        """Remove and return the oldest item with the smallest priority."""
        if not self._heap:
            raise IndexError("pop from an empty priority queue")
        return heapq.heappop(self._heap)[2]

    def peek(self) -> T:
        """Return the item that ``pop`` would remove, without removing it."""
        if not self._heap:
            raise IndexError("peek at an empty priority queue")
        return self._heap[0][2]

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)
