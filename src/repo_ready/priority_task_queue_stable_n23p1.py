"""FIFO-stable min-priority task queue built on :mod:`heapq`.

The lowest priority value is served first. Items sharing a priority are served
in the order they were pushed. Items themselves are never compared, so they may
be of any type, including unorderable or unhashable ones.

Priorities must be ``int`` or ``float`` and not NaN. Both rules are checked
before the queue is touched: an unorderable priority would otherwise fail part
way through a heap operation, and NaN would silently break the heap ordering.
"""

from __future__ import annotations

import heapq
import itertools
from typing import Generic, TypeVar

T = TypeVar("T")


class StablePriorityQueue(Generic[T]):
    """Min-priority queue with insertion-order tie breaking (not thread-safe)."""

    def __init__(self) -> None:
        self._heap: list[tuple[float, int, T]] = []
        # Unique, increasing tie breaker: it decides equal priorities in FIFO
        # order and guarantees that tuple comparison never reaches the item.
        self._sequence = itertools.count()

    def push(self, item: T, priority: float) -> None:
        """Add ``item`` with ``priority``.

        Raises ``TypeError`` if ``priority`` is not an ``int`` or ``float`` and
        ``ValueError`` if it is NaN.
        """
        if not isinstance(priority, (int, float)):
            raise TypeError(f"priority must be int or float, got {type(priority).__name__}")
        if priority != priority:
            raise ValueError("priority must not be NaN")
        heapq.heappush(self._heap, (priority, next(self._sequence), item))

    def pop(self) -> T:
        """Remove and return the next item; raise ``IndexError`` if empty."""
        if not self._heap:
            raise IndexError("pop from an empty priority queue")
        return heapq.heappop(self._heap)[2]

    def peek(self) -> T:
        """Return the next item without removing it; raise ``IndexError`` if empty."""
        if not self._heap:
            raise IndexError("peek at an empty priority queue")
        return self._heap[0][2]

    def __len__(self) -> int:
        return len(self._heap)
