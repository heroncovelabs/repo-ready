"""FIFO-stable min-priority queue built on :mod:`heapq`.

The item with the numerically lowest priority is served first.  Items with
equal priority (including ``1`` and ``1.0``) are served in the order they were
pushed.  Items themselves are never compared, so they may be of any type.
"""

from __future__ import annotations

import heapq
import math
from typing import Generic, TypeVar

T = TypeVar("T")


class EmptyQueueError(IndexError):
    """Raised when popping or peeking an empty queue."""


class StablePriorityQueue(Generic[T]):
    """Min-priority queue preserving insertion order among equal priorities."""

    def __init__(self) -> None:
        self._heap: list[tuple[int | float, int, T]] = []
        self._next_sequence = 0

    def push(self, item: T, priority: int | float) -> None:
        """Add ``item`` with ``priority``.

        Raises :class:`TypeError` if ``priority`` is not an ``int`` or ``float``
        (``bool`` is rejected) and :class:`ValueError` if it is NaN.  A rejected
        push leaves the queue unchanged.
        """
        if isinstance(priority, bool) or not isinstance(priority, (int, float)):
            raise TypeError(f"priority must be an int or float, not {type(priority).__name__}")
        # Only floats can be NaN; math.isnan would overflow on very large ints.
        if isinstance(priority, float) and math.isnan(priority):
            raise ValueError("priority must not be NaN")
        heapq.heappush(self._heap, (priority, self._next_sequence, item))
        self._next_sequence += 1

    def pop(self) -> T:
        """Remove and return the next item.

        Raises :class:`EmptyQueueError` if the queue is empty.
        """
        if not self._heap:
            raise EmptyQueueError("pop from an empty priority queue")
        return heapq.heappop(self._heap)[2]

    def peek(self) -> T:
        """Return the next item without removing it.

        Raises :class:`EmptyQueueError` if the queue is empty.
        """
        if not self._heap:
            raise EmptyQueueError("peek at an empty priority queue")
        return self._heap[0][2]

    def __len__(self) -> int:
        """Return the number of queued items."""
        return len(self._heap)
