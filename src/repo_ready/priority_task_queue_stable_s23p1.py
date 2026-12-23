"""A FIFO-stable min-priority queue built on :mod:`heapq`.

:class:`StablePriorityQueue` returns the item with the lowest priority first.
Items with equal priority are returned in the order they were pushed.  Each
heap entry carries a monotonically increasing sequence number, so items are
never compared with each other and need not be orderable or hashable.
"""

from __future__ import annotations

import heapq
import itertools
from typing import Generic, TypeVar

T = TypeVar("T")


class StablePriorityQueue(Generic[T]):
    """Min-priority queue with FIFO ordering among equal priorities.

    Priorities are ``int`` or ``float`` values; equal numbers such as ``1`` and
    ``1.0`` share one FIFO order.  The queue is not thread-safe.
    """

    def __init__(self) -> None:
        self._heap: list[tuple[int | float, int, T]] = []
        self._sequence = itertools.count()

    def push(self, item: T, priority: int | float) -> None:
        """Add *item* with *priority*; lower values are popped first.

        Raises :class:`TypeError` if *priority* is not an ``int`` or ``float``
        and :class:`ValueError` if it is NaN, which has no ordering.
        """
        if not isinstance(priority, (int, float)):
            raise TypeError(f"priority must be int or float, not {type(priority).__name__}")
        if priority != priority:
            raise ValueError("priority must not be NaN")
        heapq.heappush(self._heap, (priority, next(self._sequence), item))

    def pop(self) -> T:
        """Remove and return the next item; raise :class:`IndexError` if empty."""
        if not self._heap:
            raise IndexError("pop from an empty priority queue")
        return heapq.heappop(self._heap)[2]

    def peek(self) -> T:
        """Return the next item without removing it; raise :class:`IndexError` if empty."""
        if not self._heap:
            raise IndexError("peek at an empty priority queue")
        return self._heap[0][2]

    def __len__(self) -> int:
        return len(self._heap)
