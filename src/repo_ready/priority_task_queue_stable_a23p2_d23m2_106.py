"""FIFO-stable min-priority queue built on :mod:`heapq`.

Items with a smaller priority value are popped first. Items that share the same
priority are popped in the order they were pushed (first in, first out). This is
achieved by storing each heap entry as ``(priority, sequence, item)`` where
``sequence`` is a monotonically increasing insertion counter, so the item itself
is never compared.
"""

from __future__ import annotations

import heapq
import itertools
import math
from typing import Any, Iterator, List, Tuple, Union

__all__ = ["EmptyQueueError", "StablePriorityQueue"]

Number = Union[int, float]


class EmptyQueueError(IndexError):
    """Raised when peeking at or popping from an empty queue."""


def _validate_priority(priority: object) -> Number:
    """Return ``priority`` if it is a usable numeric priority, else raise.

    Booleans are rejected even though they subclass ``int``; NaN is rejected
    because it has no consistent ordering.
    """
    if isinstance(priority, bool) or not isinstance(priority, (int, float)):
        raise TypeError(
            f"priority must be an int or float, not {type(priority).__name__}"
        )
    if isinstance(priority, float) and math.isnan(priority):
        raise ValueError("priority must not be NaN")
    return priority


class StablePriorityQueue:
    """A min-priority queue that preserves insertion order for equal priorities.

    Example:
        >>> q = StablePriorityQueue()
        >>> q.push("low", 5)
        >>> q.push("first-high", 1)
        >>> q.push("second-high", 1)
        >>> [q.pop(), q.pop(), q.pop()]
        ['first-high', 'second-high', 'low']
    """

    def __init__(self) -> None:
        self._heap: List[Tuple[Number, int, Any]] = []
        self._counter: Iterator[int] = itertools.count()

    def push(self, item: Any, priority: Number) -> None:
        """Add ``item`` with the given ``priority`` (smaller pops first).

        Raises:
            TypeError: if ``priority`` is not an int or float (bools rejected).
            ValueError: if ``priority`` is NaN.
        """
        valid = _validate_priority(priority)
        heapq.heappush(self._heap, (valid, next(self._counter), item))

    def pop(self) -> Any:
        """Remove and return the oldest item among those with the lowest priority.

        Raises:
            EmptyQueueError: if the queue is empty.
        """
        if not self._heap:
            raise EmptyQueueError("pop from an empty queue")
        _, _, item = heapq.heappop(self._heap)
        return item

    def peek(self) -> Any:
        """Return the item that :meth:`pop` would return, without removing it.

        Raises:
            EmptyQueueError: if the queue is empty.
        """
        if not self._heap:
            raise EmptyQueueError("peek at an empty queue")
        return self._heap[0][2]

    def clear(self) -> None:
        """Remove all items. Insertion sequencing continues unaffected."""
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)
