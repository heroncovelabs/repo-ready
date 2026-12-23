"""FIFO-stable min-priority queue built on heapq.

Items with equal priority are popped in insertion order.
"""

from __future__ import annotations

import heapq
import itertools
from typing import Any, Generic, Iterator, List, Tuple, TypeVar

T = TypeVar("T")


def _check_priority(priority: object) -> float:
    if isinstance(priority, bool) or not isinstance(priority, (int, float)):
        raise TypeError("priority must be an int or float")
    if priority != priority:
        raise ValueError("priority must not be NaN")
    return priority  # type: ignore[return-value]


class StablePriorityQueue(Generic[T]):
    """Min-priority queue; ties are resolved FIFO."""

    def __init__(self) -> None:
        self._heap: List[Tuple[float, int, Any]] = []
        self._counter = itertools.count()

    def push(self, item: T, priority: float) -> None:
        """Insert ``item`` with ``priority`` (lower pops first)."""
        prio = _check_priority(priority)
        heapq.heappush(self._heap, (prio, next(self._counter), item))

    def pop(self) -> T:
        """Remove and return the lowest-priority (oldest on ties) item."""
        if not self._heap:
            raise IndexError("pop from empty queue")
        return heapq.heappop(self._heap)[2]

    def peek(self) -> T:
        """Return the next item without removing it."""
        if not self._heap:
            raise IndexError("peek at empty queue")
        return self._heap[0][2]

    def drain(self) -> List[T]:
        """Pop all items in order."""
        out: List[T] = []
        while self._heap:
            out.append(self.pop())
        return out

    def clear(self) -> None:
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __iter__(self) -> Iterator[T]:
        """Iterate items in pop order without consuming the queue."""
        return iter([e[2] for e in sorted(self._heap, key=lambda e: (e[0], e[1]))])


def sort_stable(pairs: List[Tuple[T, float]]) -> List[T]:
    """Return items from (item, priority) pairs in stable min-priority order."""
    q: StablePriorityQueue[T] = StablePriorityQueue()
    for item, prio in pairs:
        q.push(item, prio)
    return q.drain()
