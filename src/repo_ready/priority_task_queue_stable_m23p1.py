"""A FIFO-stable min-priority queue built on :mod:`heapq`.

Items with the lowest priority value are popped first.  Items that share a
priority are popped in the order they were pushed (first in, first out), so
the output is fully deterministic and never depends on comparing the items
themselves.

Priorities must be real numbers (``int`` or ``float``; ``bool`` is rejected).
``NaN`` is rejected because it has no ordering, while infinities are allowed.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Generic, TypeVar

__all__ = ["StablePriorityQueue"]

T = TypeVar("T")


@dataclass(frozen=True, order=True)
class _Entry(Generic[T]):
    priority: float
    sequence: int
    item: T = field(compare=False)


def _validate_priority(priority: object) -> float:
    if isinstance(priority, bool) or not isinstance(priority, (int, float)):
        raise TypeError(f"priority must be a real number, got {priority!r}")
    if isinstance(priority, float) and math.isnan(priority):
        raise ValueError("priority must not be NaN")
    return priority


class StablePriorityQueue(Generic[T]):
    """Min-priority queue that preserves insertion order among equal priorities.

    ``push`` adds an item with a priority, ``pop`` removes and returns the
    item with the lowest priority (oldest first on ties), and ``peek`` returns
    that item without removing it.  ``pop`` and ``peek`` on an empty queue
    raise :class:`IndexError`.
    """

    def __init__(self, items: Iterable[tuple[float, T]] = ()) -> None:
        self._heap: list[_Entry[T]] = []
        self._counter = itertools.count()
        for priority, item in items:
            self.push(item, priority)

    def push(self, item: T, priority: float) -> None:
        """Add ``item`` with ``priority``.

        Raises :class:`TypeError` for a non-numeric or boolean priority and
        :class:`ValueError` for a NaN priority.
        """
        checked = _validate_priority(priority)
        heapq.heappush(self._heap, _Entry(checked, next(self._counter), item))

    def pop(self) -> T:
        """Remove and return the oldest item with the lowest priority."""
        if not self._heap:
            raise IndexError("pop from an empty priority queue")
        return heapq.heappop(self._heap).item

    def peek(self) -> T:
        """Return the item that :meth:`pop` would return, without removing it."""
        if not self._heap:
            raise IndexError("peek at an empty priority queue")
        return self._heap[0].item

    def peek_priority(self) -> float:
        """Return the priority of the item that :meth:`pop` would return."""
        if not self._heap:
            raise IndexError("peek at an empty priority queue")
        return self._heap[0].priority

    def drain(self) -> Iterator[T]:
        """Yield and remove every item in pop order until the queue is empty."""
        while self._heap:
            yield self.pop()

    def clear(self) -> None:
        """Remove all items."""
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __repr__(self) -> str:
        return f"StablePriorityQueue(size={len(self._heap)})"
