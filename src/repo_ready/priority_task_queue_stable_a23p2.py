"""A FIFO-stable min-priority queue built on :mod:`heapq`.

:class:`StablePriorityQueue` pops the item with the smallest priority first.
Items that share a priority come out in the order they were pushed, so the
queue is stable and its output is fully deterministic.

Priorities must be real numbers (``int`` or ``float``); ``bool`` and ``NaN``
are rejected.  Items are never compared with each other, so they may be of
any type, including types that do not support ordering.

Pure standard library.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field
from typing import Any

__all__ = ["StablePriorityQueue"]


@dataclass(order=True)
class _Entry:
    priority: float
    seq: int
    item: Any = field(compare=False)


def _validate_priority(priority: object) -> float:
    if isinstance(priority, bool) or not isinstance(priority, (int, float)):
        raise TypeError(f"priority must be an int or float, got {priority!r}")
    if isinstance(priority, float) and math.isnan(priority):
        raise ValueError("priority must not be NaN")
    return priority


class StablePriorityQueue:
    """Min-priority queue where equal priorities pop in insertion order.

    ``push(item, priority)`` adds an item, ``pop()`` removes and returns the
    item with the smallest priority (earliest pushed on ties), and ``peek()``
    returns that item without removing it.  ``pop()`` and ``peek()`` raise
    :class:`IndexError` on an empty queue.
    """

    def __init__(self) -> None:
        self._heap: list[_Entry] = []
        self._counter = itertools.count()

    def push(self, item: Any, priority: float) -> None:
        """Add ``item`` with ``priority``.

        Raises :class:`TypeError` for a non-numeric or boolean priority and
        :class:`ValueError` for a NaN priority.
        """
        checked = _validate_priority(priority)
        heapq.heappush(self._heap, _Entry(checked, next(self._counter), item))

    def pop(self) -> Any:
        """Remove and return the next item; raise :class:`IndexError` if empty."""
        if not self._heap:
            raise IndexError("pop from an empty StablePriorityQueue")
        return heapq.heappop(self._heap).item

    def peek(self) -> Any:
        """Return the next item without removing it; raise :class:`IndexError` if empty."""
        if not self._heap:
            raise IndexError("peek from an empty StablePriorityQueue")
        return self._heap[0].item

    def clear(self) -> None:
        """Remove every item from the queue."""
        self._heap.clear()

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)
