"""Deterministic min-heap priority queue with priority updates and cancellation.

Pure standard library.  :class:`TaskPriorityQueue` orders tasks by ascending
priority; tasks with equal priority leave in the order they were pushed (or
last re-prioritised), so the pop order never depends on hashing or timing.
Typical use is ordering public repo and private repo work items, for
example Graded jobs::

    queue = TaskPriorityQueue()
    queue.push("public-repo-lint", 2)
    queue.push("private-repo-audit", 1)
    queue.update("public-repo-lint", 0)
    queue.cancel("private-repo-audit")
    queue.pop()  # ("public-repo-lint", 0)

Updates and cancellations use lazy deletion: superseded heap entries stay in
the heap until they reach the top (or the heap is compacted) and are then
discarded, keeping every operation ``O(log n)`` amortised.
"""

from __future__ import annotations

import heapq
import math

__all__ = ["Priority", "TaskPriorityQueue"]

Priority = int | float

_HeapEntry = tuple[Priority, int, str]


def _check_task_id(task_id: object) -> str:
    if not isinstance(task_id, str):
        raise TypeError(f"task_id must be a str, not {type(task_id).__name__}")
    if not task_id.strip():
        raise ValueError("task_id must be a non-blank string")
    return task_id


def _check_priority(priority: object) -> Priority:
    if isinstance(priority, bool) or not isinstance(priority, (int, float)):
        raise TypeError(f"priority must be an int or float, not {type(priority).__name__}")
    if isinstance(priority, float) and not math.isfinite(priority):
        raise ValueError("priority must be a finite number")
    return priority


class TaskPriorityQueue:
    """Min-heap of unique task ids ordered by ``(priority, insertion order)``."""

    __slots__ = ("_heap", "_live", "_counter")

    def __init__(self) -> None:
        self._heap: list[_HeapEntry] = []
        self._live: dict[str, tuple[Priority, int]] = {}
        self._counter = 0

    def __len__(self) -> int:
        return len(self._live)

    def __bool__(self) -> bool:
        return bool(self._live)

    def __contains__(self, task_id: object) -> bool:
        return isinstance(task_id, str) and task_id in self._live

    def push(self, task_id: str, priority: Priority) -> None:
        """Add a new task; raise ``ValueError`` if it is already queued."""
        task_id = _check_task_id(task_id)
        priority = _check_priority(priority)
        if task_id in self._live:
            raise ValueError(f"task {task_id!r} is already queued")
        self._insert(task_id, priority)

    def update(self, task_id: str, priority: Priority) -> None:
        """Change the priority of a queued task.

        The task is placed behind other tasks of equal priority, as if it had
        just been pushed.  Raises ``KeyError`` if the task is not queued.
        """
        task_id = _check_task_id(task_id)
        priority = _check_priority(priority)
        if task_id not in self._live:
            raise KeyError(task_id)
        self._insert(task_id, priority)

    def cancel(self, task_id: str) -> Priority:
        """Remove a queued task and return its priority.

        Raises ``KeyError`` if the task is not queued.
        """
        task_id = _check_task_id(task_id)
        if task_id not in self._live:
            raise KeyError(task_id)
        priority, _ = self._live.pop(task_id)
        self._maybe_compact()
        return priority

    def priority(self, task_id: str) -> Priority:
        """Return the current priority of a queued task."""
        task_id = _check_task_id(task_id)
        if task_id not in self._live:
            raise KeyError(task_id)
        return self._live[task_id][0]

    def peek(self) -> tuple[str, Priority]:
        """Return the next ``(task_id, priority)`` without removing it."""
        self._drop_stale_top()
        if not self._heap:
            raise IndexError("peek from an empty priority queue")
        priority, _, task_id = self._heap[0]
        return task_id, priority

    def pop(self) -> tuple[str, Priority]:
        """Remove and return the next ``(task_id, priority)``."""
        self._drop_stale_top()
        if not self._heap:
            raise IndexError("pop from an empty priority queue")
        priority, _, task_id = heapq.heappop(self._heap)
        del self._live[task_id]
        return task_id, priority

    def drain(self) -> list[tuple[str, Priority]]:
        """Pop every queued task in order and return them as a list."""
        return [self.pop() for _ in range(len(self._live))]

    def _insert(self, task_id: str, priority: Priority) -> None:
        sequence = self._counter
        self._counter += 1
        self._live[task_id] = (priority, sequence)
        heapq.heappush(self._heap, (priority, sequence, task_id))
        self._maybe_compact()

    def _is_stale(self, entry: _HeapEntry) -> bool:
        priority, sequence, task_id = entry
        return self._live.get(task_id) != (priority, sequence)

    def _drop_stale_top(self) -> None:
        while self._heap and self._is_stale(self._heap[0]):
            heapq.heappop(self._heap)

    def _maybe_compact(self) -> None:
        # Rebuild once superseded entries outnumber live ones to bound memory.
        if len(self._heap) > 2 * len(self._live) + 16:
            self._heap = [entry for entry in self._heap if not self._is_stale(entry)]
            heapq.heapify(self._heap)
