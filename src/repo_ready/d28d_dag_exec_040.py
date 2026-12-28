"""Deterministic scheduler for a static task DAG (variant d28d-040).

A :class:`Task` names a unit of work, the tasks it depends on, an integer
``duration`` and a ``priority``.  :func:`schedule` simulates running the DAG on
a discrete clock with at most ``max_concurrency`` tasks in flight:

* A task becomes ready once every dependency has succeeded.  Whenever a slot
  is free, ready tasks start in *ready order*: higher ``priority`` first, then
  ascending ``task_id``.  Equal inputs always give equal schedules.
* Task ids listed in ``failures`` fail when they finish.  Every transitive
  dependent of a failed task is skipped and never starts; its
  ``blocked_by`` names the failed ancestors responsible.

:func:`parse_tasks` builds tasks from plain mapping records (for example
decoded JSON), rejecting malformed records with :class:`DagExecError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

_RECORD_KEYS = frozenset({"id", "deps", "duration", "priority"})


class DagExecError(ValueError):
    """Raised for malformed tasks, records, graphs or scheduler options."""


class TaskStatus(str, Enum):
    """Final state of a task after scheduling."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Task:
    """A node of the DAG.

    ``deps`` is normalized to a tuple; ``duration`` must be a positive integer
    and ``priority`` any integer.  Invalid values raise :class:`DagExecError`.
    """

    task_id: str
    deps: tuple[str, ...] = ()
    duration: int = 1
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise DagExecError("task_id must be a non-empty string")
        if isinstance(self.deps, (str, bytes)) or not isinstance(self.deps, Iterable):
            raise DagExecError(f"task {self.task_id!r}: deps must be an iterable of task ids")
        deps = tuple(self.deps)
        for dep in deps:
            if not isinstance(dep, str) or not dep.strip():
                raise DagExecError(f"task {self.task_id!r}: dependency ids must be non-empty strings")
        if len(set(deps)) != len(deps):
            raise DagExecError(f"task {self.task_id!r}: duplicate dependency")
        if self.task_id in deps:
            raise DagExecError(f"task {self.task_id!r} depends on itself")
        if not _is_int(self.duration) or self.duration < 1:
            raise DagExecError(f"task {self.task_id!r}: duration must be a positive integer")
        if not _is_int(self.priority):
            raise DagExecError(f"task {self.task_id!r}: priority must be an integer")
        object.__setattr__(self, "deps", deps)


@dataclass(frozen=True)
class TaskOutcome:
    """What happened to one task.

    ``start`` and ``end`` are ``None`` for skipped tasks; ``blocked_by`` lists
    the failed ancestors (sorted) that caused a skip and is empty otherwise.
    """

    task_id: str
    status: TaskStatus
    start: int | None = None
    end: int | None = None
    blocked_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScheduleResult:
    """Outcome of :func:`schedule`.

    ``outcomes`` lists started tasks in the order they started, followed by
    skipped tasks sorted by id.  ``makespan`` is the time the last task ended.
    """

    outcomes: tuple[TaskOutcome, ...]
    makespan: int

    @property
    def start_order(self) -> tuple[str, ...]:
        return tuple(o.task_id for o in self.outcomes if o.start is not None)

    def ids_with(self, status: TaskStatus) -> tuple[str, ...]:
        """Return the ids of tasks that ended in ``status``, in outcome order."""
        return tuple(o.task_id for o in self.outcomes if o.status is status)


def parse_tasks(records: Iterable[Mapping[str, object]]) -> tuple[Task, ...]:
    """Build tasks from mappings with keys ``id``, ``deps``, ``duration``, ``priority``.

    Only ``id`` is required.  Unknown keys and non-mapping records raise
    :class:`DagExecError`.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DagExecError("records must be an iterable of mappings")
    tasks = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DagExecError(f"record {index} is not a mapping")
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise DagExecError(f"record {index} has unknown keys: {', '.join(unknown)}")
        if "id" not in record:
            raise DagExecError(f"record {index} is missing 'id'")
        tasks.append(
            Task(
                task_id=record["id"],  # type: ignore[arg-type]
                deps=record.get("deps", ()),  # type: ignore[arg-type]
                duration=record.get("duration", 1),  # type: ignore[arg-type]
                priority=record.get("priority", 0),  # type: ignore[arg-type]
            )
        )
    return tuple(tasks)


def _index_tasks(tasks: Iterable[Task]) -> dict[str, Task]:
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Iterable):
        raise DagExecError("tasks must be an iterable of Task")
    by_id: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise DagExecError(f"expected Task, got {type(task).__name__}")
        if task.task_id in by_id:
            raise DagExecError(f"duplicate task id {task.task_id!r}")
        by_id[task.task_id] = task
    for task in by_id.values():
        for dep in task.deps:
            if dep not in by_id:
                raise DagExecError(f"task {task.task_id!r} depends on unknown task {dep!r}")
    return by_id


def _check_acyclic(by_id: dict[str, Task], dependents: dict[str, list[str]]) -> None:
    remaining = {task_id: len(task.deps) for task_id, task in by_id.items()}
    queue = [task_id for task_id, count in remaining.items() if count == 0]
    while queue:
        for child in dependents[queue.pop()]:
            remaining[child] -= 1
            if remaining[child] == 0:
                queue.append(child)
    cyclic = sorted(task_id for task_id, count in remaining.items() if count > 0)
    if cyclic:
        raise DagExecError(f"dependency cycle among: {', '.join(cyclic)}")


def _descendants(task_id: str, dependents: dict[str, list[str]]) -> set[str]:
    seen: set[str] = set()
    stack = list(dependents[task_id])
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(dependents[current])
    return seen


def schedule(
    tasks: Iterable[Task],
    max_concurrency: int,
    failures: Iterable[str] = (),
) -> ScheduleResult:
    """Simulate running ``tasks`` with at most ``max_concurrency`` in flight.

    Raises :class:`DagExecError` for duplicate ids, unknown dependencies,
    cycles, a non-positive or non-integer ``max_concurrency``, or ``failures``
    naming unknown tasks.
    """
    if not _is_int(max_concurrency) or max_concurrency < 1:
        raise DagExecError("max_concurrency must be a positive integer")
    by_id = _index_tasks(tasks)
    if isinstance(failures, (str, bytes)) or not isinstance(failures, Iterable):
        raise DagExecError("failures must be an iterable of task ids")
    requested = tuple(failures)
    unknown = sorted(repr(task_id) for task_id in requested if not isinstance(task_id, str) or task_id not in by_id)
    if unknown:
        raise DagExecError(f"failures name unknown tasks: {', '.join(unknown)}")
    failing = frozenset(requested)

    dependents: dict[str, list[str]] = {task_id: [] for task_id in by_id}
    for task in by_id.values():
        for dep in task.deps:
            dependents[dep].append(task.task_id)
    _check_acyclic(by_id, dependents)

    waiting = {task_id: len(task.deps) for task_id, task in by_id.items()}
    ready = [(-task.priority, task.task_id) for task in by_id.values() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    started: list[TaskOutcome] = []
    blocked_by: dict[str, set[str]] = {}
    now = 0

    while ready or running:
        while ready and len(running) < max_concurrency:
            _, task_id = heapq.heappop(ready)
            end = now + by_id[task_id].duration
            heapq.heappush(running, (end, task_id))
            status = TaskStatus.FAILED if task_id in failing else TaskStatus.SUCCEEDED
            started.append(TaskOutcome(task_id, status, start=now, end=end))
        now = running[0][0]
        while running and running[0][0] == now:
            _, task_id = heapq.heappop(running)
            if task_id in failing:
                for blocked in _descendants(task_id, dependents):
                    blocked_by.setdefault(blocked, set()).add(task_id)
                continue
            for child in dependents[task_id]:
                waiting[child] -= 1
                if waiting[child] == 0:
                    heapq.heappush(ready, (-by_id[child].priority, child))

    skipped = tuple(
        TaskOutcome(task_id, TaskStatus.SKIPPED, blocked_by=tuple(sorted(blocked_by[task_id])))
        for task_id in sorted(blocked_by)
    )
    return ScheduleResult(outcomes=tuple(started) + skipped, makespan=now)
