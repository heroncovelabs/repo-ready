"""Schedule a static task DAG under a concurrency limit (variant d28d-020).

Nothing is executed: :func:`schedule_dag` simulates the run on an integer clock
starting at 0.  Whenever a slot is free, the ready task with the highest
``priority`` starts first, ties broken by ``task_id``.  All tasks finishing at
the same tick are completed before new ones start.

Tasks named in ``failed`` run for their full ``duration`` and then fail.  Every
task depending on them, directly or transitively, is skipped and never takes a
slot; this also applies to a skipped task that is itself named in ``failed``.
Independent branches keep running.  The result depends only on the task values,
never on the order of tasks, dependencies or failures.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

_RECORD_KEYS = frozenset({"task_id", "deps", "priority", "duration"})


class DagExecError(ValueError):
    """Raised for malformed tasks, graphs or scheduling arguments."""


class TaskStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class DagTask:
    """One node of the DAG.

    ``deps`` is a list or tuple of task ids, stored as a sorted tuple.
    ``duration`` is a positive number of ticks.  Invalid values raise
    :class:`DagExecError`.
    """

    task_id: str
    deps: tuple[str, ...] = ()
    priority: int = 0
    duration: int = 1

    def __post_init__(self) -> None:
        _check_id(self.task_id, "task_id")
        where = f"task {self.task_id!r}"
        if not isinstance(self.deps, (list, tuple)):
            raise DagExecError(f"{where}: deps must be a list or tuple of task ids")
        for dep in self.deps:
            _check_id(dep, f"{where}: dependency")
        if len(set(self.deps)) != len(self.deps):
            raise DagExecError(f"{where}: duplicate dependency")
        if self.task_id in self.deps:
            raise DagExecError(f"{where}: depends on itself")
        if not _is_int(self.priority):
            raise DagExecError(f"{where}: priority must be an integer")
        if not _is_int(self.duration) or self.duration < 1:
            raise DagExecError(f"{where}: duration must be a positive integer")
        object.__setattr__(self, "deps", tuple(sorted(self.deps)))


@dataclass(frozen=True)
class TaskResult:
    """Outcome of one task.

    A skipped task has no ``start`` or ``finish``; ``blocked_by`` lists its
    direct dependencies that failed or were skipped.
    """

    task_id: str
    status: TaskStatus
    start: int | None = None
    finish: int | None = None
    blocked_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class DagSchedule:
    """A simulated run.

    ``results`` is sorted by ``task_id``, ``start_order`` lists the tasks that
    ran in the order they started, and ``makespan`` is the last finish tick.
    """

    results: tuple[TaskResult, ...]
    start_order: tuple[str, ...]
    makespan: int

    @property
    def ok(self) -> bool:
        """True when every task succeeded (also for an empty DAG)."""
        return all(result.status is TaskStatus.SUCCEEDED for result in self.results)


def parse_tasks(records: Iterable[Mapping[str, object]]) -> tuple[DagTask, ...]:
    """Build tasks from mappings keyed like the :class:`DagTask` fields.

    ``task_id`` is required.  Unknown keys and non-mapping records raise
    :class:`DagExecError`.  Graph rules are checked by :func:`schedule_dag`.
    """
    tasks = []
    for index, record in enumerate(_items(records, "records")):
        if not isinstance(record, Mapping):
            raise DagExecError(f"record {index}: expected a mapping")
        unknown = sorted(repr(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise DagExecError(f"record {index}: unknown key(s): {', '.join(unknown)}")
        if "task_id" not in record:
            raise DagExecError(f"record {index}: missing task_id")
        tasks.append(DagTask(**record))
    return tuple(tasks)


def schedule_dag(
    tasks: Iterable[DagTask],
    max_concurrency: int,
    failed: Iterable[str] = (),
) -> DagSchedule:
    """Simulate ``tasks`` with at most ``max_concurrency`` running at once.

    Raises :class:`DagExecError` for a limit below 1, non-:class:`DagTask`
    items, duplicate ids, unknown dependencies, cycles, or ``failed`` entries
    that are unknown or repeated.
    """
    if not _is_int(max_concurrency) or max_concurrency < 1:
        raise DagExecError("max_concurrency must be a positive integer")
    by_id = _index(tasks)

    failures: set[str] = set()
    for task_id in _items(failed, "failed"):
        _check_id(task_id, "failed entry")
        if task_id not in by_id:
            raise DagExecError(f"failed names an unknown task: {task_id!r}")
        if task_id in failures:
            raise DagExecError(f"failed names a task twice: {task_id!r}")
        failures.add(task_id)

    dependents: dict[str, list[str]] = {task_id: [] for task_id in by_id}
    for task in by_id.values():
        for dep in task.deps:
            dependents[dep].append(task.task_id)
    waiting = {task_id: len(task.deps) for task_id, task in by_id.items()}
    _check_acyclic(by_id, dependents, waiting)

    ready = [(-task.priority, task.task_id) for task in by_id.values() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    results: dict[str, TaskResult] = {}
    start_order: list[str] = []
    now = 0

    while ready or running:
        while ready and len(running) < max_concurrency:
            task_id = heapq.heappop(ready)[1]
            start_order.append(task_id)
            heapq.heappush(running, (now + by_id[task_id].duration, task_id))

        now = running[0][0]
        resolved = []
        while running and running[0][0] == now:
            task_id = heapq.heappop(running)[1]
            status = TaskStatus.FAILED if task_id in failures else TaskStatus.SUCCEEDED
            start = now - by_id[task_id].duration
            results[task_id] = TaskResult(task_id, status, start, now)
            resolved.append(task_id)

        while resolved:
            for child in dependents[resolved.pop()]:
                waiting[child] -= 1
                if waiting[child]:
                    continue
                blocked_by = tuple(
                    dep
                    for dep in by_id[child].deps
                    if results[dep].status is not TaskStatus.SUCCEEDED
                )
                if blocked_by:
                    results[child] = TaskResult(
                        child, TaskStatus.SKIPPED, blocked_by=blocked_by
                    )
                    resolved.append(child)
                else:
                    heapq.heappush(ready, (-by_id[child].priority, child))

    return DagSchedule(
        results=tuple(results[task_id] for task_id in sorted(results)),
        start_order=tuple(start_order),
        makespan=now,
    )


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_id(value: object, what: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DagExecError(
            f"{what} must be a non-empty string without surrounding whitespace"
        )


def _items(value: object, name: str) -> tuple:
    # Strings and mappings are iterable, but never a valid collection here.
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise DagExecError(f"{name} must be a collection")
    return tuple(value)


def _index(tasks: Iterable[DagTask]) -> dict[str, DagTask]:
    by_id: dict[str, DagTask] = {}
    for task in _items(tasks, "tasks"):
        if not isinstance(task, DagTask):
            raise DagExecError(f"expected DagTask, got {type(task).__name__}")
        if task.task_id in by_id:
            raise DagExecError(f"duplicate task id: {task.task_id!r}")
        by_id[task.task_id] = task
    for task_id in sorted(by_id):
        for dep in by_id[task_id].deps:
            if dep not in by_id:
                raise DagExecError(f"task {task_id!r}: unknown dependency {dep!r}")
    return by_id


def _check_acyclic(
    by_id: dict[str, DagTask],
    dependents: dict[str, list[str]],
    waiting: dict[str, int],
) -> None:
    remaining = dict(waiting)
    stack = [task_id for task_id, count in remaining.items() if not count]
    while stack:
        for child in dependents[stack.pop()]:
            remaining[child] -= 1
            if not remaining[child]:
                stack.append(child)

    stuck = {task_id for task_id, count in remaining.items() if count}
    if not stuck:
        return
    # Every stuck task has a stuck dependency, so this walk must close a loop.
    path: dict[str, int] = {}
    task_id = min(stuck)
    while task_id not in path:
        path[task_id] = len(path)
        task_id = next(dep for dep in by_id[task_id].deps if dep in stuck)
    cycle = list(path)[path[task_id] :] + [task_id]
    raise DagExecError(f"dependency cycle: {' -> '.join(map(repr, cycle))}")
