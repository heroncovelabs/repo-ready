"""Schedule a static task DAG under a concurrency limit (variant d28d-060).

Nothing is executed: :func:`schedule_dag` simulates the run on an integer clock
starting at 0.  Whenever a slot is free, the ready task with the highest
``priority`` starts first, ties broken by ascending ``task_id``.  All tasks
finishing at the same time are settled before any new task starts.

A task named in ``failed`` still runs for its ``duration`` and occupies a slot,
but every task depending on it, directly or transitively, is skipped.  A task
named in ``failed`` that is itself skipped never runs, so it is not reported as
a cause.  Unrelated tasks are unaffected.

The result depends only on the task definitions, never on input order.
Invalid input raises :class:`DagExecError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_RECORD_KEYS = ("task_id", "depends_on", "priority", "duration")


class DagExecError(ValueError):
    """Raised for malformed tasks, records, limits or dependency graphs."""


@dataclass(frozen=True)
class Task:
    """One node of the DAG.

    ``depends_on`` is stored as a sorted tuple.  ``duration`` is a positive
    integer number of clock ticks; ``priority`` is any integer, higher first.
    """

    task_id: str
    depends_on: tuple[str, ...] = ()
    priority: int = 0
    duration: int = 1

    def __post_init__(self) -> None:
        _check_id(self.task_id, "task_id")
        where = f"task {self.task_id!r}"
        depends_on = _id_set(self.depends_on, f"{where}: depends_on")
        if self.task_id in depends_on:
            raise DagExecError(f"{where}: must not depend on itself")
        object.__setattr__(self, "depends_on", depends_on)
        _check_int(self.priority, f"{where}: priority")
        _check_int(self.duration, f"{where}: duration", minimum=1)


@dataclass(frozen=True)
class TaskRun:
    """A task that was started, with its outcome."""

    task_id: str
    start: int
    finish: int
    succeeded: bool


@dataclass(frozen=True)
class SkippedTask:
    """A task never started; ``blocked_by`` lists the failed tasks causing it."""

    task_id: str
    blocked_by: tuple[str, ...]


@dataclass(frozen=True)
class Schedule:
    """Outcome of :func:`schedule_dag`.

    ``runs`` is in start order and ``skipped`` is sorted by ``task_id``.
    """

    runs: tuple[TaskRun, ...]
    skipped: tuple[SkippedTask, ...]
    makespan: int
    peak_concurrency: int


def parse_tasks(records: Iterable[Mapping[str, object]]) -> tuple[Task, ...]:
    """Build tasks from mappings such as decoded JSON objects.

    ``task_id`` is required; ``depends_on``, ``priority`` and ``duration`` are
    optional.  Any other key is an error.  The graph as a whole is validated by
    :func:`schedule_dag`.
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
        tasks.append(Task(**record))
    return tuple(tasks)


def schedule_dag(
    tasks: Iterable[Task],
    *,
    max_concurrency: int = 1,
    failed: Iterable[str] = (),
) -> Schedule:
    """Simulate running ``tasks`` with at most ``max_concurrency`` at once.

    Raises :class:`DagExecError` for non-:class:`Task` items, duplicate ids,
    unknown dependencies or ``failed`` ids, dependency cycles and a limit that
    is not a positive integer.
    """
    _check_int(max_concurrency, "max_concurrency", minimum=1)
    by_id: dict[str, Task] = {}
    for task in _items(tasks, "tasks"):
        if not isinstance(task, Task):
            raise DagExecError(f"expected Task, got {type(task).__name__}")
        if task.task_id in by_id:
            raise DagExecError(f"duplicate task id: {task.task_id!r}")
        by_id[task.task_id] = task

    dependents: dict[str, list[str]] = {task_id: [] for task_id in by_id}
    for task_id in sorted(by_id):
        for dependency in by_id[task_id].depends_on:
            if dependency not in by_id:
                raise DagExecError(f"task {task_id!r}: unknown dependency {dependency!r}")
            dependents[dependency].append(task_id)

    failing = set(_id_set(failed, "failed"))
    unknown = sorted(failing - set(by_id))
    if unknown:
        raise DagExecError(f"unknown failed task id(s): {', '.join(map(repr, unknown))}")

    order = _topological_order(by_id, dependents)

    waiting = {task_id: len(task.depends_on) for task_id, task in by_id.items()}
    ready = [(-task.priority, task.task_id) for task in by_id.values() if not task.depends_on]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    runs: list[TaskRun] = []
    now = 0
    peak = 0
    while ready or running:
        while ready and len(running) < max_concurrency:
            task_id = heapq.heappop(ready)[1]
            finish = now + by_id[task_id].duration
            heapq.heappush(running, (finish, task_id))
            runs.append(TaskRun(task_id, now, finish, task_id not in failing))
        peak = max(peak, len(running))
        now = running[0][0]
        while running and running[0][0] == now:
            task_id = heapq.heappop(running)[1]
            if task_id in failing:
                continue
            for child in dependents[task_id]:
                waiting[child] -= 1
                if not waiting[child]:
                    heapq.heappush(ready, (-by_id[child].priority, child))

    started = {run.task_id for run in runs}
    causes: dict[str, set[str]] = {}
    for task_id in order:
        if task_id in started:
            causes[task_id] = {task_id} & failing
        else:
            causes[task_id] = set().union(*(causes[dep] for dep in by_id[task_id].depends_on))
    skipped = tuple(
        SkippedTask(task_id, tuple(sorted(causes[task_id])))
        for task_id in sorted(set(by_id) - started)
    )
    return Schedule(tuple(runs), skipped, now, peak)


def _topological_order(
    by_id: Mapping[str, Task], dependents: Mapping[str, list[str]]
) -> list[str]:
    waiting = {task_id: len(task.depends_on) for task_id, task in by_id.items()}
    order = [task_id for task_id, count in waiting.items() if not count]
    for task_id in order:  # grows while iterating
        for child in dependents[task_id]:
            waiting[child] -= 1
            if not waiting[child]:
                order.append(child)
    if len(order) != len(by_id):
        stuck = ", ".join(map(repr, sorted(set(by_id) - set(order))))
        raise DagExecError(f"dependency cycle blocks task(s): {stuck}")
    return order


def _items(value: object, name: str) -> tuple:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise DagExecError(f"{name} must be a collection")
    return tuple(value)


def _id_set(value: object, name: str) -> tuple[str, ...]:
    items = _items(value, name)
    for item in items:
        _check_id(item, f"{name} entry")
    if len(set(items)) != len(items):
        raise DagExecError(f"{name} contains duplicate ids")
    return tuple(sorted(items))


def _check_id(value: object, name: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DagExecError(f"{name} must be a non-empty string without surrounding whitespace")


def _check_int(value: object, name: str, minimum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DagExecError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise DagExecError(f"{name} must be at least {minimum}")
