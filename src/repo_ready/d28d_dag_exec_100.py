"""Deterministic scheduler for a static task DAG (variant d28d-100).

A :class:`Task` names a unit of work, the tasks it depends on, how many time
units it takes and its dispatch priority.  :func:`schedule` simulates running
the whole graph with at most ``max_concurrency`` tasks in flight and returns a
:class:`Schedule` describing when every task started and finished.

Simulation rules:

* Time starts at ``0`` and advances in whole units; a task started at ``t``
  with duration ``d`` finishes at ``t + d``.
* A task becomes ready once every dependency has *succeeded*.  Whenever slots
  are free, ready tasks are dispatched by highest ``priority`` first, then by
  ``task_id``, so the result never depends on input order.
* Tasks listed in ``failures`` fail when they finish.  Every transitive
  dependent of a failed task is never started and is reported as
  ``skipped``, with ``blocked_by`` naming the failed ancestors responsible.

Malformed tasks, unknown or duplicate ids, self-dependencies and cycles raise
:class:`DagExecError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

_RECORD_KEYS = frozenset({"id", "deps", "duration", "priority"})


class DagExecError(ValueError):
    """Raised for malformed tasks, invalid graphs or invalid options."""


class TaskStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_id(value: object, what: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DagExecError(f"{what} must be a non-empty string without surrounding whitespace, got {value!r}")
    return value


@dataclass(frozen=True)
class Task:
    """A unit of work in the DAG.

    ``deps`` is normalized to a sorted tuple; ``duration`` must be a positive
    integer and ``priority`` any integer (higher is dispatched first).
    """

    task_id: str
    deps: tuple[str, ...] = ()
    duration: int = 1
    priority: int = 0

    def __post_init__(self) -> None:
        _check_id(self.task_id, "task_id")
        if isinstance(self.deps, (str, bytes)) or not isinstance(self.deps, Iterable):
            raise DagExecError(f"deps of {self.task_id!r} must be an iterable of task ids")
        deps = tuple(_check_id(dep, f"dependency of {self.task_id!r}") for dep in self.deps)
        if len(set(deps)) != len(deps):
            raise DagExecError(f"task {self.task_id!r} lists a dependency more than once")
        if self.task_id in deps:
            raise DagExecError(f"task {self.task_id!r} depends on itself")
        object.__setattr__(self, "deps", tuple(sorted(deps)))
        if not _is_int(self.duration) or self.duration < 1:
            raise DagExecError(f"duration of {self.task_id!r} must be a positive integer, got {self.duration!r}")
        if not _is_int(self.priority):
            raise DagExecError(f"priority of {self.task_id!r} must be an integer, got {self.priority!r}")


@dataclass(frozen=True)
class TaskRun:
    """The outcome of one task; ``start``/``end`` are ``None`` when skipped."""

    task_id: str
    status: TaskStatus
    start: int | None = None
    end: int | None = None
    blocked_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class Schedule:
    """Simulation result.

    ``runs`` lists started tasks in dispatch order, followed by skipped tasks
    sorted by id.
    """

    runs: tuple[TaskRun, ...]
    makespan: int
    peak_concurrency: int

    @property
    def start_order(self) -> tuple[str, ...]:
        return tuple(run.task_id for run in self.runs if run.start is not None)

    def ids_with(self, status: TaskStatus) -> tuple[str, ...]:
        """Return the sorted ids of tasks that ended with ``status``."""
        return tuple(sorted(run.task_id for run in self.runs if run.status is status))

    def run(self, task_id: str) -> TaskRun:
        for run in self.runs:
            if run.task_id == task_id:
                return run
        raise KeyError(task_id)


def tasks_from_records(records: Iterable[Mapping[str, object]]) -> tuple[Task, ...]:
    """Build tasks from mappings with ``id`` and optional ``deps``/``duration``/``priority``."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DagExecError("records must be an iterable of mappings")
    tasks = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DagExecError(f"record {index} must be a mapping, got {type(record).__name__}")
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
    _check_acyclic(by_id)
    return by_id


def _check_acyclic(by_id: Mapping[str, Task]) -> None:
    remaining = {task_id: len(task.deps) for task_id, task in by_id.items()}
    dependents = _dependents(by_id)
    frontier = [task_id for task_id, count in remaining.items() if count == 0]
    while frontier:
        task_id = frontier.pop()
        del remaining[task_id]
        for child in dependents[task_id]:
            remaining[child] -= 1
            if remaining[child] == 0:
                frontier.append(child)
    if remaining:
        raise DagExecError(f"dependency cycle among tasks: {', '.join(sorted(remaining))}")


def _dependents(by_id: Mapping[str, Task]) -> dict[str, list[str]]:
    dependents: dict[str, list[str]] = {task_id: [] for task_id in by_id}
    for task in by_id.values():
        for dep in task.deps:
            dependents[dep].append(task.task_id)
    return dependents


def schedule(tasks: Iterable[Task], *, max_concurrency: int, failures: Iterable[str] = ()) -> Schedule:
    """Simulate running ``tasks`` with at most ``max_concurrency`` in flight."""
    if not _is_int(max_concurrency) or max_concurrency < 1:
        raise DagExecError(f"max_concurrency must be a positive integer, got {max_concurrency!r}")
    by_id = _index_tasks(tasks)
    if isinstance(failures, (str, bytes)) or not isinstance(failures, Iterable):
        raise DagExecError("failures must be an iterable of task ids")
    failed_ids = frozenset(failures)
    unknown = sorted(str(task_id) for task_id in failed_ids if task_id not in by_id)
    if unknown:
        raise DagExecError(f"failures name unknown tasks: {', '.join(unknown)}")

    dependents = _dependents(by_id)
    waiting = {task_id: len(task.deps) for task_id, task in by_id.items()}
    ready = [(-task.priority, task.task_id) for task in by_id.values() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    started: dict[str, int] = {}
    finished: dict[str, TaskRun] = {}
    time = peak = 0

    while ready or running:
        while ready and len(running) < max_concurrency:
            _, task_id = heapq.heappop(ready)
            started[task_id] = time
            heapq.heappush(running, (time + by_id[task_id].duration, task_id))
        peak = max(peak, len(running))
        time = running[0][0]
        while running and running[0][0] == time:
            _, task_id = heapq.heappop(running)
            status = TaskStatus.FAILED if task_id in failed_ids else TaskStatus.SUCCEEDED
            finished[task_id] = TaskRun(task_id, status, started[task_id], time)
            if status is TaskStatus.SUCCEEDED:
                for child in dependents[task_id]:
                    waiting[child] -= 1
                    if waiting[child] == 0:
                        heapq.heappush(ready, (-by_id[child].priority, child))

    runs = sorted(finished.values(), key=lambda run: (run.start, -by_id[run.task_id].priority, run.task_id))
    blocked: dict[str, frozenset[str]] = {}

    def blockers(task_id: str) -> frozenset[str]:
        if task_id in finished:
            return frozenset({task_id}) if finished[task_id].status is TaskStatus.FAILED else frozenset()
        if task_id not in blocked:
            blocked[task_id] = frozenset().union(*(blockers(dep) for dep in by_id[task_id].deps))
        return blocked[task_id]

    for task_id in sorted(set(by_id) - set(finished)):
        runs.append(TaskRun(task_id, TaskStatus.SKIPPED, blocked_by=tuple(sorted(blockers(task_id)))))
    return Schedule(runs=tuple(runs), makespan=time, peak_concurrency=peak)
