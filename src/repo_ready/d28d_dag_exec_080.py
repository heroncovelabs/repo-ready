"""Deterministic scheduler for a static task DAG (variant d28d-080).

A :class:`Task` names a unit of work, the tasks it depends on, an integer
``duration`` in abstract ticks and a ``priority``.  :func:`schedule` simulates
running the whole graph with at most ``max_concurrency`` tasks in flight and
returns a :class:`Schedule` describing when every task started and finished.

Ordering is fully deterministic: whenever slots are free, ready tasks start in
order of descending ``priority`` and then ascending ``task_id``.  Tasks listed
in ``failures`` fail when they finish; every task that depends on a failed
task, directly or transitively, is skipped and never started, while
independent branches keep running.

:func:`tasks_from_records` builds tasks from plain mappings such as parsed
JSON, rejecting malformed records with :class:`DagExecError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

_RECORD_KEYS = frozenset({"id", "deps", "duration", "priority"})


class DagExecError(ValueError):
    """Raised for malformed tasks, graphs or scheduling options."""


class TaskStatus(StrEnum):
    """Final outcome of a task in a :class:`Schedule`."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_id(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DagExecError(f"{what} must be a non-empty string, got {value!r}")
    if value != value.strip():
        raise DagExecError(f"{what} must not have surrounding whitespace: {value!r}")
    return value


@dataclass(frozen=True)
class Task:
    """A unit of work in the DAG.

    ``deps`` is normalized to a sorted, de-duplicated tuple.  ``duration`` is a
    non-negative number of ticks; zero-duration tasks finish as soon as they
    start but still occupy a slot at that instant.
    """

    task_id: str
    deps: tuple[str, ...] = ()
    duration: int = 1
    priority: int = 0

    def __post_init__(self) -> None:
        _check_id(self.task_id, "task_id")
        if isinstance(self.deps, str) or not isinstance(self.deps, Iterable):
            raise DagExecError(f"deps of {self.task_id!r} must be a sequence of task ids")
        deps = tuple(_check_id(dep, f"dependency of {self.task_id!r}") for dep in self.deps)
        if self.task_id in deps:
            raise DagExecError(f"task {self.task_id!r} depends on itself")
        object.__setattr__(self, "deps", tuple(sorted(set(deps))))
        if not _is_int(self.duration) or self.duration < 0:
            raise DagExecError(f"duration of {self.task_id!r} must be a non-negative int, got {self.duration!r}")
        if not _is_int(self.priority):
            raise DagExecError(f"priority of {self.task_id!r} must be an int, got {self.priority!r}")


@dataclass(frozen=True)
class TaskResult:
    """Outcome of one task.

    ``start`` and ``end`` are ``None`` for skipped tasks; ``blocked_by`` lists
    the direct dependencies that did not succeed (empty unless skipped).
    """

    task_id: str
    status: TaskStatus
    start: int | None = None
    end: int | None = None
    blocked_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class Schedule:
    """Result of :func:`schedule`.

    ``results`` lists started tasks in start order followed by skipped tasks
    sorted by id.  ``makespan`` is the time the last started task finished.
    """

    results: tuple[TaskResult, ...]
    makespan: int

    @property
    def start_order(self) -> tuple[str, ...]:
        return tuple(r.task_id for r in self.results if r.status is not TaskStatus.SKIPPED)

    def ids_with(self, status: TaskStatus) -> tuple[str, ...]:
        return tuple(r.task_id for r in self.results if r.status is status)

    def result_for(self, task_id: str) -> TaskResult:
        for result in self.results:
            if result.task_id == task_id:
                return result
        raise KeyError(task_id)


def _index_tasks(tasks: Sequence[Task]) -> dict[str, Task]:
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise DagExecError("tasks must be a sequence of Task objects")
    by_id: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise DagExecError(f"expected Task, got {type(task).__name__}")
        if task.task_id in by_id:
            raise DagExecError(f"duplicate task id {task.task_id!r}")
        by_id[task.task_id] = task
    for task in by_id.values():
        missing = [dep for dep in task.deps if dep not in by_id]
        if missing:
            raise DagExecError(f"task {task.task_id!r} depends on unknown task(s): {', '.join(missing)}")
    return by_id


def _check_acyclic(by_id: Mapping[str, Task], dependents: Mapping[str, list[str]]) -> None:
    pending = {task_id: len(task.deps) for task_id, task in by_id.items()}
    queue = [task_id for task_id, count in pending.items() if count == 0]
    while queue:
        for child in dependents[queue.pop()]:
            pending[child] -= 1
            if pending[child] == 0:
                queue.append(child)
    cyclic = sorted(task_id for task_id, count in pending.items() if count > 0)
    if cyclic:
        raise DagExecError(f"dependency cycle among tasks: {', '.join(cyclic)}")


def schedule(
    tasks: Sequence[Task],
    *,
    max_concurrency: int,
    failures: Iterable[str] = (),
) -> Schedule:
    """Simulate running ``tasks`` with at most ``max_concurrency`` in flight.

    Raises :class:`DagExecError` for duplicate or unknown ids, cycles, a
    ``max_concurrency`` below 1, or ``failures`` naming unknown tasks.
    """
    if not _is_int(max_concurrency) or max_concurrency < 1:
        raise DagExecError(f"max_concurrency must be an int >= 1, got {max_concurrency!r}")
    by_id = _index_tasks(tasks)
    if isinstance(failures, str) or not isinstance(failures, Iterable):
        raise DagExecError("failures must be an iterable of task ids")
    failed = frozenset(failures)
    unknown = sorted(str(task_id) for task_id in failed if task_id not in by_id)
    if unknown:
        raise DagExecError(f"failures name unknown task(s): {', '.join(unknown)}")

    dependents: dict[str, list[str]] = {task_id: [] for task_id in by_id}
    for task in by_id.values():
        for dep in task.deps:
            dependents[dep].append(task.task_id)
    _check_acyclic(by_id, dependents)

    waiting = {task_id: len(task.deps) for task_id, task in by_id.items()}
    ready = [(-task.priority, task_id) for task_id, task in by_id.items() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    results: dict[str, TaskResult] = {}
    now = 0

    while ready or running:
        while ready and len(running) < max_concurrency:
            _, task_id = heapq.heappop(ready)
            end = now + by_id[task_id].duration
            status = TaskStatus.FAILED if task_id in failed else TaskStatus.SUCCEEDED
            results[task_id] = TaskResult(task_id, status, now, end)
            heapq.heappush(running, (end, task_id))
        now = running[0][0]
        while running and running[0][0] == now:
            _, task_id = heapq.heappop(running)
            if results[task_id].status is TaskStatus.FAILED:
                continue
            for child in dependents[task_id]:
                waiting[child] -= 1
                if waiting[child] == 0:
                    heapq.heappush(ready, (-by_id[child].priority, child))

    makespan = max((r.end for r in results.values() if r.end is not None), default=0)
    ordered = list(results.values())
    for task_id in sorted(set(by_id) - set(results)):
        blocked = tuple(dep for dep in by_id[task_id].deps if dep not in results or dep in failed)
        ordered.append(TaskResult(task_id, TaskStatus.SKIPPED, blocked_by=blocked))
    return Schedule(tuple(ordered), makespan)


def tasks_from_records(records: Sequence[Mapping[str, object]]) -> list[Task]:
    """Build tasks from mappings with keys ``id``, ``deps``, ``duration``, ``priority``.

    Only ``id`` is required.  Unknown keys and wrongly typed values raise
    :class:`DagExecError` naming the offending record index.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise DagExecError("records must be a sequence of mappings")
    tasks: list[Task] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DagExecError(f"record {index} must be a mapping, got {type(record).__name__}")
        extra = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if extra:
            raise DagExecError(f"record {index} has unknown key(s): {', '.join(extra)}")
        if "id" not in record:
            raise DagExecError(f"record {index} is missing 'id'")
        deps = record.get("deps", ())
        if not isinstance(deps, (list, tuple)):
            raise DagExecError(f"record {index} 'deps' must be a list of task ids")
        try:
            tasks.append(
                Task(
                    task_id=record["id"],  # type: ignore[arg-type]
                    deps=tuple(deps),
                    duration=record.get("duration", 1),  # type: ignore[arg-type]
                    priority=record.get("priority", 0),  # type: ignore[arg-type]
                )
            )
        except DagExecError as exc:
            raise DagExecError(f"record {index}: {exc}") from None
    return tasks
