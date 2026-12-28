"""Deterministic scheduler for a static task DAG (variant d28d-120).

Tasks run in discrete time ticks with at most ``max_concurrency`` tasks in
flight.  Whenever slots are free, ready tasks start in a fixed order: higher
``priority`` first, then ascending ``task_id``.  A task listed in
``failures`` still occupies its slot for its full ``duration`` but ends as
``failed``; every task depending on it, directly or transitively, is never
started and is reported as ``skipped``.

The simulation is pure and stdlib-only, so identical inputs always produce
identical schedules.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"

_RECORD_KEYS = frozenset({"id", "duration", "deps", "priority"})


class DagExecError(ValueError):
    """Raised when tasks, records or scheduling options are invalid."""


@dataclass(frozen=True)
class Task:
    """A unit of work taking ``duration`` ticks once all ``deps`` succeed."""

    task_id: str
    duration: int = 1
    deps: tuple[str, ...] = ()
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise DagExecError("task_id must be a non-empty string")
        if not _is_int(self.duration) or self.duration < 1:
            raise DagExecError(f"task {self.task_id!r}: duration must be an integer >= 1")
        if not _is_int(self.priority):
            raise DagExecError(f"task {self.task_id!r}: priority must be an integer")
        if not isinstance(self.deps, tuple):
            raise DagExecError(f"task {self.task_id!r}: deps must be a tuple")
        for dep in self.deps:
            if not isinstance(dep, str) or not dep.strip():
                raise DagExecError(f"task {self.task_id!r}: deps must be non-empty strings")
        if len(set(self.deps)) != len(self.deps):
            raise DagExecError(f"task {self.task_id!r}: duplicate dependency")
        if self.task_id in self.deps:
            raise DagExecError(f"task {self.task_id!r}: depends on itself")


@dataclass(frozen=True)
class TaskResult:
    """Outcome of one task; ``start``/``end`` are ``None`` when skipped."""

    task_id: str
    status: str
    start: int | None
    end: int | None
    blocked_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class Schedule:
    """Results in start order (skipped tasks last, by ``task_id``)."""

    results: tuple[TaskResult, ...]
    makespan: int
    max_concurrency: int

    def by_id(self) -> dict[str, TaskResult]:
        return {result.task_id: result for result in self.results}

    def ids_with_status(self, status: str) -> tuple[str, ...]:
        return tuple(r.task_id for r in self.results if r.status == status)

    @property
    def succeeded(self) -> bool:
        return all(r.status == STATUS_SUCCEEDED for r in self.results)


def parse_tasks(records: Iterable[Mapping[str, object]]) -> tuple[Task, ...]:
    """Build tasks from mappings with ``id`` and optional ``duration``,
    ``deps`` (list of ids) and ``priority`` keys; unknown keys are rejected."""
    if isinstance(records, (str, bytes, Mapping)):
        raise DagExecError("records must be an iterable of mappings")
    tasks = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DagExecError(f"record {index}: must be a mapping")
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise DagExecError(f"record {index}: unknown keys {unknown}")
        if "id" not in record:
            raise DagExecError(f"record {index}: missing 'id'")
        deps = record.get("deps", ())
        if not isinstance(deps, (list, tuple)):
            raise DagExecError(f"record {index}: deps must be a list")
        tasks.append(
            Task(
                task_id=record["id"],  # type: ignore[arg-type]
                duration=record.get("duration", 1),  # type: ignore[arg-type]
                deps=tuple(deps),
                priority=record.get("priority", 0),  # type: ignore[arg-type]
            )
        )
    return tuple(tasks)


def validate_dag(tasks: Iterable[Task]) -> dict[str, Task]:
    """Return tasks keyed by id after checking ids, dependencies and acyclicity."""
    graph: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise DagExecError("tasks must be Task instances")
        if task.task_id in graph:
            raise DagExecError(f"duplicate task_id {task.task_id!r}")
        graph[task.task_id] = task
    for task in graph.values():
        missing = sorted(dep for dep in task.deps if dep not in graph)
        if missing:
            raise DagExecError(f"task {task.task_id!r}: unknown dependencies {missing}")
    order = topological_order(graph.values())
    if len(order) != len(graph):
        cyclic = sorted(set(graph) - set(order))
        raise DagExecError(f"dependency cycle among {cyclic}")
    return graph


def topological_order(tasks: Iterable[Task]) -> tuple[str, ...]:
    """Kahn's algorithm with smallest-id-first tie breaking.

    Tasks on a cycle (or depending on one) are omitted from the result.
    """
    graph = {task.task_id: task for task in tasks}
    pending = {tid: sum(dep in graph for dep in task.deps) for tid, task in graph.items()}
    dependents = _dependents(graph)
    heap = [tid for tid, count in pending.items() if count == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        tid = heapq.heappop(heap)
        order.append(tid)
        for child in dependents[tid]:
            pending[child] -= 1
            if pending[child] == 0:
                heapq.heappush(heap, child)
    return tuple(order)


def schedule(
    tasks: Iterable[Task],
    max_concurrency: int,
    failures: Iterable[str] = (),
) -> Schedule:
    """Simulate running ``tasks`` with at most ``max_concurrency`` in flight."""
    if not _is_int(max_concurrency) or max_concurrency < 1:
        raise DagExecError("max_concurrency must be an integer >= 1")
    graph = validate_dag(tasks)
    if isinstance(failures, str):
        raise DagExecError("failures must be an iterable of task ids")
    failed = frozenset(failures)
    unknown = sorted(str(tid) for tid in failed if tid not in graph)
    if unknown:
        raise DagExecError(f"failures name unknown tasks {unknown}")

    dependents = _dependents(graph)
    pending = {tid: len(task.deps) for tid, task in graph.items()}
    ready = [_ready_key(task) for task in graph.values() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    starts: dict[str, int] = {}
    results: dict[str, TaskResult] = {}
    now = 0

    while ready or running:
        while ready and len(running) < max_concurrency:
            _, tid = heapq.heappop(ready)
            heapq.heappush(running, (now + graph[tid].duration, tid))
            starts[tid] = now
        now = running[0][0]
        while running and running[0][0] == now:
            _, tid = heapq.heappop(running)
            status = STATUS_FAILED if tid in failed else STATUS_SUCCEEDED
            results[tid] = TaskResult(tid, status, starts[tid], now)
            if status == STATUS_FAILED:
                continue
            for child in dependents[tid]:
                pending[child] -= 1
                if pending[child] == 0:
                    heapq.heappush(ready, _ready_key(graph[child]))

    ordered = sorted(results.values(), key=lambda r: (r.start, r.task_id))
    for tid in sorted(set(graph) - set(results)):
        blocked_by = tuple(
            sorted(dep for dep in graph[tid].deps if dep not in results or dep in failed)
        )
        ordered.append(TaskResult(tid, STATUS_SKIPPED, None, None, blocked_by))
    return Schedule(tuple(ordered), now, max_concurrency)


def _dependents(graph: Mapping[str, Task]) -> dict[str, list[str]]:
    dependents: dict[str, list[str]] = {tid: [] for tid in graph}
    for tid in sorted(graph):
        for dep in graph[tid].deps:
            if dep in dependents:
                dependents[dep].append(tid)
    return dependents


def _ready_key(task: Task) -> tuple[int, str]:
    return -task.priority, task.task_id


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
