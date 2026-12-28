"""Deterministic scheduling of a static task DAG (variant d28d-010).

A :class:`Task` names a unit of work, the tasks it depends on, how many time
units it takes and a priority.  :func:`schedule` simulates running the whole
graph with at most ``max_concurrency`` tasks in flight and returns a
:class:`Schedule` describing when each task ran.

Scheduling rules, chosen so the result depends only on the input:

* A task becomes ready once every dependency has finished successfully.
* Free slots are filled from the ready set by highest ``priority`` first,
  then by ``task_id`` in ascending order.
* All tasks finishing at the same instant are released before any new task
  is started at that instant.
* Tasks listed in ``failing`` run for their full duration and then fail.
  Every task downstream of a failure is skipped (never started) and records
  the failed task ids that blocked it; independent branches keep running.

:func:`tasks_from_records` builds tasks from plain mappings (for example
parsed JSON) and rejects malformed records.  Invalid input of any kind raises
:class:`DagExecError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_RECORD_KEYS = frozenset({"id", "deps", "duration", "priority"})


class DagExecError(ValueError):
    """Raised for malformed tasks, graphs or scheduling options."""


def _require_int(value: object, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DagExecError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise DagExecError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_id(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DagExecError(f"{name} must be a non-empty string")
    if value != value.strip():
        raise DagExecError(f"{name} must not have surrounding whitespace: {value!r}")
    return value


@dataclass(frozen=True)
class Task:
    """A node of the DAG.

    ``deps`` is normalized to a sorted tuple at construction time.  Durations
    are whole time units and must be at least 1.
    """

    task_id: str
    deps: tuple[str, ...] = ()
    duration: int = 1
    priority: int = 0

    def __post_init__(self) -> None:
        _require_id(self.task_id, "task_id")
        if isinstance(self.deps, (str, bytes)) or not isinstance(self.deps, Iterable):
            raise DagExecError(f"deps of {self.task_id!r} must be an iterable of task ids")
        deps = tuple(_require_id(dep, f"dependency of {self.task_id!r}") for dep in self.deps)
        if len(set(deps)) != len(deps):
            raise DagExecError(f"task {self.task_id!r} lists a dependency more than once")
        if self.task_id in deps:
            raise DagExecError(f"task {self.task_id!r} depends on itself")
        object.__setattr__(self, "deps", tuple(sorted(deps)))
        _require_int(self.duration, f"duration of {self.task_id!r}", minimum=1)
        _require_int(self.priority, f"priority of {self.task_id!r}")


@dataclass(frozen=True)
class TaskRun:
    """A task that was started: it occupied a slot from ``start`` to ``end``."""

    task_id: str
    start: int
    end: int
    failed: bool = False


@dataclass(frozen=True)
class SkippedTask:
    """A task never started because ``blocked_by`` (failed task ids) failed upstream."""

    task_id: str
    blocked_by: tuple[str, ...]


@dataclass(frozen=True)
class Schedule:
    """Outcome of :func:`schedule`.

    ``runs`` is in dispatch order, ``skipped`` is sorted by ``task_id`` and
    ``makespan`` is the time the last task finished (0 for an empty graph).
    """

    runs: tuple[TaskRun, ...]
    skipped: tuple[SkippedTask, ...]
    makespan: int

    @property
    def succeeded(self) -> tuple[str, ...]:
        return tuple(run.task_id for run in self.runs if not run.failed)

    @property
    def failed(self) -> tuple[str, ...]:
        return tuple(run.task_id for run in self.runs if run.failed)

    @property
    def ok(self) -> bool:
        return not self.failed and not self.skipped


def tasks_from_records(records: Iterable[Mapping[str, object]]) -> tuple[Task, ...]:
    """Build tasks from mappings with keys ``id`` and optional ``deps``,
    ``duration`` and ``priority``.  Unknown keys are rejected."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DagExecError("records must be an iterable of mappings")
    tasks = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DagExecError(f"record {index} must be a mapping")
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise DagExecError(f"record {index} has unknown keys: {', '.join(unknown)}")
        if "id" not in record:
            raise DagExecError(f"record {index} is missing 'id'")
        deps = record.get("deps", ())
        if not isinstance(deps, (list, tuple)):
            raise DagExecError(f"record {index} 'deps' must be a list of task ids")
        tasks.append(
            Task(
                task_id=record["id"],  # type: ignore[arg-type]
                deps=tuple(deps),
                duration=record.get("duration", 1),  # type: ignore[arg-type]
                priority=record.get("priority", 0),  # type: ignore[arg-type]
            )
        )
    return tuple(tasks)


def _build_graph(tasks: Iterable[Task]) -> dict[str, Task]:
    if isinstance(tasks, (str, bytes, Mapping)) or not isinstance(tasks, Iterable):
        raise DagExecError("tasks must be an iterable of Task")
    graph: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise DagExecError(f"expected Task, got {type(task).__name__}")
        if task.task_id in graph:
            raise DagExecError(f"duplicate task id {task.task_id!r}")
        graph[task.task_id] = task
    for task in graph.values():
        missing = [dep for dep in task.deps if dep not in graph]
        if missing:
            raise DagExecError(f"task {task.task_id!r} depends on unknown task(s): {', '.join(missing)}")
    _check_acyclic(graph)
    return graph


def _check_acyclic(graph: dict[str, Task]) -> None:
    remaining = {task_id: len(task.deps) for task_id, task in graph.items()}
    children: dict[str, list[str]] = {task_id: [] for task_id in graph}
    for task in graph.values():
        for dep in task.deps:
            children[dep].append(task.task_id)
    frontier = [task_id for task_id, count in remaining.items() if count == 0]
    while frontier:
        for child in children[frontier.pop()]:
            remaining[child] -= 1
            if remaining[child] == 0:
                frontier.append(child)
    stuck = sorted(task_id for task_id, count in remaining.items() if count)
    if stuck:
        raise DagExecError(f"dependency cycle involving: {', '.join(stuck)}")


def schedule(
    tasks: Iterable[Task],
    max_concurrency: int,
    failing: Iterable[str] = (),
) -> Schedule:
    """Simulate running ``tasks`` with at most ``max_concurrency`` at once.

    ``failing`` names tasks that fail when they finish; their descendants are
    skipped.  See the module docstring for the ordering rules.
    """
    graph = _build_graph(tasks)
    limit = _require_int(max_concurrency, "max_concurrency", minimum=1)
    if isinstance(failing, (str, bytes)) or not isinstance(failing, Iterable):
        raise DagExecError("failing must be an iterable of task ids")
    failing_ids = frozenset(_require_id(task_id, "failing task id") for task_id in failing)
    unknown = sorted(task_id for task_id in failing_ids if task_id not in graph)
    if unknown:
        raise DagExecError(f"failing names unknown task(s): {', '.join(unknown)}")

    children: dict[str, list[str]] = {task_id: [] for task_id in graph}
    for task in graph.values():
        for dep in task.deps:
            children[dep].append(task.task_id)
    pending = {task_id: len(task.deps) for task_id, task in graph.items()}
    blockers: dict[str, set[str]] = {task_id: set() for task_id in graph}

    ready = [(-task.priority, task.task_id) for task in graph.values() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    runs: list[TaskRun] = []
    skipped: list[SkippedTask] = []
    now = 0

    def release(done: str, failures: set[str]) -> None:
        stack = [(done, failures)]
        while stack:
            parent, upstream = stack.pop()
            for child in children[parent]:
                blockers[child] |= upstream
                pending[child] -= 1
                if pending[child]:
                    continue
                if blockers[child]:
                    skipped.append(SkippedTask(child, tuple(sorted(blockers[child]))))
                    stack.append((child, blockers[child]))
                else:
                    heapq.heappush(ready, (-graph[child].priority, child))

    while ready or running:
        while ready and len(running) < limit:
            _, task_id = heapq.heappop(ready)
            end = now + graph[task_id].duration
            heapq.heappush(running, (end, task_id))
            runs.append(TaskRun(task_id, now, end, task_id in failing_ids))
        now = running[0][0]
        while running and running[0][0] == now:
            _, task_id = heapq.heappop(running)
            release(task_id, {task_id} if task_id in failing_ids else set())

    skipped.sort(key=lambda item: item.task_id)
    return Schedule(tuple(runs), tuple(skipped), now)
