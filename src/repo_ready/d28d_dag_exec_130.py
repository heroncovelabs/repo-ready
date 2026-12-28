"""Simulate scheduling a static task DAG under a concurrency limit.

``schedule_dag`` runs a discrete-time simulation of a set of ``Task`` records:

- a task becomes ready once every dependency has succeeded;
- at most ``max_concurrency`` tasks run at the same time;
- ready tasks start in a deterministic order: higher ``priority`` first, then
  ascending name;
- a task listed in ``failures`` fails when it finishes, and every task that
  transitively depends on it is skipped without starting.

``parse_tasks`` builds ``Task`` records from plain mappings (for example
decoded JSON).  All malformed input raises ``DagExecError``, so the same inputs
always produce either an identical ``ScheduleResult`` or the same error.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

Status = Literal["succeeded", "failed", "skipped"]

_RECORD_KEYS = frozenset({"name", "deps", "duration", "priority"})


class DagExecError(ValueError):
    """Raised when tasks, records, or scheduling options are invalid."""


@dataclass(frozen=True)
class Task:
    """One node of the DAG: a named unit of work and the tasks it waits for."""

    name: str
    deps: tuple[str, ...] = ()
    duration: int = 1
    priority: int = 0


@dataclass(frozen=True)
class TaskRun:
    """Outcome of one task; ``start``/``end`` are ``None`` for skipped tasks."""

    name: str
    status: Status
    start: int | None
    end: int | None


@dataclass(frozen=True)
class ScheduleResult:
    """Every task's outcome, in start order with skipped tasks last by name."""

    runs: tuple[TaskRun, ...]
    makespan: int
    max_parallel: int

    def _names(self, status: Status) -> tuple[str, ...]:
        return tuple(run.name for run in self.runs if run.status == status)

    @property
    def succeeded(self) -> tuple[str, ...]:
        return self._names("succeeded")

    @property
    def failed(self) -> tuple[str, ...]:
        return self._names("failed")

    @property
    def skipped(self) -> tuple[str, ...]:
        return self._names("skipped")


def _check_int(value: object, label: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DagExecError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise DagExecError(f"{label} must be >= {minimum}")
    return value


def _check_name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DagExecError(f"{label} must be a non-empty string")
    return value


def parse_tasks(records: Sequence[Mapping[str, object]]) -> tuple[Task, ...]:
    """Build ``Task`` records from mappings with ``name``/``deps``/``duration``/``priority``."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise DagExecError("records must be a sequence of mappings")
    tasks = []
    for index, record in enumerate(records):
        label = f"records[{index}]"
        if not isinstance(record, Mapping):
            raise DagExecError(f"{label} must be a mapping")
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise DagExecError(f"{label} has unknown keys: {', '.join(unknown)}")
        if "name" not in record:
            raise DagExecError(f"{label} is missing 'name'")
        deps = record.get("deps", ())
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Sequence):
            raise DagExecError(f"{label}.deps must be a sequence of names")
        tasks.append(
            Task(
                name=record["name"],  # type: ignore[arg-type]
                deps=tuple(deps),
                duration=record.get("duration", 1),  # type: ignore[arg-type]
                priority=record.get("priority", 0),  # type: ignore[arg-type]
            )
        )
    _validate(tasks)
    return tuple(tasks)


def _validate(tasks: Sequence[Task]) -> dict[str, Task]:
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise DagExecError("tasks must be a sequence of Task")
    by_name: dict[str, Task] = {}
    for index, task in enumerate(tasks):
        if not isinstance(task, Task):
            raise DagExecError(f"tasks[{index}] must be a Task")
        name = _check_name(task.name, f"tasks[{index}].name")
        if name in by_name:
            raise DagExecError(f"duplicate task name: {name!r}")
        if not isinstance(task.deps, tuple):
            raise DagExecError(f"task {name!r} deps must be a tuple")
        for dep in task.deps:
            _check_name(dep, f"task {name!r} dependency")
        if len(set(task.deps)) != len(task.deps):
            raise DagExecError(f"task {name!r} lists a dependency twice")
        if name in task.deps:
            raise DagExecError(f"task {name!r} depends on itself")
        _check_int(task.duration, f"task {name!r} duration", minimum=1)
        _check_int(task.priority, f"task {name!r} priority")
        by_name[name] = task
    for task in by_name.values():
        missing = sorted(dep for dep in task.deps if dep not in by_name)
        if missing:
            raise DagExecError(f"task {task.name!r} has unknown dependencies: {', '.join(missing)}")
    _check_acyclic(by_name)
    return by_name


def _check_acyclic(by_name: Mapping[str, Task]) -> None:
    remaining = {name: len(task.deps) for name, task in by_name.items()}
    dependents = _dependents(by_name)
    queue = [name for name, count in remaining.items() if count == 0]
    while queue:
        name = queue.pop()
        del remaining[name]
        for child in dependents[name]:
            remaining[child] -= 1
            if remaining[child] == 0:
                queue.append(child)
    if remaining:
        raise DagExecError(f"dependency cycle among: {', '.join(sorted(remaining))}")


def _dependents(by_name: Mapping[str, Task]) -> dict[str, list[str]]:
    dependents: dict[str, list[str]] = {name: [] for name in by_name}
    for task in by_name.values():
        for dep in task.deps:
            dependents[dep].append(task.name)
    return dependents


def schedule_dag(
    tasks: Sequence[Task],
    max_concurrency: int,
    failures: Iterable[str] = (),
) -> ScheduleResult:
    """Simulate running ``tasks`` with at most ``max_concurrency`` in flight."""
    by_name = _validate(tasks)
    limit = _check_int(max_concurrency, "max_concurrency", minimum=1)
    if isinstance(failures, (str, bytes)) or not isinstance(failures, Iterable):
        raise DagExecError("failures must be an iterable of task names")
    failing = frozenset(_check_name(name, "failures entry") for name in failures)
    unknown = sorted(name for name in failing if name not in by_name)
    if unknown:
        raise DagExecError(f"failures name unknown tasks: {', '.join(unknown)}")

    dependents = _dependents(by_name)
    waiting = {name: len(task.deps) for name, task in by_name.items()}
    ready = [(-task.priority, name) for name, task in by_name.items() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    starts: dict[str, int] = {}  # insertion order is start order
    outcomes: dict[str, tuple[Status, int]] = {}
    skipped: set[str] = set()
    now = 0
    max_parallel = 0

    while ready or running:
        while ready and len(running) < limit:
            _, name = heapq.heappop(ready)
            starts[name] = now
            heapq.heappush(running, (now + by_name[name].duration, name))
        max_parallel = max(max_parallel, len(running))
        now = running[0][0]
        while running and running[0][0] == now:
            _, name = heapq.heappop(running)
            if name in failing:
                outcomes[name] = ("failed", now)
                _skip_descendants(name, dependents, skipped)
                continue
            outcomes[name] = ("succeeded", now)
            for child in dependents[name]:
                waiting[child] -= 1
                if waiting[child] == 0 and child not in skipped:
                    heapq.heappush(ready, (-by_name[child].priority, child))

    runs = [TaskRun(name, outcomes[name][0], start, outcomes[name][1]) for name, start in starts.items()]
    runs.extend(TaskRun(name, "skipped", None, None) for name in sorted(skipped))
    return ScheduleResult(tuple(runs), now, max_parallel)


def _skip_descendants(root: str, dependents: Mapping[str, list[str]], skipped: set[str]) -> None:
    stack = list(dependents[root])
    while stack:
        name = stack.pop()
        if name not in skipped:
            skipped.add(name)
            stack.extend(dependents[name])
