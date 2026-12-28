"""Simulate executing a static task DAG under a concurrency limit.

``schedule_dag`` runs a deterministic discrete-time simulation:

- a task becomes ready once every dependency has succeeded;
- at each instant ready tasks are started, highest ``priority`` first and then
  by name, until ``max_concurrency`` tasks are running;
- a task runs for ``duration`` time units and then succeeds, unless its name is
  listed in ``failures``, in which case it fails at its end time;
- a failure propagates: every transitive dependent of a failed task is skipped
  and records the failed task that blocked it.

Tasks finishing at the same instant are processed in name order, so the same
inputs always produce an identical ``Schedule``.  Invalid input (bad fields,
duplicate names, unknown or repeated dependencies, cycles, bad limits) raises
``DagExecError``.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

SUCCEEDED = "succeeded"
FAILED = "failed"
SKIPPED = "skipped"

_RECORD_KEYS = frozenset({"name", "deps", "duration", "priority"})


class DagExecError(ValueError):
    """Raised when tasks, limits or failure names are invalid."""


def _require_int(value: object, field: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DagExecError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise DagExecError(f"{field} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class Task:
    """One node of the DAG; ``deps`` name the tasks that must succeed first."""

    name: str
    deps: tuple[str, ...] = ()
    duration: int = 1
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise DagExecError("task name must be a non-empty string")
        if not isinstance(self.deps, tuple):
            raise DagExecError(f"task {self.name!r}: deps must be a tuple")
        for dep in self.deps:
            if not isinstance(dep, str) or not dep.strip():
                raise DagExecError(f"task {self.name!r}: dependency names must be non-empty strings")
        if len(set(self.deps)) != len(self.deps):
            raise DagExecError(f"task {self.name!r}: duplicate dependency")
        if self.name in self.deps:
            raise DagExecError(f"task {self.name!r}: depends on itself")
        _require_int(self.duration, f"task {self.name!r}: duration", minimum=1)
        _require_int(self.priority, f"task {self.name!r}: priority")

    @classmethod
    def from_record(cls, record: Mapping[str, object]) -> Task:
        """Build a task from a mapping such as ``{"name": "a", "deps": ["b"]}``."""
        if not isinstance(record, Mapping):
            raise DagExecError("task record must be a mapping")
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise DagExecError(f"task record has unknown keys: {', '.join(unknown)}")
        if "name" not in record:
            raise DagExecError("task record is missing 'name'")
        deps = record.get("deps", ())
        if isinstance(deps, str) or not isinstance(deps, (list, tuple)):
            raise DagExecError("task record 'deps' must be a list of names")
        return cls(
            name=record["name"],  # type: ignore[arg-type]
            deps=tuple(deps),
            duration=record.get("duration", 1),  # type: ignore[arg-type]
            priority=record.get("priority", 0),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class TaskResult:
    """Outcome of one task; ``start``/``end`` are ``None`` for skipped tasks."""

    name: str
    status: str
    start: int | None
    end: int | None
    blocked_by: str | None = None


@dataclass(frozen=True)
class Schedule:
    """Results of started tasks in launch order, then skipped tasks by name."""

    results: tuple[TaskResult, ...]
    makespan: int

    def _names(self, status: str) -> tuple[str, ...]:
        return tuple(result.name for result in self.results if result.status == status)

    @property
    def succeeded(self) -> tuple[str, ...]:
        return self._names(SUCCEEDED)

    @property
    def failed(self) -> tuple[str, ...]:
        return self._names(FAILED)

    @property
    def skipped(self) -> tuple[str, ...]:
        return self._names(SKIPPED)

    @property
    def ok(self) -> bool:
        return not self.failed and not self.skipped


def _index_tasks(tasks: Sequence[Task]) -> dict[str, Task]:
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise DagExecError("tasks must be a sequence of Task")
    by_name: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise DagExecError("tasks must be a sequence of Task")
        if task.name in by_name:
            raise DagExecError(f"duplicate task name {task.name!r}")
        by_name[task.name] = task
    for task in by_name.values():
        for dep in task.deps:
            if dep not in by_name:
                raise DagExecError(f"task {task.name!r} depends on unknown task {dep!r}")
    return by_name


def _dependents(by_name: Mapping[str, Task]) -> dict[str, list[str]]:
    dependents: dict[str, list[str]] = {name: [] for name in by_name}
    for task in by_name.values():
        for dep in task.deps:
            dependents[dep].append(task.name)
    for names in dependents.values():
        names.sort()
    return dependents


def _check_acyclic(by_name: Mapping[str, Task], dependents: Mapping[str, list[str]]) -> None:
    remaining = {name: len(task.deps) for name, task in by_name.items()}
    frontier = [name for name, count in remaining.items() if count == 0]
    while frontier:
        name = frontier.pop()
        del remaining[name]
        for child in dependents[name]:
            remaining[child] -= 1
            if remaining[child] == 0:
                frontier.append(child)
    if remaining:
        raise DagExecError(f"dependency cycle among: {', '.join(sorted(remaining))}")


def schedule_dag(
    tasks: Sequence[Task],
    max_concurrency: int,
    failures: Iterable[str] = (),
) -> Schedule:
    """Simulate running ``tasks`` with at most ``max_concurrency`` at once."""
    _require_int(max_concurrency, "max_concurrency", minimum=1)
    by_name = _index_tasks(tasks)
    if isinstance(failures, str):
        raise DagExecError("failures must be an iterable of task names")
    failing = set(failures)
    unknown = sorted(str(name) for name in failing if name not in by_name)
    if unknown:
        raise DagExecError(f"failures name unknown tasks: {', '.join(unknown)}")
    dependents = _dependents(by_name)
    _check_acyclic(by_name, dependents)

    waiting = {name: len(task.deps) for name, task in by_name.items()}
    ready = [(-task.priority, name) for name, task in by_name.items() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    started: list[TaskResult] = []
    blocked: dict[str, str] = {}
    now = 0

    while ready or running:
        while ready and len(running) < max_concurrency:
            _, name = heapq.heappop(ready)
            heapq.heappush(running, (now + by_name[name].duration, name))
        now = running[0][0]
        while running and running[0][0] == now:
            _, name = heapq.heappop(running)
            start = now - by_name[name].duration
            if name in failing:
                started.append(TaskResult(name, FAILED, start, now))
                _block_dependents(name, dependents, blocked)
                continue
            started.append(TaskResult(name, SUCCEEDED, start, now))
            for child in dependents[name]:
                waiting[child] -= 1
                if waiting[child] == 0:
                    heapq.heappush(ready, (-by_name[child].priority, child))

    started.sort(key=lambda result: (result.start, -by_name[result.name].priority, result.name))
    skipped = [TaskResult(name, SKIPPED, None, None, blocked[name]) for name in sorted(blocked)]
    return Schedule(results=tuple(started + skipped), makespan=now)


def _block_dependents(failed: str, dependents: Mapping[str, list[str]], blocked: dict[str, str]) -> None:
    stack = list(dependents[failed])
    while stack:
        name = stack.pop()
        if name in blocked:
            continue
        blocked[name] = failed
        stack.extend(dependents[name])
