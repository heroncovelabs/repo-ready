"""Deterministic scheduler for a static task DAG (variant d28d-150).

A :class:`Task` names a unit of work, the tasks it depends on, how many ticks
it takes and whether it fails.  :func:`schedule` simulates running the DAG on
at most ``max_concurrency`` workers and returns a :class:`Schedule`:

* A task becomes ready once every dependency has succeeded.  Ready tasks are
  started in order of descending ``priority`` and then ascending ``name``, so
  the result never depends on input order.
* Tasks finishing at the same tick are completed together, in name order,
  before any newly ready task is started.
* When a task fails, every task that depends on it (directly or transitively)
  is skipped and never started.

:func:`parse_tasks` builds tasks from plain mapping records.  Malformed tasks,
records or graphs raise :class:`DagExecError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

RunStatus = Literal["succeeded", "failed"]

_RECORD_KEYS = frozenset({"name", "deps", "duration", "priority", "fails"})


class DagExecError(ValueError):
    """Raised for malformed tasks, records or task graphs."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Task:
    """A node of the DAG.

    ``deps`` may be given as any sequence of names; it is normalized to a
    sorted tuple.  ``duration`` is a whole number of ticks (at least 1).
    """

    name: str
    deps: tuple[str, ...] = ()
    duration: int = 1
    priority: int = 0
    fails: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise DagExecError("task name must be a non-empty string")
        if isinstance(self.deps, (str, bytes)) or not isinstance(self.deps, Sequence):
            raise DagExecError(f"task {self.name!r}: deps must be a sequence of names")
        for dep in self.deps:
            if not isinstance(dep, str) or not dep.strip():
                raise DagExecError(f"task {self.name!r}: dependency names must be non-empty strings")
        if len(set(self.deps)) != len(self.deps):
            raise DagExecError(f"task {self.name!r}: duplicate dependency")
        if self.name in self.deps:
            raise DagExecError(f"task {self.name!r}: depends on itself")
        if not _is_int(self.duration) or self.duration < 1:
            raise DagExecError(f"task {self.name!r}: duration must be an integer >= 1")
        if not _is_int(self.priority):
            raise DagExecError(f"task {self.name!r}: priority must be an integer")
        if not isinstance(self.fails, bool):
            raise DagExecError(f"task {self.name!r}: fails must be a bool")
        object.__setattr__(self, "deps", tuple(sorted(self.deps)))


@dataclass(frozen=True)
class TaskRun:
    """One executed task: it occupied a worker during ``[start, end)``."""

    name: str
    start: int
    end: int
    status: RunStatus


@dataclass(frozen=True)
class Schedule:
    """Outcome of :func:`schedule`.

    ``runs`` are in start order (ties in ready order); ``skipped`` is sorted.
    """

    runs: tuple[TaskRun, ...]
    skipped: tuple[str, ...]
    makespan: int

    @property
    def succeeded(self) -> tuple[str, ...]:
        return tuple(sorted(run.name for run in self.runs if run.status == "succeeded"))

    @property
    def failed(self) -> tuple[str, ...]:
        return tuple(sorted(run.name for run in self.runs if run.status == "failed"))

    @property
    def ok(self) -> bool:
        return not self.skipped and all(run.status == "succeeded" for run in self.runs)


def parse_tasks(records: Iterable[Mapping[str, object]]) -> tuple[Task, ...]:
    """Build tasks from mapping records with the same keys as :class:`Task`."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DagExecError("records must be an iterable of mappings")
    tasks = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DagExecError(f"record {index}: expected a mapping")
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise DagExecError(f"record {index}: unknown keys {unknown}")
        if "name" not in record:
            raise DagExecError(f"record {index}: missing 'name'")
        tasks.append(Task(**record))  # type: ignore[arg-type]
    return tuple(tasks)


def _validate_graph(tasks: Sequence[Task]) -> dict[str, Task]:
    by_name: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise DagExecError("tasks must contain only Task instances")
        if task.name in by_name:
            raise DagExecError(f"duplicate task name {task.name!r}")
        by_name[task.name] = task
    for task in tasks:
        missing = [dep for dep in task.deps if dep not in by_name]
        if missing:
            raise DagExecError(f"task {task.name!r}: unknown dependencies {missing}")

    indegree = {name: len(task.deps) for name, task in by_name.items()}
    dependents = _dependents(by_name)
    queue = [name for name, count in indegree.items() if count == 0]
    visited = 0
    while queue:
        name = queue.pop()
        visited += 1
        for child in dependents[name]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if visited != len(by_name):
        cyclic = sorted(name for name, count in indegree.items() if count > 0)
        raise DagExecError(f"dependency cycle among tasks {cyclic}")
    return by_name


def _dependents(by_name: Mapping[str, Task]) -> dict[str, list[str]]:
    dependents: dict[str, list[str]] = {name: [] for name in by_name}
    for name in sorted(by_name):
        for dep in by_name[name].deps:
            dependents[dep].append(name)
    return dependents


def schedule(tasks: Sequence[Task], max_concurrency: int) -> Schedule:
    """Simulate running ``tasks`` with at most ``max_concurrency`` at once."""
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise DagExecError("tasks must be a sequence of Task instances")
    if not _is_int(max_concurrency) or max_concurrency < 1:
        raise DagExecError("max_concurrency must be an integer >= 1")
    by_name = _validate_graph(tasks)
    dependents = _dependents(by_name)

    pending = {name: len(task.deps) for name, task in by_name.items()}
    ready = [(-task.priority, name) for name, task in by_name.items() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    runs: list[TaskRun] = []
    skipped: set[str] = set()
    now = 0

    while ready or running:
        while ready and len(running) < max_concurrency:
            _, name = heapq.heappop(ready)
            task = by_name[name]
            status: RunStatus = "failed" if task.fails else "succeeded"
            runs.append(TaskRun(name, now, now + task.duration, status))
            heapq.heappush(running, (now + task.duration, name))

        now = running[0][0]
        while running and running[0][0] == now:
            _, name = heapq.heappop(running)
            if by_name[name].fails:
                _skip_dependents(name, dependents, skipped)
                continue
            for child in dependents[name]:
                pending[child] -= 1
                if pending[child] == 0 and child not in skipped:
                    heapq.heappush(ready, (-by_name[child].priority, child))

    return Schedule(tuple(runs), tuple(sorted(skipped)), now)


def _skip_dependents(name: str, dependents: Mapping[str, list[str]], skipped: set[str]) -> None:
    stack = list(dependents[name])
    while stack:
        child = stack.pop()
        if child not in skipped:
            skipped.add(child)
            stack.extend(dependents[child])
