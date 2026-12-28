"""Deterministic simulated execution of a static task DAG.

A :class:`Task` names a unit of work, the tasks it depends on, how many time
units it runs for and a scheduling priority.  :func:`execute` simulates running
the whole graph with at most ``max_concurrency`` tasks in flight at once and
returns an :class:`ExecutionResult` describing when each task started and
finished.

Scheduling is fully deterministic:

* a task becomes ready once every dependency has succeeded;
* free slots are filled from the ready set ordered by descending ``priority``
  and then by ``name``;
* tasks finishing at the same instant are processed in ``name`` order.

Tasks listed in ``failures`` run for their full duration and then fail.  Every
task that depends on a failed task, directly or transitively, is never started
and is reported as skipped, with ``blocked_by`` naming the failed task that
caused it.  Independent branches of the graph keep running.

:func:`tasks_from_records` builds tasks from plain mappings (for example
parsed JSON) and rejects malformed records.  All invalid input raises
:class:`DagExecError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

SUCCEEDED = "succeeded"
FAILED = "failed"
SKIPPED = "skipped"

_RECORD_KEYS = frozenset({"name", "deps", "duration", "priority"})


class DagExecError(ValueError):
    """Raised for malformed tasks, graphs or scheduling parameters."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DagExecError(f"{what} must be a non-empty string, got {value!r}")
    if value != value.strip():
        raise DagExecError(f"{what} must not have surrounding whitespace: {value!r}")
    return value


@dataclass(frozen=True)
class Task:
    """A node of the DAG.

    ``deps`` is normalized to a sorted tuple of unique task names.
    ``duration`` must be a positive integer and ``priority`` any integer;
    higher priority tasks are started first when several are ready.
    """

    name: str
    deps: tuple[str, ...] = ()
    duration: int = 1
    priority: int = 0

    def __post_init__(self) -> None:
        _check_name(self.name, "task name")
        if isinstance(self.deps, (str, bytes)) or not isinstance(self.deps, Iterable):
            raise DagExecError(f"deps of {self.name!r} must be a collection of task names")
        deps = tuple(_check_name(dep, f"dependency of {self.name!r}") for dep in self.deps)
        if len(set(deps)) != len(deps):
            raise DagExecError(f"task {self.name!r} lists a dependency more than once")
        if self.name in deps:
            raise DagExecError(f"task {self.name!r} depends on itself")
        object.__setattr__(self, "deps", tuple(sorted(deps)))
        if not _is_int(self.duration) or self.duration < 1:
            raise DagExecError(f"duration of {self.name!r} must be a positive integer, got {self.duration!r}")
        if not _is_int(self.priority):
            raise DagExecError(f"priority of {self.name!r} must be an integer, got {self.priority!r}")


@dataclass(frozen=True)
class TaskRun:
    """Outcome of one task.

    ``start`` and ``end`` are ``None`` for skipped tasks; ``blocked_by`` is set
    only for skipped tasks.
    """

    name: str
    status: str
    start: int | None = None
    end: int | None = None
    blocked_by: str | None = None


@dataclass(frozen=True)
class ExecutionResult:
    """Simulated run of a DAG.

    ``runs`` lists started tasks in dispatch order followed by skipped tasks
    in name order.  ``makespan`` is the time the last started task finished.
    """

    runs: tuple[TaskRun, ...]
    makespan: int

    def _names(self, status: str) -> tuple[str, ...]:
        return tuple(run.name for run in self.runs if run.status == status)

    @property
    def order(self) -> tuple[str, ...]:
        """Names of started tasks in dispatch order."""
        return tuple(run.name for run in self.runs if run.status != SKIPPED)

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
        """True when no task failed or was skipped."""
        return all(run.status == SUCCEEDED for run in self.runs)


def tasks_from_records(records: Iterable[Mapping[str, object]]) -> tuple[Task, ...]:
    """Build tasks from mappings with ``name`` and optional ``deps``, ``duration``, ``priority``."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise DagExecError("records must be an iterable of mappings")
    tasks = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DagExecError(f"record {index} must be a mapping, got {type(record).__name__}")
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise DagExecError(f"record {index} has unknown keys: {', '.join(unknown)}")
        if "name" not in record:
            raise DagExecError(f"record {index} is missing 'name'")
        tasks.append(Task(**record))  # type: ignore[arg-type]
    return tuple(tasks)


def validate_dag(tasks: Iterable[Task]) -> dict[str, Task]:
    """Check names are unique, deps exist and the graph is acyclic.

    Returns the tasks keyed by name.
    """
    if isinstance(tasks, (str, bytes, Mapping)) or not isinstance(tasks, Iterable):
        raise DagExecError("tasks must be an iterable of Task")
    by_name: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise DagExecError(f"expected Task, got {type(task).__name__}")
        if task.name in by_name:
            raise DagExecError(f"duplicate task name {task.name!r}")
        by_name[task.name] = task
    for task in by_name.values():
        missing = [dep for dep in task.deps if dep not in by_name]
        if missing:
            raise DagExecError(f"task {task.name!r} depends on unknown task(s): {', '.join(missing)}")

    remaining = {name: len(task.deps) for name, task in by_name.items()}
    dependents = _dependents(by_name)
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
    return by_name


def _dependents(by_name: Mapping[str, Task]) -> dict[str, list[str]]:
    dependents: dict[str, list[str]] = {name: [] for name in by_name}
    for task in by_name.values():
        for dep in task.deps:
            dependents[dep].append(task.name)
    for children in dependents.values():
        children.sort()
    return dependents


def execute(
    tasks: Iterable[Task],
    *,
    max_concurrency: int,
    failures: Iterable[str] = (),
) -> ExecutionResult:
    """Simulate running ``tasks`` with at most ``max_concurrency`` in flight."""
    if not _is_int(max_concurrency) or max_concurrency < 1:
        raise DagExecError(f"max_concurrency must be a positive integer, got {max_concurrency!r}")
    by_name = validate_dag(tasks)
    if isinstance(failures, (str, bytes)) or not isinstance(failures, Iterable):
        raise DagExecError("failures must be a collection of task names")
    failing = set(failures)
    unknown = sorted(str(name) for name in failing if name not in by_name)
    if unknown:
        raise DagExecError(f"failures name unknown task(s): {', '.join(unknown)}")

    dependents = _dependents(by_name)
    waiting = {name: len(task.deps) for name, task in by_name.items()}
    ready = [(-task.priority, name) for name, task in by_name.items() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    started: list[TaskRun] = []
    skipped: dict[str, str] = {}
    time = 0

    while ready or running:
        while ready and len(running) < max_concurrency:
            _, name = heapq.heappop(ready)
            end = time + by_name[name].duration
            status = FAILED if name in failing else SUCCEEDED
            started.append(TaskRun(name, status, start=time, end=end))
            heapq.heappush(running, (end, name))
        time = running[0][0]
        while running and running[0][0] == time:
            _, name = heapq.heappop(running)
            if name in failing:
                _skip_descendants(name, dependents, skipped)
                continue
            for child in dependents[name]:
                waiting[child] -= 1
                if waiting[child] == 0 and child not in skipped:
                    heapq.heappush(ready, (-by_name[child].priority, child))

    runs = started + [TaskRun(name, SKIPPED, blocked_by=skipped[name]) for name in sorted(skipped)]
    return ExecutionResult(runs=tuple(runs), makespan=time)


def _skip_descendants(failed: str, dependents: Mapping[str, list[str]], skipped: dict[str, str]) -> None:
    stack = list(dependents[failed])
    while stack:
        name = stack.pop()
        if name in skipped:
            continue
        skipped[name] = failed
        stack.extend(dependents[name])
