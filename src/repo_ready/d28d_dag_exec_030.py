"""Deterministic simulation of a static task DAG under a concurrency limit.

A :class:`Task` names a unit of work, the tasks it depends on, an integer
``duration`` and a ``priority``.  :func:`schedule` runs the DAG on a simulated
clock with at most ``max_concurrency`` tasks in flight and returns a
:class:`Schedule` describing when every task started and finished.

Ordering is fully deterministic: whenever slots are free, ready tasks start in
order of descending ``priority`` and then ascending ``name``; tasks finishing
at the same instant are processed in ascending ``name`` order.  Tasks listed in
``failures`` fail when they finish, and every task that transitively depends on
a failed task is skipped without ever starting.  Independent branches keep
running.

:func:`parse_tasks` builds tasks from plain mapping records (for example
decoded JSON) and rejects malformed records with :class:`DagError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"

_RECORD_KEYS = frozenset({"name", "deps", "duration", "priority"})


class DagError(ValueError):
    """Raised for malformed tasks, records, graphs or scheduling options."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Task:
    """A node of the DAG.

    ``deps`` is normalized to a tuple; it must name other tasks, without
    duplicates.  ``duration`` must be a positive integer.
    """

    name: str
    deps: tuple[str, ...] = ()
    duration: int = 1
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise DagError("task name must be a non-empty string")
        if isinstance(self.deps, (str, bytes)) or not isinstance(self.deps, Sequence):
            raise DagError(f"task {self.name!r}: deps must be a sequence of strings")
        deps = tuple(self.deps)
        for dep in deps:
            if not isinstance(dep, str) or not dep.strip():
                raise DagError(f"task {self.name!r}: deps must be non-empty strings")
        if len(set(deps)) != len(deps):
            raise DagError(f"task {self.name!r}: duplicate dependency")
        if self.name in deps:
            raise DagError(f"task {self.name!r}: depends on itself")
        if not _is_int(self.duration) or self.duration < 1:
            raise DagError(f"task {self.name!r}: duration must be a positive integer")
        if not _is_int(self.priority):
            raise DagError(f"task {self.name!r}: priority must be an integer")
        object.__setattr__(self, "deps", deps)


@dataclass(frozen=True)
class TaskRun:
    """The outcome of one task.

    ``start`` and ``end`` are ``None`` for skipped tasks; ``blocked_by`` names
    the failed task whose failure caused the skip (empty otherwise).
    """

    name: str
    status: str
    start: int | None = None
    end: int | None = None
    blocked_by: str = ""


@dataclass(frozen=True)
class Schedule:
    """Result of :func:`schedule`.

    ``runs`` lists started tasks in the order they were started (ties broken
    by ready ordering) followed by skipped tasks in name order.  ``makespan``
    is the finish time of the last started task.
    """

    runs: tuple[TaskRun, ...]
    makespan: int

    def _names(self, status: str) -> tuple[str, ...]:
        return tuple(run.name for run in self.runs if run.status == status)

    @property
    def succeeded(self) -> tuple[str, ...]:
        return self._names(STATUS_SUCCEEDED)

    @property
    def failed(self) -> tuple[str, ...]:
        return self._names(STATUS_FAILED)

    @property
    def skipped(self) -> tuple[str, ...]:
        return self._names(STATUS_SKIPPED)

    @property
    def ok(self) -> bool:
        return not self.failed and not self.skipped


def parse_tasks(records: Iterable[Mapping[str, object]]) -> tuple[Task, ...]:
    """Build tasks from mapping records with keys ``name``, ``deps``,
    ``duration`` and ``priority`` (only ``name`` is required)."""
    if isinstance(records, (str, bytes, Mapping)):
        raise DagError("records must be an iterable of mappings")
    tasks = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DagError(f"record {index}: expected a mapping")
        unknown = sorted(str(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise DagError(f"record {index}: unknown keys {', '.join(unknown)}")
        if "name" not in record:
            raise DagError(f"record {index}: missing 'name'")
        try:
            tasks.append(Task(**record))  # type: ignore[arg-type]
        except DagError as exc:
            raise DagError(f"record {index}: {exc}") from None
    return tuple(tasks)


def _validate_graph(tasks: Sequence[Task]) -> dict[str, Task]:
    by_name: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise DagError("tasks must be Task instances")
        if task.name in by_name:
            raise DagError(f"duplicate task name {task.name!r}")
        by_name[task.name] = task
    for task in tasks:
        missing = sorted(dep for dep in task.deps if dep not in by_name)
        if missing:
            raise DagError(f"task {task.name!r}: unknown dependencies {', '.join(missing)}")
    pending = {name: len(task.deps) for name, task in by_name.items()}
    dependents = _dependents(by_name)
    queue = [name for name, count in pending.items() if count == 0]
    while queue:
        for child in dependents[queue.pop()]:
            pending[child] -= 1
            if pending[child] == 0:
                queue.append(child)
    cyclic = sorted(name for name, count in pending.items() if count > 0)
    if cyclic:
        raise DagError(f"dependency cycle; unschedulable tasks: {', '.join(cyclic)}")
    return by_name


def _dependents(by_name: Mapping[str, Task]) -> dict[str, list[str]]:
    dependents: dict[str, list[str]] = {name: [] for name in by_name}
    for task in by_name.values():
        for dep in task.deps:
            dependents[dep].append(task.name)
    for children in dependents.values():
        children.sort()
    return dependents


def schedule(
    tasks: Sequence[Task],
    max_concurrency: int,
    failures: Iterable[str] = (),
) -> Schedule:
    """Simulate running ``tasks`` with at most ``max_concurrency`` in flight.

    Tasks named in ``failures`` fail on completion and their transitive
    dependents are skipped.  Raises :class:`DagError` for invalid input.
    """
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise DagError("tasks must be a sequence of Task instances")
    if not _is_int(max_concurrency) or max_concurrency < 1:
        raise DagError("max_concurrency must be a positive integer")
    by_name = _validate_graph(tasks)
    if isinstance(failures, (str, bytes)):
        raise DagError("failures must be an iterable of task names")
    try:
        failing = frozenset(failures)
    except TypeError:
        raise DagError("failures must be an iterable of task names") from None
    unknown = sorted(str(name) for name in failing if name not in by_name)
    if unknown:
        raise DagError(f"failures name unknown tasks {', '.join(unknown)}")

    dependents = _dependents(by_name)
    pending = {name: len(task.deps) for name, task in by_name.items()}
    ready = [(-task.priority, name) for name, task in by_name.items() if not task.deps]
    heapq.heapify(ready)
    running: list[tuple[int, str]] = []
    starts: dict[str, int] = {}
    runs: list[TaskRun] = []
    blocked: dict[str, str] = {}
    clock = 0

    while ready or running:
        while ready and len(running) < max_concurrency:
            _, name = heapq.heappop(ready)
            starts[name] = clock
            heapq.heappush(running, (clock + by_name[name].duration, name))
        clock, name = heapq.heappop(running)
        finished = [name]
        while running and running[0][0] == clock:
            finished.append(heapq.heappop(running)[1])
        for name in finished:
            if name in failing:
                runs.append(TaskRun(name, STATUS_FAILED, starts[name], clock))
                _block_descendants(name, dependents, blocked)
                continue
            runs.append(TaskRun(name, STATUS_SUCCEEDED, starts[name], clock))
            for child in dependents[name]:
                pending[child] -= 1
                if pending[child] == 0 and child not in blocked:
                    heapq.heappush(ready, (-by_name[child].priority, child))

    start_order = {name: index for index, name in enumerate(starts)}
    runs.sort(key=lambda run: start_order[run.name])
    runs.extend(
        TaskRun(name, STATUS_SKIPPED, blocked_by=blocked[name]) for name in sorted(blocked)
    )
    return Schedule(runs=tuple(runs), makespan=clock)


def _block_descendants(
    failed: str, dependents: Mapping[str, list[str]], blocked: dict[str, str]
) -> None:
    stack = list(dependents[failed])
    while stack:
        name = stack.pop()
        if name not in blocked:
            blocked[name] = failed
            stack.extend(dependents[name])
