"""Deterministic static DAG scheduling simulation (variant d28d-090).

``schedule_dag`` takes a static set of ``TaskSpec`` records and simulates
running them on at most ``max_concurrency`` workers in discrete time:

- a task becomes *ready* once every dependency has succeeded;
- ready tasks start in ascending name order, as many as free workers allow;
- a task that fails (per ``outcomes``) causes every transitive dependent to be
  marked ``SKIPPED`` and never started (failure propagation);
- each task occupies a worker for ``durations[name]`` time units (default 1).

The result is a pure function of the inputs, so identical inputs always give an
identical ``Schedule``.  Nothing is executed; no threads, clocks or I/O are
used and only the standard library is imported.

Error policy: a value of the wrong Python type raises ``TypeError``; a value of
the right type that is invalid (empty or malformed name, duplicate task, unknown
dependency, cycle, non-positive number, unknown key) raises ``DagError``, which
subclasses ``ValueError``.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "DagError",
    "Schedule",
    "ScheduleEntry",
    "TaskSpec",
    "TaskStatus",
    "schedule_dag",
    "topological_order",
    "validate_dag",
]


class DagError(ValueError):
    """Raised when a task graph or scheduling parameter is invalid."""


class TaskStatus(Enum):
    """Final state of a task in a simulated schedule."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


def _check_name(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise DagError(f"{what} must be a non-empty string")
    return value


def _check_positive_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{what} must be an int, not {type(value).__name__}")
    if value < 1:
        raise DagError(f"{what} must be >= 1, got {value}")
    return value


@dataclass(frozen=True)
class TaskSpec:
    """One node of the static DAG.

    ``dependencies`` may be given as a list or tuple of task names; it is
    stored as a tuple.  Duplicate or self-referencing dependencies are errors.
    """

    name: str
    dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_name(self.name, "task name")
        if not isinstance(self.dependencies, (list, tuple)):
            raise TypeError(
                "dependencies must be a list or tuple of str, "
                f"not {type(self.dependencies).__name__}"
            )
        deps: list[str] = []
        for dep in self.dependencies:
            _check_name(dep, f"dependency of {self.name!r}")
            if dep == self.name:
                raise DagError(f"task {self.name!r} depends on itself")
            if dep in deps:
                raise DagError(f"task {self.name!r} lists dependency {dep!r} twice")
            deps.append(dep)
        object.__setattr__(self, "dependencies", tuple(deps))


@dataclass(frozen=True)
class ScheduleEntry:
    """Outcome of one task. ``start``/``finish`` are ``None`` if it never ran."""

    name: str
    status: TaskStatus
    start: int | None
    finish: int | None


@dataclass(frozen=True)
class Schedule:
    """Result of ``schedule_dag``.

    ``entries`` is sorted by task name.  ``start_order`` lists the names of the
    tasks that actually started, in the order they started.  ``makespan`` is the
    time at which the last running task finished (0 if nothing ran).
    """

    entries: tuple[ScheduleEntry, ...]
    start_order: tuple[str, ...]
    makespan: int

    def status_of(self, name: str) -> TaskStatus:
        for entry in self.entries:
            if entry.name == name:
                return entry.status
        raise KeyError(name)


def validate_dag(tasks: Iterable[TaskSpec]) -> tuple[TaskSpec, ...]:
    """Check a task collection and return it as a tuple sorted by name.

    Raises ``TypeError`` for non-``TaskSpec`` items and ``DagError`` for
    duplicate names, unknown dependencies, or cycles.
    """
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Iterable):
        raise TypeError("tasks must be an iterable of TaskSpec")
    items: list[TaskSpec] = []
    for item in tasks:
        if not isinstance(item, TaskSpec):
            raise TypeError(f"tasks must contain TaskSpec, not {type(item).__name__}")
        items.append(item)
    by_name: dict[str, TaskSpec] = {}
    for spec in items:
        if spec.name in by_name:
            raise DagError(f"duplicate task name {spec.name!r}")
        by_name[spec.name] = spec
    for spec in items:
        for dep in spec.dependencies:
            if dep not in by_name:
                raise DagError(f"task {spec.name!r} depends on unknown task {dep!r}")
    ordered = tuple(sorted(items, key=lambda s: s.name))
    # Kahn's algorithm: any node left unprocessed lies on or behind a cycle.
    indegree = {s.name: len(s.dependencies) for s in items}
    dependents: dict[str, list[str]] = {s.name: [] for s in items}
    for spec in items:
        for dep in spec.dependencies:
            dependents[dep].append(spec.name)
    heap = [name for name, count in indegree.items() if count == 0]
    heapq.heapify(heap)
    seen = 0
    while heap:
        name = heapq.heappop(heap)
        seen += 1
        for child in dependents[name]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(heap, child)
    if seen != len(items):
        stuck = sorted(name for name, count in indegree.items() if count > 0)
        raise DagError(f"dependency cycle among tasks: {', '.join(stuck)}")
    return ordered


def topological_order(tasks: Iterable[TaskSpec]) -> tuple[str, ...]:
    """Return task names so every task follows its dependencies.

    Ties are broken by ascending name, so the order is deterministic.
    """
    ordered = validate_dag(tasks)
    indegree = {s.name: len(s.dependencies) for s in ordered}
    dependents: dict[str, list[str]] = {s.name: [] for s in ordered}
    for spec in ordered:
        for dep in spec.dependencies:
            dependents[dep].append(spec.name)
    heap = [name for name, count in indegree.items() if count == 0]
    heapq.heapify(heap)
    out: list[str] = []
    while heap:
        name = heapq.heappop(heap)
        out.append(name)
        for child in dependents[name]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(heap, child)
    return tuple(out)


def _check_mapping(
    value: Mapping[str, object] | None,
    what: str,
    names: frozenset[str],
    check_value: Callable[[object, str], object],
) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{what} must be a mapping or None, not {type(value).__name__}")
    result: dict[str, object] = {}
    for key, item in value.items():
        _check_name(key, f"{what} key")
        if key not in names:
            raise DagError(f"{what} refers to unknown task {key!r}")
        result[key] = check_value(item, f"{what}[{key!r}]")
    return result


def _check_bool(value: object, what: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{what} must be a bool, not {type(value).__name__}")
    return value


def schedule_dag(
    tasks: Iterable[TaskSpec],
    max_concurrency: int,
    *,
    durations: Mapping[str, int] | None = None,
    outcomes: Mapping[str, bool] | None = None,
) -> Schedule:
    """Simulate running ``tasks`` with at most ``max_concurrency`` at once.

    ``durations`` maps task names to positive integer run times (default 1).
    ``outcomes`` maps task names to ``True`` (success, the default) or ``False``
    (failure).  Keys must name tasks in ``tasks``.  An empty task collection
    yields an empty schedule with makespan 0.
    """
    ordered = validate_dag(tasks)
    _check_positive_int(max_concurrency, "max_concurrency")
    names = frozenset(s.name for s in ordered)
    dur = _check_mapping(durations, "durations", names, _check_positive_int)
    out = _check_mapping(outcomes, "outcomes", names, _check_bool)

    deps = {s.name: s.dependencies for s in ordered}
    status: dict[str, TaskStatus] = {}
    start: dict[str, int] = {}
    finish: dict[str, int] = {}
    running: dict[str, int] = {}  # name -> finish time
    started: list[str] = []
    now = 0

    while len(status) < len(ordered):
        # Failure propagation: skip anything with a failed or skipped dependency.
        changed = True
        while changed:
            changed = False
            for name in sorted(deps):
                if name in status:
                    continue
                if any(status.get(d) in (TaskStatus.FAILED, TaskStatus.SKIPPED) for d in deps[name]):
                    status[name] = TaskStatus.SKIPPED
                    changed = True
        # Start ready tasks in name order while workers are free.
        for name in sorted(deps):
            if len(running) >= max_concurrency:
                break
            if name in status or name in running:
                continue
            if all(status.get(d) is TaskStatus.SUCCEEDED for d in deps[name]):
                start[name] = now
                finish[name] = now + dur.get(name, 1)
                running[name] = finish[name]
                started.append(name)
        if not running:
            if len(status) == len(ordered):
                break
            # Unreachable for a validated DAG; guards against a logic error.
            raise DagError("scheduler stalled with unresolved tasks")
        # Advance to the next completion and resolve everything finishing then.
        now = min(running.values())
        for name in sorted(n for n, t in running.items() if t == now):
            del running[name]
            status[name] = TaskStatus.FAILED if out.get(name) is False else TaskStatus.SUCCEEDED

    entries = tuple(
        ScheduleEntry(
            name=name,
            status=status[name],
            start=start.get(name),
            finish=finish.get(name),
        )
        for name in sorted(status)
    )
    makespan = max(finish.values(), default=0)
    return Schedule(entries=entries, start_order=tuple(started), makespan=makespan)
