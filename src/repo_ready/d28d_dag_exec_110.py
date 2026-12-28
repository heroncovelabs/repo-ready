"""Schedule a static task DAG with a concurrency limit and failure propagation.

Pure standard library.  :func:`schedule_dag` simulates running the tasks of a
directed acyclic graph in discrete waves:

- a task is *ready* once every dependency has completed successfully;
- each wave starts up to ``max_concurrency`` ready tasks, chosen in
  ascending name order, so the output is deterministic;
- a task listed in ``failing`` fails when it runs;
- a task whose dependency failed or was skipped is *skipped* and never runs,
  which propagates transitively, while independent branches keep running.

Tasks are :class:`Task` records with a ``name`` and a tuple of ``deps``.
Malformed records, duplicate names, unknown or self dependencies, duplicate
dependencies, cycles, and invalid concurrency limits raise :class:`ValueError`
or :class:`TypeError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["ScheduleResult", "Task", "schedule_dag"]


@dataclass(frozen=True)
class Task:
    """A node of the DAG: a unique ``name`` and the names it depends on."""

    name: str
    deps: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"task name must be a string, got {self.name!r}")
        if not self.name.strip():
            raise ValueError("task name must be a non-empty string")
        if isinstance(self.deps, str) or not isinstance(self.deps, (tuple, list)):
            raise TypeError(f"deps of task {self.name!r} must be a tuple or list of names")
        deps = tuple(self.deps)
        for dep in deps:
            if not isinstance(dep, str):
                raise TypeError(f"dependency {dep!r} of task {self.name!r} must be a string")
            if not dep.strip():
                raise ValueError(f"task {self.name!r} has an empty dependency name")
            if dep == self.name:
                raise ValueError(f"task {self.name!r} cannot depend on itself")
        if len(set(deps)) != len(deps):
            raise ValueError(f"task {self.name!r} has duplicate dependencies")
        object.__setattr__(self, "deps", deps)


@dataclass(frozen=True)
class ScheduleResult:
    """Outcome of a simulated run.

    ``waves`` lists the tasks started in each wave, in execution order.
    ``completed`` and ``failed`` list the tasks that ran, in execution order.
    ``skipped`` lists the tasks that never ran because a dependency failed or
    was skipped, sorted by name.
    """

    waves: tuple[tuple[str, ...], ...]
    completed: tuple[str, ...]
    failed: tuple[str, ...]
    skipped: tuple[str, ...]


def _validate_graph(deps_by_name: dict[str, tuple[str, ...]]) -> None:
    for name, deps in deps_by_name.items():
        for dep in deps:
            if dep not in deps_by_name:
                raise ValueError(f"task {name!r} depends on unknown task {dep!r}")

    remaining = {name: len(deps) for name, deps in deps_by_name.items()}
    dependents: dict[str, list[str]] = {name: [] for name in deps_by_name}
    for name, deps in deps_by_name.items():
        for dep in deps:
            dependents[dep].append(name)
    queue = sorted(name for name, count in remaining.items() if count == 0)
    visited = 0
    while queue:
        current = queue.pop()
        visited += 1
        for nxt in dependents[current]:
            remaining[nxt] -= 1
            if remaining[nxt] == 0:
                queue.append(nxt)
    if visited != len(deps_by_name):
        raise ValueError("task graph contains a cycle")


def schedule_dag(
    tasks: Iterable[Task],
    *,
    max_concurrency: int,
    failing: Iterable[str] = (),
) -> ScheduleResult:
    """Simulate running ``tasks`` with at most ``max_concurrency`` in flight.

    ``failing`` names the tasks that fail when they run.  An empty ``tasks``
    input yields an empty result.  Raises :class:`TypeError` for values of the
    wrong type, and :class:`ValueError` for blank or duplicate names, unknown
    or self dependencies, duplicate dependencies, cycles, a ``max_concurrency``
    below 1, or unknown names in ``failing``.
    """
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
        raise TypeError("max_concurrency must be an int")
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be at least 1, got {max_concurrency}")
    if isinstance(failing, (str, bytes)):
        raise TypeError("failing must be an iterable of task names, not a string")

    task_list = list(tasks)
    deps_by_name: dict[str, tuple[str, ...]] = {}
    for task in task_list:
        if not isinstance(task, Task):
            raise TypeError(f"tasks must contain Task records, got {task!r}")
        if task.name in deps_by_name:
            raise ValueError(f"duplicate task name {task.name!r}")
        deps_by_name[task.name] = task.deps
    _validate_graph(deps_by_name)

    failing_set: set[str] = set()
    for name in failing:
        if not isinstance(name, str):
            raise TypeError(f"failing entries must be strings, got {name!r}")
        if name not in deps_by_name:
            raise ValueError(f"failing names unknown task {name!r}")
        failing_set.add(name)

    pending = set(deps_by_name)
    completed: set[str] = set()
    failed: set[str] = set()
    skipped: set[str] = set()
    waves: list[tuple[str, ...]] = []
    executed_failed: list[str] = []
    executed_completed: list[str] = []

    while pending:
        changed = True
        while changed:
            changed = False
            for name in sorted(pending):
                if any(dep in failed or dep in skipped for dep in deps_by_name[name]):
                    pending.discard(name)
                    skipped.add(name)
                    changed = True
        if not pending:
            break

        ready = sorted(
            name
            for name in pending
            if all(dep in completed for dep in deps_by_name[name])
        )
        if not ready:
            raise RuntimeError("scheduler made no progress")

        wave = tuple(ready[:max_concurrency])
        waves.append(wave)
        for name in wave:
            pending.discard(name)
            if name in failing_set:
                failed.add(name)
                executed_failed.append(name)
            else:
                completed.add(name)
                executed_completed.append(name)

    return ScheduleResult(
        waves=tuple(waves),
        completed=tuple(executed_completed),
        failed=tuple(executed_failed),
        skipped=tuple(sorted(skipped)),
    )
