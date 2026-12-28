"""Schedule a static task DAG (variant d28d-160).

:func:`schedule_dag` plans a fixed set of :class:`Task` items in waves of at
most ``max_concurrency`` tasks.  It runs nothing itself: the caller names the
tasks that fail, and the plan shows what follows from that.

* A task is ready once all of its dependencies have succeeded.  Each wave takes
  the ready tasks with the smallest ids; its tasks finish together, before the
  next wave starts.
* A task with a failed or skipped dependency is skipped, never started, and
  records the failed tasks that blocked it.  Unrelated tasks still run.

The result depends only on the tasks, the limit and the failed ids, never on
input order.  Invalid input raises :class:`DagExecError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_RECORD_KEYS = frozenset({"task_id", "depends_on"})


class DagExecError(ValueError):
    """Raised for malformed tasks, records, arguments or dependency graphs."""


@dataclass(frozen=True)
class Task:
    """One task and the ids it depends on, stored sorted.

    Ids are non-empty strings without surrounding whitespace.  ``depends_on``
    is a list, tuple, set or frozenset without repeats or the task's own id.
    """

    task_id: str
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_id(self.task_id, "task_id")
        deps = _id_set(self.depends_on, f"task {self.task_id!r}: depends_on")
        if self.task_id in deps:
            raise DagExecError(f"task {self.task_id!r} depends on itself")
        object.__setattr__(self, "depends_on", tuple(sorted(deps)))


@dataclass(frozen=True)
class SkippedTask:
    """A task that never started and the failed task ids that caused it."""

    task_id: str
    blocked_by: tuple[str, ...]


@dataclass(frozen=True)
class SchedulePlan:
    """Outcome of :func:`schedule_dag`.

    ``waves`` lists the started tasks in start order.  ``succeeded``,
    ``failed`` and ``skipped`` are sorted by id and together cover every task
    exactly once.
    """

    waves: tuple[tuple[str, ...], ...]
    succeeded: tuple[str, ...]
    failed: tuple[str, ...]
    skipped: tuple[SkippedTask, ...]

    @property
    def ok(self) -> bool:
        """True when no task failed (so none was skipped either)."""
        return not self.failed


def parse_tasks(records: list[object] | tuple[object, ...]) -> tuple[Task, ...]:
    """Build tasks from records such as ``{"task_id": "b", "depends_on": ["a"]}``.

    ``task_id`` is required, ``depends_on`` is optional and any other key is
    rejected.  Graph-wide rules are checked by :func:`schedule_dag`.
    """
    if not isinstance(records, (list, tuple)):
        raise DagExecError("records must be a list or tuple")
    tasks = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DagExecError(f"record {index} must be a mapping")
        unknown = sorted(repr(key) for key in record if key not in _RECORD_KEYS)
        if unknown:
            raise DagExecError(f"record {index} has unknown keys: {', '.join(unknown)}")
        if "task_id" not in record:
            raise DagExecError(f"record {index} is missing 'task_id'")
        tasks.append(Task(record["task_id"], record.get("depends_on", ())))
    return tuple(tasks)


def schedule_dag(
    tasks: Iterable[Task],
    *,
    max_concurrency: int,
    failed: Iterable[str] = (),
) -> SchedulePlan:
    """Plan ``tasks`` with at most ``max_concurrency`` of them per wave.

    ``failed`` is a list, tuple, set or frozenset of the task ids that fail
    when started.  A listed task that is skipped because of an earlier failure
    is reported as skipped, not failed.

    Raises :class:`DagExecError` for a limit that is not an integer of at least
    1, non-:class:`Task` items, duplicate ids, unknown dependencies or failed
    ids, and dependency cycles.
    """
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
        raise DagExecError("max_concurrency must be an integer")
    if max_concurrency < 1:
        raise DagExecError("max_concurrency must be at least 1")
    by_id = _index_tasks(tasks)
    failing = _id_set(failed, "failed")
    unknown = sorted(failing - by_id.keys())
    if unknown:
        raise DagExecError(f"unknown failed task ids: {', '.join(map(repr, unknown))}")
    dependents: dict[str, list[str]] = {task_id: [] for task_id in by_id}
    for task in by_id.values():
        for dep in task.depends_on:
            dependents[dep].append(task.task_id)
    _check_acyclic(by_id, dependents)

    remaining = {task_id: len(task.depends_on) for task_id, task in by_id.items()}
    ready = sorted(task_id for task_id, count in remaining.items() if count == 0)
    blockers: dict[str, set[str]] = {}
    waves: list[tuple[str, ...]] = []
    succeeded: list[str] = []
    failures: list[str] = []
    skipped: list[SkippedTask] = []
    while ready:
        wave = tuple(heapq.heappop(ready) for _ in range(min(max_concurrency, len(ready))))
        waves.append(wave)
        finished = list(wave)
        # Skipped tasks are appended while iterating so that their dependents
        # are resolved in the same pass.
        for task_id in finished:
            if task_id in blockers:
                causes = blockers[task_id]
                skipped.append(SkippedTask(task_id, tuple(sorted(causes))))
            elif task_id in failing:
                causes = {task_id}
                failures.append(task_id)
            else:
                causes = set()
                succeeded.append(task_id)
            for child in dependents[task_id]:
                if causes:
                    blockers.setdefault(child, set()).update(causes)
                remaining[child] -= 1
                if remaining[child] == 0:
                    if child in blockers:
                        finished.append(child)
                    else:
                        heapq.heappush(ready, child)

    return SchedulePlan(
        waves=tuple(waves),
        succeeded=tuple(sorted(succeeded)),
        failed=tuple(sorted(failures)),
        skipped=tuple(sorted(skipped, key=lambda item: item.task_id)),
    )


def _check_id(value: object, name: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DagExecError(f"{name} must be a non-empty string without surrounding whitespace")


def _id_set(values: object, name: str) -> set[str]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        raise DagExecError(f"{name} must be a list, tuple, set or frozenset of task ids")
    result: set[str] = set()
    for value in values:
        _check_id(value, f"{name} entry")
        if value in result:
            raise DagExecError(f"{name} repeats {value!r}")
        result.add(value)
    return result


def _index_tasks(tasks: Iterable[Task]) -> dict[str, Task]:
    if not isinstance(tasks, Iterable) or isinstance(tasks, (str, bytes, Mapping)):
        raise DagExecError("tasks must be an iterable of Task")
    by_id: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise DagExecError(f"expected Task, got {type(task).__name__}")
        if task.task_id in by_id:
            raise DagExecError(f"duplicate task id: {task.task_id!r}")
        by_id[task.task_id] = task
    for task_id in sorted(by_id):
        for dep in by_id[task_id].depends_on:
            if dep not in by_id:
                raise DagExecError(f"task {task_id!r} depends on unknown task {dep!r}")
    return by_id


def _check_acyclic(by_id: dict[str, Task], dependents: dict[str, list[str]]) -> None:
    remaining = {task_id: len(task.depends_on) for task_id, task in by_id.items()}
    order = [task_id for task_id, count in remaining.items() if count == 0]
    for task_id in order:
        for child in dependents[task_id]:
            remaining[child] -= 1
            if remaining[child] == 0:
                order.append(child)
    if len(order) != len(by_id):
        stuck = sorted(task_id for task_id, count in remaining.items() if count > 0)
        raise DagExecError(f"dependency cycle blocks tasks: {', '.join(map(repr, stuck))}")
