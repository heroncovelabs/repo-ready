"""Schedule a static task DAG (variant d28d-050).

:func:`schedule_dag` plans execution in rounds without running anything.  Each
round starts at most ``max_concurrency`` ready tasks, lowest ``task_id`` first,
and all of them finish before the next round begins.  A task is ready once all
of its dependencies have succeeded.

Tasks named in ``failed`` fail when they run.  Every transitive dependent of a
failed task is skipped, uses no concurrency slot and records the failed
ancestors that blocked it; unrelated tasks still run.  A task named in
``failed`` that is itself blocked never runs, so it is reported as skipped.

All invalid input raises :class:`DagError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import dataclass

SUCCEEDED = "succeeded"
FAILED = "failed"
SKIPPED = "skipped"


class DagError(ValueError):
    """Raised for malformed tasks, records, limits or graphs."""


@dataclass(frozen=True)
class TaskSpec:
    """One task and the ids of the tasks it depends on.

    Ids are non-empty strings without surrounding whitespace.  ``dependencies``
    is a list or tuple without duplicates, stored as a sorted tuple.
    """

    task_id: str
    dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_id(self.task_id, "task_id")
        if not isinstance(self.dependencies, (list, tuple)):
            raise DagError(f"task {self.task_id!r}: dependencies must be a list or tuple")
        for dependency in self.dependencies:
            _check_id(dependency, f"task {self.task_id!r}: dependency")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise DagError(f"task {self.task_id!r}: duplicate dependency")
        if self.task_id in self.dependencies:
            raise DagError(f"task {self.task_id!r}: depends on itself")
        object.__setattr__(self, "dependencies", tuple(sorted(self.dependencies)))


@dataclass(frozen=True)
class TaskResult:
    """Outcome of one task.

    ``round_index`` is the zero-based round the task ran in, or ``None`` when it
    was skipped.  ``blocked_by`` lists, sorted, the failed ancestors of a skipped
    task.
    """

    task_id: str
    status: str
    round_index: int | None
    blocked_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class Schedule:
    """Task ids started per round, and one result per task sorted by id."""

    rounds: tuple[tuple[str, ...], ...]
    results: tuple[TaskResult, ...]

    @property
    def ok(self) -> bool:
        """True when every task succeeded (also for an empty DAG)."""
        return all(result.status == SUCCEEDED for result in self.results)


def tasks_from_records(records: list[object] | tuple[object, ...]) -> tuple[TaskSpec, ...]:
    """Build tasks from mappings with ``task_id`` and optional ``dependencies``."""
    if not isinstance(records, (list, tuple)):
        raise DagError("records must be a list or tuple")
    tasks = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise DagError(f"record {index}: must be a mapping")
        unknown = sorted(repr(key) for key in record if key not in ("task_id", "dependencies"))
        if unknown:
            raise DagError(f"record {index}: unknown keys: {', '.join(unknown)}")
        if "task_id" not in record:
            raise DagError(f"record {index}: missing task_id")
        tasks.append(TaskSpec(record["task_id"], record.get("dependencies", ())))
    return tuple(tasks)


def schedule_dag(
    tasks: list[TaskSpec] | tuple[TaskSpec, ...],
    *,
    max_concurrency: int,
    failed: list[str] | tuple[str, ...] | set[str] | frozenset[str] = (),
) -> Schedule:
    """Return the deterministic schedule of ``tasks``.

    The result does not depend on the order of ``tasks``, their dependencies or
    ``failed``.
    """
    if (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise DagError("max_concurrency must be a positive integer")
    by_id = _index_tasks(tasks)
    failing = _check_failed(failed, by_id)

    dependents: dict[str, list[str]] = {task_id: [] for task_id in by_id}
    waiting = {}
    for task_id in sorted(by_id):
        waiting[task_id] = len(by_id[task_id].dependencies)
        for dependency in by_id[task_id].dependencies:
            dependents[dependency].append(task_id)
    _check_acyclic(dependents, waiting)

    ready = [task_id for task_id, count in waiting.items() if not count]
    heapq.heapify(ready)
    rounds: list[tuple[str, ...]] = []
    results: dict[str, TaskResult] = {}
    while ready:
        batch = tuple(heapq.heappop(ready) for _ in range(min(max_concurrency, len(ready))))
        finished = []
        for task_id in batch:
            status = FAILED if task_id in failing else SUCCEEDED
            results[task_id] = TaskResult(task_id, status, len(rounds))
            finished.append(task_id)
        rounds.append(batch)

        # Skipped tasks are appended to ``finished`` so skips cascade at once.
        for done in finished:
            for task_id in dependents[done]:
                waiting[task_id] -= 1
                if waiting[task_id]:
                    continue
                blocked_by: set[str] = set()
                for dependency in by_id[task_id].dependencies:
                    result = results[dependency]
                    if result.status == FAILED:
                        blocked_by.add(dependency)
                    blocked_by.update(result.blocked_by)
                if blocked_by:
                    results[task_id] = TaskResult(
                        task_id, SKIPPED, None, tuple(sorted(blocked_by))
                    )
                    finished.append(task_id)
                else:
                    heapq.heappush(ready, task_id)

    return Schedule(tuple(rounds), tuple(results[task_id] for task_id in sorted(results)))


def _check_id(value: object, label: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DagError(f"{label} must be a non-empty string without surrounding whitespace")


def _index_tasks(tasks: object) -> dict[str, TaskSpec]:
    if not isinstance(tasks, (list, tuple)):
        raise DagError("tasks must be a list or tuple")
    by_id: dict[str, TaskSpec] = {}
    for task in tasks:
        if not isinstance(task, TaskSpec):
            raise DagError(f"expected TaskSpec, got {type(task).__name__}")
        if task.task_id in by_id:
            raise DagError(f"duplicate task id: {task.task_id!r}")
        by_id[task.task_id] = task
    for task_id in sorted(by_id):
        for dependency in by_id[task_id].dependencies:
            if dependency not in by_id:
                raise DagError(f"task {task_id!r}: unknown dependency {dependency!r}")
    return by_id


def _check_failed(failed: object, by_id: dict[str, TaskSpec]) -> frozenset[str]:
    if not isinstance(failed, (list, tuple, set, frozenset)):
        raise DagError("failed must be a list, tuple or set of task ids")
    for task_id in failed:
        _check_id(task_id, "failed task id")
    unique = frozenset(failed)
    if len(unique) != len(failed):
        raise DagError("failed contains duplicate task ids")
    unknown = sorted(unique - by_id.keys())
    if unknown:
        raise DagError(f"unknown failed task ids: {', '.join(map(repr, unknown))}")
    return unique


def _check_acyclic(dependents: dict[str, list[str]], waiting: dict[str, int]) -> None:
    remaining = dict(waiting)
    order = [task_id for task_id, count in remaining.items() if not count]
    for done in order:
        for task_id in dependents[done]:
            remaining[task_id] -= 1
            if not remaining[task_id]:
                order.append(task_id)
    if len(order) != len(remaining):
        stuck = sorted(task_id for task_id, count in remaining.items() if count)
        raise DagError(
            f"dependency cycle blocks tasks: {', '.join(map(repr, stuck))}"
        )
