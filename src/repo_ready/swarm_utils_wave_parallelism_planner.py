"""Partition a task DAG into maximum-parallelism waves under file locks.

A :class:`PlannedTask` names a unit of swarm work, the tasks it
``depends_on`` and the repository ``locks`` it holds while running.  Locks
are repository-relative POSIX paths, and a lock covers its whole subtree:
``src/pkg`` conflicts with ``src/pkg/a.py``.

:func:`plan_waves` assigns every task to an execution wave so that

* every dependency runs in a strictly earlier wave,
* no two tasks in the same wave hold conflicting locks, and
* each wave holds at most ``max_parallel`` tasks when a limit is given.

Waves are filled greedily from the tasks whose dependencies are done, taking
the task with the longest remaining dependency chain first (ties broken by
``task_id``), so the critical path is never delayed by lock contention when
it can be avoided.  The plan depends only on the task set, never on input
order.  Malformed input raises :class:`WavePlannerError`; dependency cycles
raise :class:`DependencyCycleError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath


class WavePlannerError(ValueError):
    """Raised for malformed tasks or planner options."""


class DependencyCycleError(WavePlannerError):
    """Raised when the dependency graph is not acyclic."""

    def __init__(self, task_ids: tuple[str, ...]) -> None:
        self.task_ids = task_ids
        super().__init__(f"dependency cycle among tasks: {', '.join(task_ids)}")


@dataclass(frozen=True)
class PlannedTask:
    """One node of the task DAG.

    ``depends_on`` and ``locks`` are normalized to sorted, de-duplicated
    tuples at construction time; invalid values raise
    :class:`WavePlannerError`.
    """

    task_id: str
    depends_on: tuple[str, ...] = ()
    locks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise WavePlannerError("task_id must be a non-empty string")
        depends_on = _string_tuple(self.task_id, "depends_on", self.depends_on)
        for dependency in depends_on:
            if not dependency.strip():
                raise WavePlannerError(
                    f"task {self.task_id!r}: depends_on entries must be non-empty"
                )
        if self.task_id in depends_on:
            raise WavePlannerError(f"task {self.task_id!r} depends on itself")
        locks = _string_tuple(self.task_id, "locks", self.locks)
        normalized = {normalize_lock(self.task_id, lock) for lock in locks}
        object.__setattr__(self, "depends_on", tuple(sorted(set(depends_on))))
        object.__setattr__(self, "locks", tuple(sorted(normalized)))


@dataclass(frozen=True)
class ExecutionWave:
    """Tasks that may run in parallel, with the union of their locks."""

    index: int
    task_ids: tuple[str, ...]
    locks: tuple[str, ...]


@dataclass(frozen=True)
class WavePlan:
    """The ordered waves produced by :func:`plan_waves`."""

    waves: tuple[ExecutionWave, ...]
    critical_path_length: int

    @property
    def task_count(self) -> int:
        return sum(len(wave.task_ids) for wave in self.waves)

    @property
    def max_parallelism(self) -> int:
        return max((len(wave.task_ids) for wave in self.waves), default=0)

    def wave_of(self, task_id: str) -> int:
        """Return the index of the wave that runs ``task_id``."""
        for wave in self.waves:
            if task_id in wave.task_ids:
                return wave.index
        raise WavePlannerError(f"unknown task {task_id!r}")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready summary of the plan."""
        return {
            "task_count": self.task_count,
            "wave_count": len(self.waves),
            "max_parallelism": self.max_parallelism,
            "critical_path_length": self.critical_path_length,
            "waves": [
                {"index": wave.index, "task_ids": list(wave.task_ids), "locks": list(wave.locks)}
                for wave in self.waves
            ],
        }


def normalize_lock(task_id: str, lock: str) -> str:
    """Return ``lock`` as a clean repository-relative POSIX path."""
    text = lock.strip().replace("\\", "/")
    if not text:
        raise WavePlannerError(f"task {task_id!r}: lock paths must be non-empty")
    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        raise WavePlannerError(f"task {task_id!r}: lock {lock!r} must be repository-relative")
    parts = [part for part in PurePosixPath(text).parts if part != "."]
    if ".." in parts:
        raise WavePlannerError(f"task {task_id!r}: lock {lock!r} must not contain '..'")
    return "/".join(parts) or "."


def locks_conflict(left: str, right: str) -> bool:
    """Return whether two normalized locks cover a common path."""
    if left == "." or right == ".":
        return True
    return left == right or left.startswith(right + "/") or right.startswith(left + "/")


def plan_waves(tasks: Iterable[PlannedTask], max_parallel: int | None = None) -> WavePlan:
    """Partition ``tasks`` into dependency-ordered, lock-disjoint waves."""
    if max_parallel is not None and (
        isinstance(max_parallel, bool) or not isinstance(max_parallel, int) or max_parallel < 1
    ):
        raise WavePlannerError("max_parallel must be a positive integer or None")
    by_id: dict[str, PlannedTask] = {}
    for task in tasks:
        if not isinstance(task, PlannedTask):
            raise WavePlannerError(f"expected PlannedTask, got {type(task).__name__}")
        if task.task_id in by_id:
            raise WavePlannerError(f"duplicate task_id {task.task_id!r}")
        by_id[task.task_id] = task
    for task in by_id.values():
        for dependency in task.depends_on:
            if dependency not in by_id:
                raise WavePlannerError(
                    f"task {task.task_id!r} depends on unknown task {dependency!r}"
                )

    chain = _chain_lengths(by_id)
    done: set[str] = set()
    waves: list[ExecutionWave] = []
    while len(done) < len(by_id):
        ready = sorted(
            (task for task in by_id.values()
             if task.task_id not in done and done.issuperset(task.depends_on)),
            key=lambda task: (-chain[task.task_id], task.task_id),
        )
        chosen: list[PlannedTask] = []
        held: list[str] = []
        for task in ready:
            if max_parallel is not None and len(chosen) == max_parallel:
                break
            if any(locks_conflict(lock, other) for lock in task.locks for other in held):
                continue
            chosen.append(task)
            held.extend(task.locks)
        done.update(task.task_id for task in chosen)
        waves.append(
            ExecutionWave(
                index=len(waves),
                task_ids=tuple(sorted(task.task_id for task in chosen)),
                locks=tuple(sorted(held)),
            )
        )
    return WavePlan(waves=tuple(waves), critical_path_length=max(chain.values(), default=0))


def _chain_lengths(by_id: dict[str, PlannedTask]) -> dict[str, int]:
    """Return, per task, the task count of its longest chain of dependents.

    Raises :class:`DependencyCycleError` naming every task on or behind a cycle.
    """
    dependents: dict[str, list[str]] = {task_id: [] for task_id in by_id}
    pending = {task_id: len(task.depends_on) for task_id, task in by_id.items()}
    for task in by_id.values():
        for dependency in task.depends_on:
            dependents[dependency].append(task.task_id)
    queue = sorted(task_id for task_id, count in pending.items() if count == 0)
    order: list[str] = []
    while queue:
        task_id = queue.pop()
        order.append(task_id)
        for dependent in dependents[task_id]:
            pending[dependent] -= 1
            if pending[dependent] == 0:
                queue.append(dependent)
    if len(order) < len(by_id):
        raise DependencyCycleError(tuple(sorted(set(by_id) - set(order))))
    chain: dict[str, int] = {}
    for task_id in reversed(order):
        chain[task_id] = 1 + max((chain[dependent] for dependent in dependents[task_id]), default=0)
    return chain


def _string_tuple(task_id: str, field: str, value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        raise WavePlannerError(f"task {task_id!r}: {field} must be a sequence of strings")
    try:
        items = tuple(value)  # type: ignore[call-overload]
    except TypeError:
        raise WavePlannerError(
            f"task {task_id!r}: {field} must be a sequence of strings"
        ) from None
    if not all(isinstance(item, str) for item in items):
        raise WavePlannerError(f"task {task_id!r}: {field} must be a sequence of strings")
    return items
