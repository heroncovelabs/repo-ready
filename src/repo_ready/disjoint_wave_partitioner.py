"""Greedy graph-coloring partitioner that groups tasks into parallel waves.

Each candidate task declares the repository paths it may edit.  Two tasks
*conflict* when any of their allowed paths may touch the same file (using the
overlap rules of :mod:`repo_ready.disjoint_path_guard`).  :func:`partition_waves`
colors the conflict graph greedily (Welsh-Powell order: highest conflict degree
first, ties broken by task id) so that every wave holds tasks with strictly
disjoint allowed paths, while keeping the number of waves small and each wave
as wide as possible.  The result is fully deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .disjoint_path_guard import PathGuardError, normalize_path, paths_overlap


class WavePartitionError(ValueError):
    """Raised for malformed tasks or options."""


@dataclass(frozen=True)
class Task:
    """A candidate coding task and the paths it may edit."""

    task_id: str
    allowed_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise WavePartitionError("task_id must be a non-empty string")
        if isinstance(self.allowed_paths, str):
            raise WavePartitionError(
                f"task {self.task_id!r}: allowed_paths must be a sequence of strings"
            )
        try:
            paths = tuple(self.allowed_paths)
            normalized = {normalize_path(p) for p in paths}
        except (TypeError, AttributeError, PathGuardError) as exc:
            raise WavePartitionError(f"task {self.task_id!r}: {exc}") from None
        object.__setattr__(self, "allowed_paths", tuple(sorted(normalized)))


@dataclass(frozen=True)
class Wave:
    """One parallel wave: ``index`` is zero-based, ``task_ids`` are sorted."""

    index: int
    task_ids: tuple[str, ...]


def tasks_conflict(a: Task, b: Task) -> bool:
    """Return True when any allowed path of ``a`` may overlap one of ``b``."""
    return any(paths_overlap(pa, pb) for pa in a.allowed_paths for pb in b.allowed_paths)


def build_conflict_graph(tasks: Sequence[Task]) -> dict[str, frozenset[str]]:
    """Return the adjacency map of task ids whose allowed paths overlap."""
    adjacency: dict[str, set[str]] = {t.task_id: set() for t in tasks}
    for i, a in enumerate(tasks):
        for b in tasks[i + 1 :]:
            if tasks_conflict(a, b):
                adjacency[a.task_id].add(b.task_id)
                adjacency[b.task_id].add(a.task_id)
    return {k: frozenset(v) for k, v in adjacency.items()}


def partition_waves(
    tasks: Iterable[Task], max_wave_size: int | None = None
) -> tuple[Wave, ...]:
    """Partition ``tasks`` into waves of mutually disjoint tasks.

    ``max_wave_size`` optionally caps tasks per wave.  Raises
    :class:`WavePartitionError` on duplicate ids or an invalid cap.
    """
    items = list(tasks)
    if max_wave_size is not None and (
        isinstance(max_wave_size, bool)
        or not isinstance(max_wave_size, int)
        or max_wave_size < 1
    ):
        raise WavePartitionError("max_wave_size must be a positive integer or None")
    seen: set[str] = set()
    for task in items:
        if not isinstance(task, Task):
            raise WavePartitionError("tasks must be Task instances")
        if task.task_id in seen:
            raise WavePartitionError(f"duplicate task_id {task.task_id!r}")
        seen.add(task.task_id)

    graph = build_conflict_graph(items)
    order = sorted(items, key=lambda t: (-len(graph[t.task_id]), t.task_id))
    waves: list[list[str]] = []
    for task in order:
        neighbors = graph[task.task_id]
        for wave in waves:
            if max_wave_size is not None and len(wave) >= max_wave_size:
                continue
            if not any(other in neighbors for other in wave):
                wave.append(task.task_id)
                break
        else:
            waves.append([task.task_id])
    return tuple(Wave(i, tuple(sorted(w))) for i, w in enumerate(waves))


def verify_waves(tasks: Iterable[Task], waves: Iterable[Wave]) -> bool:
    """Return True if every task appears once and each wave is disjoint."""
    by_id = {t.task_id: t for t in tasks}
    placed: list[str] = []
    for wave in waves:
        members = [by_id[i] for i in wave.task_ids if i in by_id]
        if len(members) != len(wave.task_ids):
            return False
        for i, a in enumerate(members):
            if any(tasks_conflict(a, b) for b in members[i + 1 :]):
                return False
        placed.extend(wave.task_ids)
    return sorted(placed) == sorted(by_id)
