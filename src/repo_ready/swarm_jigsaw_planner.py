"""Split a large repository change plan into parallel jigsaw-mode task waves.

A change plan is a list of :class:`PlannedChange` entries, one per file to
edit, each naming the other planned files that must be merged before it.
:func:`plan_jigsaw_swarm` cuts the plan into Graded tasks ("jigsaw pieces")
so that

* every planned file belongs to exactly one task, so ``allowed_paths`` are
  file-disjoint across the whole plan,
* a task only depends on tasks holding the files its own files depend on,
* tasks are grouped into waves of at most ``workers`` tasks, each wave after
  the waves of all its dependencies, and
* ``merge_order`` lists every task once, after all of its dependencies.

Because no two tasks may edit the same file, merging in ``merge_order`` can
never produce a content conflict.  Files are grouped by dependency level and
parent directory, then chunked in path order, so the plan is independent of
input order.  :func:`check_swarm_plan` re-verifies these guarantees.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

from .worktree_plan import TaskSpec, partition_into_parallel_waves

JIGSAW_MODE = "jigsaw"
GRADING = "graded"

_GLOB_CHARS = frozenset("*?[")


@dataclass(frozen=True)
class PlannedChange:
    """One file in the change plan and the planned files it builds on.

    ``path`` and ``depends_on`` entries must be concrete repository-relative
    files (no globs, no root); they are normalized to POSIX form and
    ``depends_on`` is sorted and de-duplicated.  Invalid values raise
    ``TypeError`` or ``ValueError`` at construction time.
    """

    path: str
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.depends_on, (str, bytes)) or not isinstance(
            self.depends_on, Iterable
        ):
            raise TypeError("depends_on must be an iterable of paths")
        path = _normalize_file(self.path)
        deps = {_normalize_file(dep) for dep in self.depends_on}
        if path in deps:
            raise ValueError(f"change {path!r} depends on itself")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "depends_on", tuple(sorted(deps)))


@dataclass(frozen=True)
class JigsawTask:
    """A Graded jigsaw-mode task: the files one worker may edit."""

    id: str
    wave: int
    allowed_paths: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    mode: str = JIGSAW_MODE
    grading: str = GRADING

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "mode": self.mode,
            "grading": self.grading,
            "wave": self.wave,
            "allowed_paths": list(self.allowed_paths),
            "depends_on": list(self.depends_on),
        }


@dataclass(frozen=True)
class SwarmPlan:
    """The decomposed plan: tasks, parallel waves and the merge order."""

    workers: int
    tasks: tuple[JigsawTask, ...]
    waves: tuple[tuple[str, ...], ...]
    merge_order: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "workers": self.workers,
            "waves": [list(wave) for wave in self.waves],
            "merge_order": list(self.merge_order),
            "tasks": [task.to_dict() for task in self.tasks],
        }


def plan_jigsaw_swarm(
    changes: Iterable[PlannedChange],
    *,
    workers: int = 4,
    max_files_per_task: int = 8,
    id_prefix: str = "jigsaw",
) -> SwarmPlan:
    """Decompose ``changes`` into jigsaw tasks run by ``workers`` in parallel.

    Files at the same dependency level that share a parent directory are
    packed into tasks of at most ``max_files_per_task`` files.  Task ids are
    ``{id_prefix}-NNN`` numbered by (level, directory, chunk); ``tasks`` are
    returned in merge order.  An empty plan yields a plan with no tasks.

    Raises ``TypeError`` for non-``PlannedChange`` items or non-integer
    limits and ``ValueError`` for limits below 1, an empty ``id_prefix``,
    duplicate or nested paths, unknown dependencies, or dependency cycles.
    """
    for name, value in (("workers", workers), ("max_files_per_task", max_files_per_task)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 1:
            raise ValueError(f"{name} must be at least 1")
    if not isinstance(id_prefix, str) or not id_prefix.strip():
        raise ValueError("id_prefix must be a non-empty string")
    if isinstance(changes, (str, bytes)):
        raise TypeError("changes must be an iterable of PlannedChange")

    by_path: dict[str, PlannedChange] = {}
    for change in changes:
        if not isinstance(change, PlannedChange):
            raise TypeError("changes must contain only PlannedChange instances")
        if change.path in by_path:
            raise ValueError(f"duplicate planned path: {change.path!r}")
        by_path[change.path] = change
    _reject_nested_paths(by_path)
    for change in by_path.values():
        for dep in change.depends_on:
            if dep not in by_path:
                raise ValueError(f"change {change.path!r} depends on unplanned path {dep!r}")
    if not by_path:
        return SwarmPlan(workers, (), (), ())

    # With unlimited parallelism and disjoint files, each file lands in the
    # wave matching its dependency depth; cycles are rejected there too.
    levels = partition_into_parallel_waves(
        (TaskSpec(c.path, (c.path,), c.depends_on) for c in by_path.values()),
        max_parallel=len(by_path),
    )
    pieces: list[tuple[str, ...]] = []
    for level in levels:
        by_parent: dict[str, list[str]] = {}
        for path in level:
            by_parent.setdefault(str(PurePosixPath(path).parent), []).append(path)
        for parent in sorted(by_parent):
            files = sorted(by_parent[parent])
            for start in range(0, len(files), max_files_per_task):
                pieces.append(tuple(files[start : start + max_files_per_task]))

    width = max(3, len(str(len(pieces))))
    ids = [f"{id_prefix.strip()}-{n:0{width}d}" for n in range(1, len(pieces) + 1)]
    owner = {path: task_id for task_id, piece in zip(ids, pieces) for path in piece}
    task_deps = {
        task_id: tuple(
            sorted({owner[dep] for path in piece for dep in by_path[path].depends_on})
        )
        for task_id, piece in zip(ids, pieces)
    }

    waves = partition_into_parallel_waves(
        (TaskSpec(task_id, piece, task_deps[task_id]) for task_id, piece in zip(ids, pieces)),
        max_parallel=workers,
    )
    files_of = dict(zip(ids, pieces))
    tasks = tuple(
        JigsawTask(task_id, index, files_of[task_id], task_deps[task_id])
        for index, wave in enumerate(waves)
        for task_id in wave
    )
    return SwarmPlan(workers, tasks, waves, tuple(task.id for task in tasks))


def check_swarm_plan(plan: SwarmPlan) -> tuple[str, ...]:
    """Return human-readable violations of the swarm guarantees in ``plan``.

    An empty tuple means every ``allowed_paths`` entry is owned by one task,
    waves respect ``workers`` and dependencies, and ``merge_order`` lists each
    task exactly once after all of its dependencies.
    """
    problems: list[str] = []
    by_id = {task.id: task for task in plan.tasks}
    if len(by_id) != len(plan.tasks):
        problems.append("task ids are not unique")

    owner: dict[str, str] = {}
    for task in plan.tasks:
        for path in task.allowed_paths:
            if path in owner:
                problems.append(f"{path!r} is allowed for both {owner[path]} and {task.id}")
            else:
                owner[path] = task.id

    for index, wave in enumerate(plan.waves):
        if len(wave) > plan.workers:
            problems.append(f"wave {index} has {len(wave)} tasks for {plan.workers} workers")
        for task_id in wave:
            task = by_id.get(task_id)
            if task is None:
                problems.append(f"wave {index} names unknown task {task_id}")
            elif task.wave != index:
                problems.append(f"{task_id} is in wave {index} but records wave {task.wave}")

    if sorted(plan.merge_order) != sorted(by_id):
        problems.append("merge_order must list every task exactly once")
    merged: set[str] = set()
    for task_id in plan.merge_order:
        task = by_id.get(task_id)
        if task is None:
            continue
        for dep in task.depends_on:
            if dep not in merged:
                problems.append(f"{task_id} merges before its dependency {dep}")
            elif by_id[dep].wave >= task.wave:
                problems.append(f"{task_id} runs no later than its dependency {dep}")
        merged.add(task_id)
    return tuple(problems)


def _reject_nested_paths(by_path: dict[str, PlannedChange]) -> None:
    for path in sorted(by_path):
        for ancestor in PurePosixPath(path).parents:
            if str(ancestor) in by_path:
                raise ValueError(f"planned path {path!r} is nested under {str(ancestor)!r}")


def _normalize_file(path: object) -> str:
    """Normalize ``path`` to a concrete repository-relative POSIX file path."""
    if not isinstance(path, str):
        raise TypeError("paths must be strings")
    text = path.strip().replace("\\", "/")
    posix = PurePosixPath(text)
    if posix.is_absolute() or PureWindowsPath(text).drive:
        raise ValueError(f"path {path!r} must be repository-relative")
    if ".." in posix.parts:
        raise ValueError(f"path {path!r} must stay inside the repository")
    if not posix.parts:
        raise ValueError("paths must name a file, not be empty or the repository root")
    if any(_GLOB_CHARS.intersection(part) for part in posix.parts):
        raise ValueError(f"path {path!r} must be a concrete file, not a glob")
    return posix.as_posix()
