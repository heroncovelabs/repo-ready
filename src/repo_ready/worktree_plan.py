"""Deterministic planning of parallel worktree waves.

A :class:`TaskSpec` names a unit of work, the repository paths it may edit
(``allowed_paths``) and the tasks it depends on (``depends_on``).
:func:`partition_into_parallel_waves` groups tasks into ordered waves so that

* every task runs in a later wave than all of its dependencies,
* no two tasks in the same wave have overlapping ``allowed_paths``, and
* no wave holds more than ``max_parallel`` tasks.

Paths are repository-relative POSIX paths.  Glob patterns are accepted and
treated conservatively: a pattern covers everything below its literal prefix
(``src/*.py`` covers ``src``), so two tasks are only placed together when they
provably cannot touch the same file.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

_GLOB_CHARS = frozenset("*?[")
_ROOT = "."


@dataclass(frozen=True)
class TaskSpec:
    """A task to run in its own worktree.

    ``allowed_paths`` are normalized to sorted, de-duplicated POSIX paths
    (``"."`` for the repository root) and ``depends_on`` to sorted,
    de-duplicated task ids.  Invalid values raise ``TypeError`` or
    ``ValueError`` at construction time.
    """

    id: str
    allowed_paths: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("task id must be a non-empty string")
        paths = _string_items(self.allowed_paths, "allowed_paths")
        deps = _string_items(self.depends_on, "depends_on")
        if any(not dep.strip() for dep in deps):
            raise ValueError(f"task {self.id!r}: depends_on entries must be non-empty")
        object.__setattr__(
            self, "allowed_paths", tuple(sorted({_normalize(p) for p in paths}))
        )
        object.__setattr__(self, "depends_on", tuple(sorted(set(deps))))


def paths_overlap(a: str, b: str) -> bool:
    """Return whether repository paths ``a`` and ``b`` may touch the same file.

    Two paths overlap when they are equal or one is an ancestor directory of
    the other.  Comparison is component-wise, so ``src/a`` and ``src/ab`` do
    not overlap.  Glob patterns are reduced to their literal prefix, which
    errs on the side of reporting an overlap.  Raises ``TypeError`` for
    non-string input and ``ValueError`` for absolute or escaping paths.
    """
    for value in (a, b):
        if not isinstance(value, str):
            raise TypeError("paths must be strings")
    return _prefixes_overlap(_literal_parts(_normalize(a)), _literal_parts(_normalize(b)))


def partition_into_parallel_waves(
    tasks: Iterable[TaskSpec], *, max_parallel: int = 4
) -> tuple[tuple[str, ...], ...]:
    """Group ``tasks`` into ordered waves of task ids that may run in parallel.

    Tasks are visited in dependency order (by dependency depth, then id) and
    each is placed in the earliest wave after all of its dependencies that
    has room and no path overlap with tasks already there.  The result is
    independent of input order; ids within a wave are sorted.  An empty
    input yields ``()``.

    Raises ``TypeError`` for non-``TaskSpec`` items or a non-integer
    ``max_parallel`` and ``ValueError`` for ``max_parallel < 1``, duplicate
    ids, unknown dependencies, or dependency cycles.
    """
    if isinstance(max_parallel, bool) or not isinstance(max_parallel, int):
        raise TypeError("max_parallel must be an integer")
    if max_parallel < 1:
        raise ValueError("max_parallel must be at least 1")
    if isinstance(tasks, (str, bytes)):
        raise TypeError("tasks must be an iterable of TaskSpec")

    by_id: dict[str, TaskSpec] = {}
    for task in tasks:
        if not isinstance(task, TaskSpec):
            raise TypeError("tasks must contain only TaskSpec instances")
        if task.id in by_id:
            raise ValueError(f"duplicate task id: {task.id!r}")
        by_id[task.id] = task
    for task in by_id.values():
        for dep in task.depends_on:
            if dep not in by_id:
                raise ValueError(f"task {task.id!r} depends on unknown task {dep!r}")

    depth = _dependency_depths(by_id)
    prefixes = {
        task_id: [_literal_parts(path) for path in task.allowed_paths]
        for task_id, task in by_id.items()
    }
    waves: list[list[str]] = []
    wave_of: dict[str, int] = {}
    for task_id in sorted(by_id, key=lambda tid: (depth[tid], tid)):
        index = max((wave_of[dep] + 1 for dep in by_id[task_id].depends_on), default=0)
        while index < len(waves) and not _fits(task_id, waves[index], prefixes, max_parallel):
            index += 1
        if index == len(waves):
            waves.append([])
        waves[index].append(task_id)
        wave_of[task_id] = index
    return tuple(tuple(sorted(wave)) for wave in waves)


def _fits(
    task_id: str,
    wave: list[str],
    prefixes: dict[str, list[tuple[str, ...]]],
    max_parallel: int,
) -> bool:
    if len(wave) >= max_parallel:
        return False
    return not any(
        _prefixes_overlap(mine, theirs)
        for other in wave
        for mine in prefixes[task_id]
        for theirs in prefixes[other]
    )


def _dependency_depths(by_id: dict[str, TaskSpec]) -> dict[str, int]:
    """Return the longest dependency-chain length for each task id.

    Uses Kahn's algorithm so arbitrarily long chains cannot exhaust the
    recursion limit; raises ``ValueError`` if the dependencies form a cycle.
    """
    dependents: dict[str, list[str]] = {task_id: [] for task_id in by_id}
    pending = {task_id: len(task.depends_on) for task_id, task in by_id.items()}
    for task_id, task in by_id.items():
        for dep in task.depends_on:
            dependents[dep].append(task_id)

    depth: dict[str, int] = {}
    ready = sorted(task_id for task_id, count in pending.items() if count == 0)
    while ready:
        task_id = ready.pop()
        depth[task_id] = max(
            (depth[dep] + 1 for dep in by_id[task_id].depends_on), default=0
        )
        for dependent in dependents[task_id]:
            pending[dependent] -= 1
            if pending[dependent] == 0:
                ready.append(dependent)
    if len(depth) != len(by_id):
        stuck = sorted(set(by_id) - set(depth))
        raise ValueError(f"dependency cycle blocks tasks: {', '.join(stuck)}")
    return depth


def _string_items(values: object, field: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{field} must be an iterable of strings")
    items = tuple(values)
    if not all(isinstance(item, str) for item in items):
        raise TypeError(f"{field} must contain only strings")
    return items


def _normalize(path: str) -> str:
    """Normalize ``path`` to a repository-relative POSIX path (``"."`` for root)."""
    text = path.strip().replace("\\", "/")
    if not text:
        raise ValueError("paths must be non-empty; use '.' for the repository root")
    posix = PurePosixPath(text)
    if posix.is_absolute() or PureWindowsPath(text).drive:
        raise ValueError("paths must be repository-relative")
    if ".." in posix.parts:
        raise ValueError("paths must stay inside the repository")
    return posix.as_posix() if posix.parts else _ROOT


def _literal_parts(path: str) -> tuple[str, ...]:
    """Return the path components before the first glob component."""
    parts: list[str] = []
    for part in PurePosixPath(path).parts:
        if part == _ROOT or _GLOB_CHARS.intersection(part):
            break
        parts.append(part)
    return tuple(parts)


def _prefixes_overlap(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    shorter = min(len(a), len(b))
    return a[:shorter] == b[:shorter]
