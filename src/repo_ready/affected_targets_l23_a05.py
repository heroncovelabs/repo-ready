"""Map parsed diff changes to affected build targets and minimal test batches.

A :class:`BuildTarget` owns files matched by its ``globs`` and lists the names
of the targets it ``depends_on``.  :func:`compute_impact` takes the
:class:`~repo_ready.diff_hunk_parser_l23_a05.FileChange` records from a parsed
diff and returns an :class:`ImpactReport`:

* ``direct`` - targets owning a changed file (a rename counts both its old and
  new path, a deletion counts the removed path);
* ``affected`` - ``direct`` plus every target that transitively depends on one;
* ``root_invalidated`` - true when a root config or lockfile changed, in which
  case every target is affected;
* ``batches`` - ``affected`` split into ``batch_count`` deterministic batches
  balanced by target weight (greedy longest-first);
* ``test_commands`` - the sorted, de-duplicated test commands of the affected
  targets.

Globs are segment-aware: ``*`` and ``?`` never cross ``/``, and a ``**``
segment matches zero or more directories.  Unsafe changed paths raise
:class:`~repo_ready.diff_hunk_parser_l23_a05.PathTraversalError`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase

from .diff_hunk_parser_l23_a05 import FileChange, validate_repo_path

__all__ = [
    "ROOT_CONFIG_GLOBS",
    "BuildTarget",
    "ImpactReport",
    "compute_impact",
    "glob_match",
]

# Root-level files whose change invalidates every target.  Each pattern has a
# single segment, so it only matches files at the repository root.
ROOT_CONFIG_GLOBS: tuple[str, ...] = (
    "*.lock",
    "requirements*.txt",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "Makefile",
)


@dataclass(frozen=True)
class BuildTarget:
    """A build target: the files it owns, its dependencies and its test cost."""

    name: str
    globs: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    weight: int = 1
    test_command: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("target name must be a non-empty string")
        if not self.globs:
            raise ValueError(f"target {self.name!r} needs at least one glob")
        for pattern in self.globs:
            if not isinstance(pattern, str) or not pattern.strip():
                raise ValueError(f"target {self.name!r} has an empty glob")
        if self.name in self.depends_on:
            raise ValueError(f"target {self.name!r} depends on itself")
        if isinstance(self.weight, bool) or not isinstance(self.weight, int) or self.weight < 1:
            raise ValueError(f"target {self.name!r} weight must be a positive integer")


@dataclass(frozen=True)
class ImpactReport:
    """Result of :func:`compute_impact`; all tuples are sorted."""

    changed_files: tuple[str, ...]
    direct: tuple[str, ...]
    affected: tuple[str, ...]
    root_invalidated: bool
    batches: tuple[tuple[str, ...], ...]
    test_commands: tuple[str, ...]


def glob_match(pattern: str, path: str) -> bool:
    """Return True when the POSIX ``path`` matches the segment-aware ``pattern``."""
    if not isinstance(pattern, str) or not isinstance(path, str):
        raise TypeError("pattern and path must be strings")
    pattern_parts = [part for part in pattern.split("/") if part not in ("", ".")]
    if not pattern_parts:
        raise ValueError("glob pattern must be non-empty")
    path_parts = [part for part in path.split("/") if part not in ("", ".")]

    def match(pi: int, si: int) -> bool:
        if pi == len(pattern_parts):
            return si == len(path_parts)
        if pattern_parts[pi] == "**":
            return any(match(pi + 1, k) for k in range(si, len(path_parts) + 1))
        if si == len(path_parts):
            return False
        return fnmatchcase(path_parts[si], pattern_parts[pi]) and match(pi + 1, si + 1)

    return match(0, 0)


def _index_targets(targets: Iterable[BuildTarget]) -> dict[str, BuildTarget]:
    by_name: dict[str, BuildTarget] = {}
    for target in targets:
        if not isinstance(target, BuildTarget):
            raise TypeError("targets must be BuildTarget instances")
        if target.name in by_name:
            raise ValueError(f"duplicate target name {target.name!r}")
        by_name[target.name] = target
    for target in by_name.values():
        for dependency in target.depends_on:
            if dependency not in by_name:
                raise ValueError(
                    f"target {target.name!r} depends on unknown target {dependency!r}"
                )
    return by_name


def _changed_paths(changes: Iterable[FileChange]) -> tuple[str, ...]:
    """Return sorted, validated paths touched by ``changes`` (old and new sides)."""
    paths: set[str] = set()
    for change in changes:
        if not isinstance(change, FileChange):
            raise TypeError("changes must be FileChange instances")
        paths.add(validate_repo_path(change.path))
        if change.old_path is not None:
            paths.add(validate_repo_path(change.old_path))
    return tuple(sorted(paths))


def _root_invalidated(paths: Iterable[str]) -> bool:
    return any(glob_match(pattern, path) for path in paths for pattern in ROOT_CONFIG_GLOBS)


def _transitive_dependents(by_name: Mapping[str, BuildTarget], seeds: Iterable[str]) -> set[str]:
    reverse: dict[str, set[str]] = {name: set() for name in by_name}
    for target in by_name.values():
        for dependency in target.depends_on:
            reverse[dependency].add(target.name)
    seen: set[str] = set()
    queue = deque(seeds)
    while queue:
        name = queue.popleft()
        if name in seen:
            continue
        seen.add(name)
        queue.extend(sorted(reverse[name] - seen))
    return seen


def _plan_batches(
    by_name: Mapping[str, BuildTarget], affected: Iterable[str], batch_count: int
) -> tuple[tuple[str, ...], ...]:
    """Split affected targets into at most ``batch_count`` weight-balanced batches."""
    ordered = sorted(affected, key=lambda name: (-by_name[name].weight, name))
    if not ordered:
        return ()
    bins: list[list[str]] = [[] for _ in range(min(batch_count, len(ordered)))]
    loads = [0] * len(bins)
    for name in ordered:
        slot = min(range(len(bins)), key=lambda i: (loads[i], i))
        bins[slot].append(name)
        loads[slot] += by_name[name].weight
    return tuple(tuple(sorted(batch)) for batch in bins)


def compute_impact(
    targets: Iterable[BuildTarget],
    changes: Iterable[FileChange],
    batch_count: int = 1,
) -> ImpactReport:
    """Compute the affected targets and a minimal test plan for ``changes``.

    Raises ``ValueError`` for an invalid target graph (duplicate or unknown
    names) or ``batch_count`` below 1, ``TypeError`` for wrong input types, and
    :class:`PathTraversalError` if any changed path escapes the repository.
    """
    if isinstance(batch_count, bool) or not isinstance(batch_count, int) or batch_count < 1:
        raise ValueError("batch_count must be a positive integer")
    by_name = _index_targets(targets)
    paths = _changed_paths(changes)

    if _root_invalidated(paths):
        direct = tuple(sorted(by_name))
        root_invalidated = True
    else:
        root_invalidated = False
        direct = tuple(
            sorted(
                name
                for name, target in by_name.items()
                if any(glob_match(pattern, path) for pattern in target.globs for path in paths)
            )
        )
    affected = tuple(sorted(_transitive_dependents(by_name, direct)))
    commands = sorted(
        {by_name[name].test_command for name in affected if by_name[name].test_command}
    )
    return ImpactReport(
        changed_files=paths,
        direct=direct,
        affected=affected,
        root_invalidated=root_invalidated,
        batches=_plan_batches(by_name, affected, batch_count),
        test_commands=tuple(commands),
    )
