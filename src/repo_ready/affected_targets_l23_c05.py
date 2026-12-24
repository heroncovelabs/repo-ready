"""Map parsed diff files to affected build targets and minimal test batches.

A :class:`BuildTarget` owns files matched by its ``globs`` (``*`` stays inside
one path segment, ``**`` may cross segments, ``?`` matches one non-slash
character) and lists the names of the targets it depends on.

:func:`compute_affected` returns an :class:`AffectedResult`:

* ``direct``: targets owning at least one changed file;
* ``affected``: ``direct`` plus every target that transitively depends on one;
* ``root_invalidated``: true when a changed file matches a root-config glob
  (lockfiles, global build config).  Then every target is affected.

:func:`plan_test_batches` packs affected targets into test batches whose total
``weight`` stays within ``capacity`` using first-fit-decreasing.  Ordering is
fully deterministic: heavier targets first, ties broken by name.

Changed paths are normalized through the diff parser's path rules, so any
``..`` segment or absolute path raises :class:`UnsafePathError` and nothing is
silently dropped (fail-closed).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .diff_hunk_parser_l23_c05 import FileChange, normalize_repo_path

__all__ = [
    "AffectedResult",
    "BuildTarget",
    "ROOT_CONFIG_GLOBS",
    "TestBatch",
    "compute_affected",
    "glob_to_regex",
    "plan_test_batches",
]

# Changing any of these invalidates every target (lockfiles and global config).
ROOT_CONFIG_GLOBS: tuple[str, ...] = (
    "requirements*.lock",
    "*.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "poetry.lock",
    "Cargo.lock",
    "go.sum",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "Makefile",
)


@dataclass(frozen=True)
class BuildTarget:
    """A build/test unit: owned file globs, dependencies and test weight."""

    name: str
    globs: tuple[str, ...]
    dependencies: tuple[str, ...] = ()
    weight: int = 1

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("target name must be non-empty")
        if not self.globs:
            raise ValueError(f"target {self.name!r} must declare at least one glob")
        if self.weight < 1:
            raise ValueError(f"target {self.name!r} weight must be >= 1")


@dataclass(frozen=True)
class AffectedResult:
    """Outcome of :func:`compute_affected`; all tuples are sorted by name."""

    direct: tuple[str, ...]
    affected: tuple[str, ...]
    root_invalidated: bool


@dataclass(frozen=True)
class TestBatch:
    """One minimal test run: target names and their total weight."""

    index: int
    targets: tuple[str, ...]
    weight: int


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a repo-path glob into an anchored regular expression."""
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("glob pattern must be a non-empty string")
    out: list[str] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if pattern.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
            continue
        if pattern.startswith("**", index):
            out.append(".*")
            index += 2
            continue
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(char))
        index += 1
    return re.compile("^" + "".join(out) + "$")


def _matches(path: str, globs: Iterable[str]) -> bool:
    return any(glob_to_regex(glob).match(path) for glob in globs)


def _validate_targets(targets: tuple[BuildTarget, ...]) -> dict[str, BuildTarget]:
    by_name: dict[str, BuildTarget] = {}
    for target in targets:
        if target.name in by_name:
            raise ValueError(f"duplicate target name {target.name!r}")
        by_name[target.name] = target
    for target in targets:
        for dependency in target.dependencies:
            if dependency not in by_name:
                raise ValueError(
                    f"target {target.name!r} depends on unknown target {dependency!r}"
                )
    return by_name


def _changed_paths(changes: Iterable[FileChange | str]) -> list[str]:
    """Collect every path a change touches, normalized and safety-checked.

    A rename touches both its old and new path, so both are checked.
    """
    paths: list[str] = []
    for change in changes:
        if isinstance(change, str):
            paths.append(normalize_repo_path(change))
            continue
        if not isinstance(change, FileChange):
            raise TypeError("changes must be FileChange records or path strings")
        paths.append(normalize_repo_path(change.path))
        if change.old_path is not None:
            paths.append(normalize_repo_path(change.old_path))
    return paths


def compute_affected(
    targets: Iterable[BuildTarget],
    changes: Iterable[FileChange | str],
    root_globs: Iterable[str] = ROOT_CONFIG_GLOBS,
) -> AffectedResult:
    """Return the targets affected by ``changes``.

    Raises ``ValueError`` for malformed targets and :class:`UnsafePathError`
    for unsafe changed paths.  Dependency cycles are tolerated: each target
    is affected once.
    """
    target_tuple = tuple(targets)
    by_name = _validate_targets(target_tuple)
    roots = tuple(root_globs)
    paths = _changed_paths(changes)

    if any(_matches(path, roots) for path in paths):
        everything = tuple(sorted(by_name))
        return AffectedResult(direct=everything, affected=everything, root_invalidated=True)

    direct = {
        name
        for name, target in by_name.items()
        if any(_matches(path, target.globs) for path in paths)
    }
    dependents: dict[str, set[str]] = {name: set() for name in by_name}
    for target in by_name.values():
        for dependency in target.dependencies:
            dependents[dependency].add(target.name)

    affected: set[str] = set()
    pending = list(direct)
    while pending:
        name = pending.pop()
        if name not in affected:
            affected.add(name)
            pending.extend(dependents[name])
    return AffectedResult(
        direct=tuple(sorted(direct)),
        affected=tuple(sorted(affected)),
        root_invalidated=False,
    )


def plan_test_batches(
    targets: Iterable[BuildTarget],
    names: Iterable[str],
    capacity: int,
) -> tuple[TestBatch, ...]:
    """Pack the named targets into batches of total weight <= ``capacity``.

    First-fit-decreasing: targets sorted by ``(-weight, name)``, each placed in
    the first batch with room.  Raises ``ValueError`` for a non-positive
    capacity, an unknown name, or a target heavier than ``capacity``.
    """
    if capacity < 1:
        raise ValueError("capacity must be >= 1")
    by_name = _validate_targets(tuple(targets))
    selected = sorted(set(names), key=lambda name: (-_weight(by_name, name), name))
    bins: list[list[str]] = []
    totals: list[int] = []
    for name in selected:
        weight = by_name[name].weight
        if weight > capacity:
            raise ValueError(
                f"target {name!r} weight {weight} exceeds capacity {capacity}"
            )
        for index, total in enumerate(totals):
            if total + weight <= capacity:
                bins[index].append(name)
                totals[index] += weight
                break
        else:
            bins.append([name])
            totals.append(weight)
    return tuple(
        TestBatch(index=index, targets=tuple(sorted(members)), weight=total)
        for index, (members, total) in enumerate(zip(bins, totals))
    )


def _weight(by_name: dict[str, BuildTarget], name: str) -> int:
    if name not in by_name:
        raise ValueError(f"unknown target {name!r}")
    return by_name[name].weight
