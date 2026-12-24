"""Map parsed diff changes to affected build targets and minimal test batches.

A :class:`TargetSpec` names a build target, the glob patterns of the files it
owns, its direct dependencies and a ``weight`` (relative test cost).  Given the
:class:`~repo_ready.diff_hunk_parser_l23_c05.FileChange` records of a diff,
:func:`compute_impact` returns an :class:`ImpactReport` with:

* ``direct``: targets owning a changed path (or the old path of a rename);
* ``transitive``: direct targets plus every target that depends on one of them,
  directly or indirectly;
* ``all_targets``: true when a root-config file (lockfile, global config) changed,
  in which case every target is affected;
* ``batches``: the affected targets split into ``batch_count`` deterministic
  batches, balanced by weight (heaviest first, to the lightest batch so far).

Glob syntax: ``*`` and ``?`` do not cross ``/``; ``**`` matches any number of
path segments (``**/x`` also matches a top-level ``x``).  Unsafe paths raise
:class:`~repo_ready.diff_hunk_parser_l23_c05.UnsafePathError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .diff_hunk_parser_l23_c05 import (
    FileChange,
    UnsafePathError,
    validate_repo_path,
)

__all__ = [
    "ImpactReport",
    "ROOT_CONFIG_PATTERNS",
    "TargetSpec",
    "compile_glob",
    "compute_impact",
    "glob_matches",
    "plan_batches",
    "transitive_dependents",
]

# Files whose change can affect every target (global lockfiles and configs).
ROOT_CONFIG_PATTERNS: tuple[str, ...] = (
    "*.lock",
    "requirements*.txt",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "Makefile",
    "*.lock.json",
    ".github/workflows/*",
)


@dataclass(frozen=True)
class TargetSpec:
    """A build target: owned glob patterns, direct dependencies and test weight."""

    name: str
    patterns: tuple[str, ...]
    dependencies: tuple[str, ...] = ()
    weight: int = 1


@dataclass(frozen=True)
class ImpactReport:
    """Result of :func:`compute_impact`; all tuples are sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    all_targets: bool
    batches: tuple[tuple[str, ...], ...]


def compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a repo-relative glob into an anchored regular expression."""
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("glob pattern must be a non-empty string")
    pieces: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            pieces.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            pieces.append(".*")
            index += 2
        elif pattern[index] == "*":
            pieces.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            pieces.append("[^/]")
            index += 1
        else:
            pieces.append(re.escape(pattern[index]))
            index += 1
    return re.compile("".join(pieces) + r"\Z")


def glob_matches(pattern: str, path: str) -> bool:
    """Return True when the normalised repo-relative ``path`` matches ``pattern``."""
    return compile_glob(pattern).match(validate_repo_path(path)) is not None


def _validate_targets(targets: Iterable[TargetSpec]) -> dict[str, TargetSpec]:
    by_name: dict[str, TargetSpec] = {}
    for target in targets:
        if not isinstance(target.name, str) or not target.name:
            raise ValueError("target name must be a non-empty string")
        if target.name in by_name:
            raise ValueError(f"duplicate target name {target.name!r}")
        if isinstance(target.weight, bool) or not isinstance(target.weight, int) or target.weight < 1:
            raise ValueError(f"target {target.name!r} weight must be a positive integer")
        for pattern in target.patterns:
            compile_glob(pattern)
        by_name[target.name] = target
    for target in by_name.values():
        for dependency in target.dependencies:
            if dependency not in by_name:
                raise ValueError(
                    f"target {target.name!r} depends on unknown target {dependency!r}"
                )
    return by_name


def transitive_dependents(targets: Iterable[TargetSpec], seeds: Iterable[str]) -> tuple[str, ...]:
    """Return sorted ``seeds`` plus every target depending on them, directly or not."""
    by_name = _validate_targets(targets)
    reverse: dict[str, set[str]] = {name: set() for name in by_name}
    for target in by_name.values():
        for dependency in target.dependencies:
            reverse[dependency].add(target.name)
    pending = list(seeds)
    found: set[str] = set()
    while pending:
        name = pending.pop()
        if name not in by_name:
            raise ValueError(f"unknown target {name!r}")
        if name not in found:
            found.add(name)
            pending.extend(reverse[name])
    return tuple(sorted(found))


def plan_batches(targets: Iterable[TargetSpec], names: Iterable[str], batch_count: int) -> tuple[tuple[str, ...], ...]:
    """Split ``names`` into ``batch_count`` batches balanced by target weight.

    Targets are placed heaviest first (ties by name) into the batch with the
    smallest total weight (ties by lowest batch index).  Empty batches are
    dropped, so the result has at most ``len(names)`` batches.
    """
    if isinstance(batch_count, bool) or not isinstance(batch_count, int) or batch_count < 1:
        raise ValueError("batch_count must be a positive integer")
    by_name = _validate_targets(targets)
    selected = sorted(set(names))
    for name in selected:
        if name not in by_name:
            raise ValueError(f"unknown target {name!r}")
    ordered = sorted(selected, key=lambda name: (-by_name[name].weight, name))
    bins: list[list[str]] = [[] for _ in range(batch_count)]
    loads = [0] * batch_count
    for name in ordered:
        slot = min(range(batch_count), key=lambda i: (loads[i], i))
        bins[slot].append(name)
        loads[slot] += by_name[name].weight
    return tuple(tuple(sorted(batch)) for batch in bins if batch)


def _changed_paths(changes: Iterable[FileChange]) -> list[str]:
    """Collect every safe path touched by ``changes`` (rename sources included)."""
    paths: list[str] = []
    for change in changes:
        paths.append(validate_repo_path(change.path))
        if change.old_path:
            paths.append(validate_repo_path(change.old_path))
    return paths


def _is_root_config(path: str) -> bool:
    return any(glob_matches(pattern, path) for pattern in ROOT_CONFIG_PATTERNS)


def compute_impact(
    targets: Iterable[TargetSpec],
    changes: Iterable[FileChange],
    batch_count: int = 1,
) -> ImpactReport:
    """Compute direct, transitive and batched impact of ``changes``.

    If any changed path (or rename source) matches :data:`ROOT_CONFIG_PATTERNS`,
    every target is affected and ``all_targets`` is true.  Otherwise a target is
    direct when one of its patterns matches a changed path, and transitive when
    it is direct or depends on a direct target.  Unsafe paths raise
    :class:`UnsafePathError` before any result is produced.
    """
    target_list = list(targets)
    by_name = _validate_targets(target_list)
    paths = _changed_paths(changes)

    if any(_is_root_config(path) for path in paths):
        all_targets = True
        direct = tuple(sorted(by_name))
        transitive = direct
    else:
        all_targets = False
        matched: set[str] = set()
        for name, target in by_name.items():
            for pattern in target.patterns:
                if any(glob_matches(pattern, path) for path in paths):
                    matched.add(name)
                    break
        direct = tuple(sorted(matched))
        transitive = transitive_dependents(target_list, direct)

    batches = plan_batches(target_list, transitive, batch_count)
    return ImpactReport(
        direct=direct,
        transitive=transitive,
        all_targets=all_targets,
        batches=batches,
    )
