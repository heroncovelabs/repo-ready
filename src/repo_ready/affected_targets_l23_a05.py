"""Map parsed diff changes to affected build targets and minimal test batches.

A :class:`TargetSpec` names a build target, the glob patterns of the files it
owns, the targets it depends on, a numeric ``weight`` (cost of running its
tests) and the ``test_command`` used to verify it.

:func:`compute_affected` takes :class:`~repo_ready.diff_hunk_parser_l23_a05.FileChange`
records and returns an :class:`AffectedReport`:

* ``direct`` - targets owning a changed file (old and new side of renames and
  deletions both count);
* ``transitive`` - ``direct`` plus every target that depends, directly or
  indirectly, on a direct target;
* ``invalidated_all`` - true when a root config file (lockfile or global
  build config) changed; every target is then affected.

:func:`plan_test_batches` splits the affected targets into ``batch_count``
batches using a deterministic longest-processing-time rule on ``weight``, so
the heaviest work is spread evenly.

Path traversal (``..`` segments, absolute paths) raises
:class:`UnsafePathError` before any matching happens (fail-closed).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .diff_hunk_parser_l23_a05 import FileChange, UnsafePathError, normalize_repo_path

__all__ = [
    "ROOT_CONFIG_FILES",
    "AffectedReport",
    "TargetSpec",
    "TestBatch",
    "UnsafePathError",
    "compute_affected",
    "glob_to_regex",
    "plan_test_batches",
]

# Changing any of these invalidates every target: they feed all builds.
ROOT_CONFIG_FILES = frozenset(
    {
        "requirements.lock",
        "pyproject.toml",
        "setup.cfg",
        "setup.py",
        "tox.ini",
        "Makefile",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "Cargo.lock",
        "go.sum",
        "WORKSPACE",
        "MODULE.bazel",
    }
)


@dataclass(frozen=True)
class TargetSpec:
    """One build target: owned globs, dependencies, test weight and command."""

    name: str
    globs: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""


@dataclass(frozen=True)
class AffectedReport:
    """Result of mapping changes onto targets.

    ``direct`` and ``transitive`` are sorted tuples of target names.  When
    ``invalidated_all`` is true, ``transitive`` lists every known target.
    ``changed_files`` lists the safe repo paths that were considered.
    """

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    invalidated_all: bool
    changed_files: tuple[str, ...]


@dataclass(frozen=True)
class TestBatch:
    """One batch of targets to verify together."""

    index: int
    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a repo glob into a regex.

    ``**`` matches any number of path segments (including none), ``*`` and
    ``?`` match within one segment.  Patterns must be relative and free of
    ``..`` segments, otherwise :class:`UnsafePathError` is raised.
    """
    if not isinstance(pattern, str):
        raise TypeError("glob pattern must be a string")
    text = pattern.strip().replace("\\", "/")
    if not text:
        raise ValueError("glob pattern must be non-empty")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise UnsafePathError(f"absolute glob rejected: {pattern!r}")
    if ".." in text.split("/"):
        raise UnsafePathError(f"path traversal in glob rejected: {pattern!r}")

    out: list[str] = []
    index = 0
    while index < len(text):
        if text.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif text.startswith("**", index):
            out.append(".*")
            index += 2
        elif text[index] == "*":
            out.append("[^/]*")
            index += 1
        elif text[index] == "?":
            out.append("[^/]")
            index += 1
        else:
            out.append(re.escape(text[index]))
            index += 1
    return re.compile("^" + "".join(out) + "$")


def _safe(path: str) -> str:
    """Re-validate a path; raise :class:`UnsafePathError` on traversal."""
    return normalize_repo_path(path)


def _validate_targets(targets: Iterable[TargetSpec]) -> tuple[TargetSpec, ...]:
    """Check names, dependencies, weights and globs; return targets as a tuple."""
    result = tuple(targets)
    names: set[str] = set()
    for target in result:
        if not target.name:
            raise ValueError("target name must be non-empty")
        if target.name in names:
            raise ValueError(f"duplicate target name {target.name!r}")
        names.add(target.name)
        if isinstance(target.weight, bool) or not isinstance(target.weight, int):
            raise ValueError(f"target {target.name!r} weight must be an integer")
        if target.weight < 1:
            raise ValueError(f"target {target.name!r} weight must be >= 1")
        for pattern in target.globs:
            glob_to_regex(pattern)
    for target in result:
        for dependency in target.depends_on:
            if dependency not in names:
                raise ValueError(
                    f"target {target.name!r} depends on unknown target {dependency!r}"
                )
    return result


def _changed_paths(changes: Iterable[FileChange]) -> tuple[str, ...]:
    """Collect safe old and new paths from every change (both sides count)."""
    paths: set[str] = set()
    for change in changes:
        for raw in (change.old_path, change.new_path):
            if raw is not None:
                paths.add(_safe(raw))
    return tuple(sorted(paths))


def compute_affected(
    targets: Iterable[TargetSpec], changes: Iterable[FileChange]
) -> AffectedReport:
    """Compute direct and transitive affected targets for ``changes``.

    Dependency propagation follows ``depends_on`` edges backwards: a target is
    transitively affected when any of its dependencies is affected.
    """
    specs = _validate_targets(targets)
    paths = _changed_paths(changes)
    names = sorted(spec.name for spec in specs)

    if any(path in ROOT_CONFIG_FILES for path in paths):
        return AffectedReport(
            direct=tuple(names),
            transitive=tuple(names),
            invalidated_all=True,
            changed_files=paths,
        )

    direct = sorted(
        spec.name
        for spec in specs
        if any(glob_to_regex(g).match(path) for g in spec.globs for path in paths)
    )

    dependents: dict[str, set[str]] = {spec.name: set() for spec in specs}
    for spec in specs:
        for dependency in spec.depends_on:
            dependents[dependency].add(spec.name)

    # Breadth-first walk over reverse edges; each target is visited once.
    affected: set[str] = set(direct)
    frontier = list(direct)
    while frontier:
        current = frontier.pop()
        for parent in dependents[current]:
            if parent not in affected:
                affected.add(parent)
                frontier.append(parent)

    return AffectedReport(
        direct=tuple(direct),
        transitive=tuple(sorted(affected)),
        invalidated_all=False,
        changed_files=paths,
    )


def plan_test_batches(
    targets: Iterable[TargetSpec], affected: Iterable[str], batch_count: int
) -> tuple[TestBatch, ...]:
    """Split ``affected`` target names into at most ``batch_count`` batches.

    Targets are placed heaviest first (ties broken by name) onto the batch with
    the smallest running weight (ties broken by batch index), which is a
    deterministic longest-processing-time rule.  Empty batches are dropped, so
    fewer than ``batch_count`` batches may be returned.  Unknown names raise
    :class:`ValueError`; ``batch_count`` must be a positive integer.
    """
    if isinstance(batch_count, bool) or not isinstance(batch_count, int):
        raise ValueError("batch_count must be an integer")
    if batch_count < 1:
        raise ValueError("batch_count must be >= 1")
    specs = {spec.name: spec for spec in _validate_targets(targets)}
    names = sorted(set(affected))
    for name in names:
        if name not in specs:
            raise ValueError(f"unknown affected target {name!r}")
    if not names:
        return ()

    ordered = sorted(names, key=lambda name: (-specs[name].weight, name))
    buckets: list[list[str]] = [[] for _ in range(batch_count)]
    loads = [0] * batch_count
    for name in ordered:
        slot = min(range(batch_count), key=lambda i: (loads[i], i))
        buckets[slot].append(name)
        loads[slot] += specs[name].weight

    batches = []
    for bucket, load in zip(buckets, loads):
        if not bucket:
            continue
        members = tuple(sorted(bucket))
        commands = tuple(
            specs[name].test_command for name in members if specs[name].test_command
        )
        batches.append(
            TestBatch(index=len(batches), targets=members, weight=load, commands=commands)
        )
    return tuple(batches)
