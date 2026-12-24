"""Map changed files to affected build targets and a minimal test plan.

A :class:`BuildTarget` owns a set of glob patterns (``**`` matches any number
of path segments, ``*`` and ``?`` do not cross ``/``) and lists the targets it
depends on.  :func:`compute_impact` takes the changed files (plain paths or
:class:`~repo_ready.diff_hunk_parser_l23_b05.FileChange` records):

* a changed file matching a target's globs makes that target *direct*;
* every target that transitively depends on an affected target is also
  affected (*transitive* closure over reverse dependencies);
* changing a root-config file listed in ``global_files`` invalidates every
  target at once.

:func:`plan_test_batches` packs the affected targets into batches whose total
weight stays within a capacity, deterministically (heaviest first, then by
name).  Paths that are absolute or contain ``..`` raise
:class:`PathTraversalError` before any matching happens (fail-closed).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .diff_hunk_parser_l23_b05 import FileChange, UnsafePathError, validate_repo_path

__all__ = [
    "DEFAULT_GLOBAL_FILES",
    "AffectedReport",
    "BuildTarget",
    "PathTraversalError",
    "TestBatch",
    "compute_impact",
    "glob_to_regex",
    "plan_test_batches",
]

DEFAULT_GLOBAL_FILES: tuple[str, ...] = ("requirements.lock", "pyproject.toml")


class PathTraversalError(UnsafePathError):
    """Raised for changed-file paths that are absolute or contain ``..``."""


@dataclass(frozen=True)
class BuildTarget:
    """A build/test target: owned globs, direct dependencies, weight and command."""

    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""


@dataclass(frozen=True)
class TestBatch:
    """One batch of targets to run together, with its total weight."""

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


@dataclass(frozen=True)
class AffectedReport:
    """Result of :func:`compute_impact`; every tuple is sorted by name.

    ``direct`` are targets whose globs matched a changed file, ``affected`` is
    the full set including transitive dependents, and ``invalidated_all`` is
    true when a global config file changed (then ``affected`` holds every
    target).
    """

    direct: tuple[str, ...]
    affected: tuple[str, ...]
    invalidated_all: bool


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a repo glob into an anchored regular expression.

    ``**/`` matches zero or more leading directories, ``**`` matches anything
    including ``/``, ``*`` and ``?`` match within one segment.  Empty patterns
    and patterns with ``..`` or absolute roots are rejected.
    """
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("glob pattern must be a non-empty string")
    if pattern.startswith("/") or ".." in pattern.split("/"):
        raise PathTraversalError(f"unsafe glob pattern: {pattern!r}")
    out = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            out.append(".*")
            index += 2
        elif pattern[index] == "*":
            out.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            out.append("[^/]")
            index += 1
        else:
            out.append(re.escape(pattern[index]))
            index += 1
    return re.compile("^" + "".join(out) + "$")


def _normalize_changed(item: object) -> set[str]:
    """Return the safe repo paths touched by a str or FileChange.

    A rename touches both its old and new path, so both are returned.
    """
    if isinstance(item, FileChange):
        raws = [item.path] + ([item.old_path] if item.old_path else [])
    elif isinstance(item, str):
        raws = [item]
    else:
        raise TypeError("changed files must be str or FileChange")
    result: set[str] = set()
    for raw in raws:
        text = raw.replace("\\", "/")
        if text.startswith("/") or ".." in text.split("/"):
            raise PathTraversalError(f"path traversal rejected: {raw!r}")
        result.add(validate_repo_path(text))
    return result


def _validate_graph(targets: Iterable[BuildTarget]) -> dict[str, BuildTarget]:
    """Index targets by name, checking names, weights, dependencies and cycles."""
    by_name: dict[str, BuildTarget] = {}
    for target in targets:
        if not target.name:
            raise ValueError("target name must be non-empty")
        if target.name in by_name:
            raise ValueError(f"duplicate target name {target.name!r}")
        if isinstance(target.weight, bool) or not isinstance(target.weight, int) or target.weight < 1:
            raise ValueError(f"target {target.name!r} weight must be an integer >= 1")
        for pattern in target.globs:
            glob_to_regex(pattern)
        by_name[target.name] = target
    for target in by_name.values():
        for dep in target.deps:
            if dep not in by_name:
                raise ValueError(f"target {target.name!r} depends on unknown target {dep!r}")
    _check_acyclic(by_name)
    return by_name


def _check_acyclic(by_name: dict[str, BuildTarget]) -> None:
    """Raise ``ValueError`` naming a cycle if the dependency graph has one."""
    state: dict[str, int] = {}

    def visit(name: str, trail: list[str]) -> None:
        state[name] = 1
        trail.append(name)
        for dep in sorted(set(by_name[name].deps)):
            if state.get(dep) == 1:
                cycle = trail[trail.index(dep):] + [dep]
                raise ValueError("dependency cycle: " + " -> ".join(cycle))
            if dep not in state:
                visit(dep, trail)
        trail.pop()
        state[name] = 2

    for name in sorted(by_name):
        if name not in state:
            visit(name, [])


def compute_impact(
    targets: Iterable[BuildTarget],
    changed_files: Iterable[object],
    global_files: Iterable[str] = DEFAULT_GLOBAL_FILES,
) -> AffectedReport:
    """Return the :class:`AffectedReport` for ``changed_files``.

    ``changed_files`` may contain strings or :class:`FileChange` objects.  If
    any changed path equals one of ``global_files`` every target is affected
    and ``invalidated_all`` is true.  Unsafe paths raise
    :class:`PathTraversalError`.
    """
    by_name = _validate_graph(targets)
    globals_set: set[str] = set()
    for item in global_files:
        globals_set |= _normalize_changed(item)
    changed_set: set[str] = set()
    for item in changed_files:
        changed_set |= _normalize_changed(item)
    changed = sorted(changed_set)

    if any(path in globals_set for path in changed):
        everything = tuple(sorted(by_name))
        return AffectedReport(direct=everything, affected=everything, invalidated_all=True)

    compiled = {
        name: [glob_to_regex(pattern) for pattern in target.globs]
        for name, target in by_name.items()
    }
    direct = {
        name
        for name, regexes in compiled.items()
        for path in changed
        if any(regex.match(path) for regex in regexes)
    }

    dependents: dict[str, set[str]] = {name: set() for name in by_name}
    for name, target in by_name.items():
        for dep in target.deps:
            dependents[dep].add(name)

    affected: set[str] = set()
    pending = list(direct)
    while pending:
        name = pending.pop()
        if name in affected:
            continue
        affected.add(name)
        pending.extend(dependents[name])

    return AffectedReport(
        direct=tuple(sorted(direct)),
        affected=tuple(sorted(affected)),
        invalidated_all=False,
    )


def plan_test_batches(
    targets: Iterable[BuildTarget],
    affected: Iterable[str],
    capacity: int,
) -> tuple[TestBatch, ...]:
    """Pack ``affected`` target names into weight-bounded batches.

    Targets are taken heaviest first (ties broken by name) and each goes into
    the first existing batch it fits in, else a new batch is opened.  A target
    heavier than ``capacity`` gets a batch of its own.  Unknown names raise
    ``ValueError``; ``capacity`` must be an integer >= 1.  The output is
    deterministic: batches are ordered by creation and their targets by name.
    """
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
        raise ValueError("capacity must be an integer >= 1")
    by_name = _validate_graph(targets)
    names = set(affected)
    for name in names:
        if name not in by_name:
            raise ValueError(f"unknown affected target {name!r}")

    ordered = sorted(names, key=lambda n: (-by_name[n].weight, n))
    bins: list[list[str]] = []
    totals: list[int] = []
    for name in ordered:
        weight = by_name[name].weight
        for position, total in enumerate(totals):
            if total + weight <= capacity:
                bins[position].append(name)
                totals[position] += weight
                break
        else:
            bins.append([name])
            totals.append(weight)

    batches = []
    for members, total in zip(bins, totals):
        members.sort()
        commands = tuple(
            by_name[m].test_command for m in members if by_name[m].test_command
        )
        batches.append(TestBatch(targets=tuple(members), weight=total, commands=commands))
    return tuple(batches)
