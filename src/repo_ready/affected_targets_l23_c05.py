"""Map parsed diff changes to affected build targets and minimal test batches.

A :class:`BuildTarget` owns the files matched by its ``globs`` and lists the
names of the targets it ``depends_on``.  :func:`compute_impact` takes the
:class:`~repo_ready.diff_hunk_parser_l23_c05.FileChange` records from a diff and:

* validates every changed path (absolute or ``..`` paths raise
  :class:`~repo_ready.diff_hunk_parser_l23_c05.PathTraversalError`);
* if any changed path matches a root-config pattern (``ROOT_CONFIG_PATTERNS``
  by default, such as lockfiles and ``pyproject.toml``), invalidates every
  target;
* otherwise finds the *direct* targets whose globs own a changed file, then
  adds every target that transitively depends on a direct target.

Glob syntax: ``*`` and ``?`` match within one path segment, ``**`` as a whole
segment matches zero or more directories, and all other characters are literal.
Renames contribute both their old and new paths; deletions contribute their path.

:func:`plan_test_batches` packs the affected targets into at most ``max_batches``
batches using longest-processing-time-first on target ``weight``, so the
heaviest targets are spread across batches.  The result is deterministic: ties
break on target name, and batch contents are sorted.

Malformed targets (empty or duplicate names, unknown or cyclic dependencies,
non-positive weights, unsafe globs) raise ``ValueError`` (``TargetGraphError``
for cycles).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .diff_hunk_parser_l23_c05 import FileChange, PathTraversalError, validate_repo_path

__all__ = [
    "ROOT_CONFIG_PATTERNS",
    "BuildTarget",
    "ImpactReport",
    "TargetGraphError",
    "TestBatch",
    "compute_impact",
    "glob_matches",
    "plan_test_batches",
]

ROOT_CONFIG_PATTERNS: tuple[str, ...] = ("*.lock", "pyproject.toml", "setup.cfg", "tox.ini")


class TargetGraphError(ValueError):
    """Raised when the target dependency graph contains a cycle."""


@dataclass(frozen=True)
class BuildTarget:
    """A build target: the globs of files it owns, its dependencies and cost."""

    name: str
    globs: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""


@dataclass(frozen=True)
class ImpactReport:
    """Result of mapping a diff onto the target graph.

    ``direct_targets`` owns a changed file; ``affected_targets`` adds all
    transitive dependents (and every target when ``root_invalidated``).
    ``unowned_paths`` are changed files that no target claims.
    """

    changed_paths: tuple[str, ...]
    direct_targets: tuple[str, ...]
    affected_targets: tuple[str, ...]
    root_invalidated: bool
    unowned_paths: tuple[str, ...]


@dataclass(frozen=True)
class TestBatch:
    """One batch of targets to test together, with its total weight and commands."""

    index: int
    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


def _segment_regex(segment: str) -> str:
    out = []
    for char in segment:
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(char))
    return "".join(out)


def _glob_regex(pattern: str) -> re.Pattern[str]:
    if not isinstance(pattern, str) or pattern == "":
        raise ValueError("glob pattern must be a non-empty string")
    if pattern.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", pattern):
        raise PathTraversalError(f"absolute glob rejected: {pattern!r}")
    segments = pattern.replace("\\", "/").split("/")
    if ".." in segments:
        raise PathTraversalError(f"path traversal in glob rejected: {pattern!r}")
    segments = [seg for seg in segments if seg not in ("", ".")]
    if not segments:
        raise ValueError(f"glob pattern has no components: {pattern!r}")
    out = []
    last = len(segments) - 1
    for position, segment in enumerate(segments):
        if segment == "**":
            out.append(".*" if position == last else "(?:[^/]+/)*")
        else:
            out.append(_segment_regex(segment) + ("" if position == last else "/"))
    return re.compile("".join(out))


def glob_matches(path: str, pattern: str) -> bool:
    """Return True when the repo-relative ``path`` matches ``pattern``."""
    safe = validate_repo_path(path)
    return _glob_regex(pattern).fullmatch(safe) is not None


def _validate_targets(targets: Iterable[BuildTarget]) -> dict[str, BuildTarget]:
    by_name: dict[str, BuildTarget] = {}
    for target in targets:
        if not isinstance(target.name, str) or not target.name:
            raise ValueError("target name must be a non-empty string")
        if target.name in by_name:
            raise ValueError(f"duplicate target name {target.name!r}")
        if isinstance(target.weight, bool) or not isinstance(target.weight, int) or target.weight < 1:
            raise ValueError(f"target {target.name!r} weight must be a positive integer")
        if not target.globs:
            raise ValueError(f"target {target.name!r} has no globs")
        for pattern in target.globs:
            _glob_regex(pattern)
        by_name[target.name] = target
    for target in by_name.values():
        for dependency in target.depends_on:
            if dependency not in by_name:
                raise ValueError(f"target {target.name!r} depends on unknown target {dependency!r}")
    _check_acyclic(by_name)
    return by_name


def _check_acyclic(by_name: Mapping[str, BuildTarget]) -> None:
    done: set[str] = set()
    for root in sorted(by_name):
        if root in done:
            continue
        stack = [root]
        on_stack = {root}
        iterators = [iter(sorted(set(by_name[root].depends_on)))]
        while iterators:
            dependency = next(iterators[-1], None)
            if dependency is None:
                iterators.pop()
                finished = stack.pop()
                on_stack.discard(finished)
                done.add(finished)
            elif dependency in on_stack:
                cycle = tuple(stack[stack.index(dependency) :]) + (dependency,)
                raise TargetGraphError("dependency cycle: " + " -> ".join(cycle))
            elif dependency not in done:
                stack.append(dependency)
                on_stack.add(dependency)
                iterators.append(iter(sorted(set(by_name[dependency].depends_on))))


def _changed_paths(changes: Iterable[FileChange]) -> tuple[str, ...]:
    paths: set[str] = set()
    for change in changes:
        if not isinstance(change, FileChange):
            raise TypeError("changes must be FileChange instances")
        for raw in change.touched_paths:
            paths.add(validate_repo_path(raw))
    return tuple(sorted(paths))


def compute_impact(
    targets: Iterable[BuildTarget],
    changes: Iterable[FileChange],
    root_patterns: Iterable[str] = ROOT_CONFIG_PATTERNS,
) -> ImpactReport:
    """Return the :class:`ImpactReport` for ``changes`` against ``targets``."""
    by_name = _validate_targets(targets)
    changed = _changed_paths(changes)
    roots = tuple(root_patterns)
    for pattern in roots:
        _glob_regex(pattern)

    root_invalidated = any(glob_matches(path, pattern) for path in changed for pattern in roots)

    direct: set[str] = set()
    unowned: list[str] = []
    for path in changed:
        owners = [name for name in by_name if any(glob_matches(path, g) for g in by_name[name].globs)]
        if owners:
            direct.update(owners)
        else:
            unowned.append(path)

    if root_invalidated:
        affected = set(by_name)
    else:
        dependents: dict[str, set[str]] = {name: set() for name in by_name}
        for name, target in by_name.items():
            for dependency in target.depends_on:
                dependents[dependency].add(name)
        affected = set()
        pending = list(direct)
        while pending:
            name = pending.pop()
            if name not in affected:
                affected.add(name)
                pending.extend(dependents[name])

    return ImpactReport(
        changed_paths=changed,
        direct_targets=tuple(sorted(direct)),
        affected_targets=tuple(sorted(affected)),
        root_invalidated=root_invalidated,
        unowned_paths=tuple(sorted(unowned)),
    )


def plan_test_batches(
    targets: Iterable[BuildTarget],
    affected: Iterable[str],
    max_batches: int,
) -> tuple[TestBatch, ...]:
    """Pack ``affected`` target names into at most ``max_batches`` weighted batches.

    Targets are placed heaviest first (ties by name) into the batch with the
    lowest total weight (ties by batch index).  Empty ``affected`` gives ``()``.
    Unknown names and a non-positive or non-integer ``max_batches`` raise
    ``ValueError``.
    """
    if isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches < 1:
        raise ValueError("max_batches must be a positive integer")
    by_name = _validate_targets(targets)
    names = set(affected)
    for name in names:
        if name not in by_name:
            raise ValueError(f"unknown affected target {name!r}")
    if not names:
        return ()

    ordered = sorted(names, key=lambda name: (-by_name[name].weight, name))
    bin_count = min(max_batches, len(ordered))
    bins: list[list[str]] = [[] for _ in range(bin_count)]
    totals = [0] * bin_count
    for name in ordered:
        slot = min(range(bin_count), key=lambda i: (totals[i], i))
        bins[slot].append(name)
        totals[slot] += by_name[name].weight

    batches = []
    for index, members in enumerate(bins):
        members = sorted(members)
        commands: list[str] = []
        for name in members:
            command = by_name[name].test_command
            if command and command not in commands:
                commands.append(command)
        batches.append(
            TestBatch(
                index=index,
                targets=tuple(members),
                weight=totals[index],
                commands=tuple(commands),
            )
        )
    return tuple(batches)
