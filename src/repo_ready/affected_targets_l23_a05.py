"""Map parsed diff files to affected build targets and a minimal test plan.

A :class:`BuildTarget` owns the files matched by its glob ``patterns``, lists
the names of the targets it ``depends_on`` and carries a positive integer
``weight`` and a ``test_command``.

:func:`compute_affected` takes :class:`~repo_ready.diff_hunk_parser_l23_a05.FileChange`
records (or plain repo-relative paths) and returns:

* ``direct``: targets owning a changed path (old and new side of renames and
  deletions both count);
* ``affected``: ``direct`` plus every target that transitively depends on one;
* ``invalidate_all``: true when a changed path matches a root-config pattern
  (global lockfiles or configs), in which case every target is affected.

Glob syntax: ``*`` and ``?`` do not cross ``/``; ``**`` as a whole segment
matches zero or more directories.  Changed paths are validated fail-closed by
:func:`~repo_ready.diff_hunk_parser_l23_a05.validate_repo_path`.

:func:`plan_test_batches` packs the affected targets into batches of at most
``capacity`` total weight using first-fit decreasing, so the same input always
yields the same batches.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .diff_hunk_parser_l23_a05 import FileChange, validate_repo_path

__all__ = [
    "AffectedPlan",
    "BuildTarget",
    "DEFAULT_ROOT_CONFIG_PATTERNS",
    "TargetGraphError",
    "TestBatch",
    "compute_affected",
    "glob_to_regex",
    "match_glob",
    "plan_test_batches",
]

# Files whose change can affect every target (lockfiles and global configs).
DEFAULT_ROOT_CONFIG_PATTERNS: tuple[str, ...] = (
    "requirements*.lock",
    "requirements.lock",
    "pyproject.toml",
    "setup.cfg",
    "poetry.lock",
    "package-lock.json",
    "yarn.lock",
    "Cargo.lock",
    "go.sum",
    "Makefile",
)


class TargetGraphError(ValueError):
    """Raised for malformed target definitions or dependency graphs."""


@dataclass(frozen=True)
class BuildTarget:
    """A build target: owned file globs, dependencies, weight and test command."""

    name: str
    patterns: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""


@dataclass(frozen=True)
class AffectedPlan:
    """Result of :func:`compute_affected`; all tuples are sorted by name."""

    direct: tuple[str, ...]
    affected: tuple[str, ...]
    invalidate_all: bool
    changed_paths: tuple[str, ...]


@dataclass(frozen=True)
class TestBatch:
    """One batch of targets whose combined weight fits the capacity."""

    index: int
    targets: tuple[str, ...]
    total_weight: int
    commands: tuple[str, ...]


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a repo glob ``pattern`` into an anchored regular expression."""
    if not isinstance(pattern, str) or not pattern.strip():
        raise TargetGraphError("glob pattern must be a non-empty string")
    segments = pattern.replace("\\", "/").split("/")
    parts: list[str] = []
    for position, segment in enumerate(segments):
        last = position == len(segments) - 1
        if segment == "**":
            # "**" as a whole segment: zero or more directories.
            # A trailing "**" matches everything below the prefix.
            parts.append(".*" if last else "(?:.*/)?")
            continue
        body = []
        for char in segment:
            if char == "*":
                body.append("[^/]*")
            elif char == "?":
                body.append("[^/]")
            else:
                body.append(re.escape(char))
        parts.append("".join(body) + ("" if last else "/"))
    return re.compile("^" + "".join(parts) + "$")


def match_glob(pattern: str, path: str) -> bool:
    """Return True when the normalised ``path`` matches ``pattern``."""
    return glob_to_regex(pattern).match(path) is not None


def _changed_paths(changes: Iterable[object]) -> tuple[str, ...]:
    """Collect validated old and new paths from records or plain strings."""
    found: set[str] = set()
    for change in changes:
        if isinstance(change, FileChange):
            candidates = (change.old_path, change.new_path)
        elif isinstance(change, str):
            candidates = (change,)
        else:
            raise TypeError(f"unsupported change record: {change!r}")
        for raw in candidates:
            if raw is not None:
                found.add(validate_repo_path(raw))
    return tuple(sorted(found))


def _validate_graph(targets: Mapping[str, BuildTarget]) -> None:
    for target in targets.values():
        if target.weight < 1 or isinstance(target.weight, bool):
            raise TargetGraphError(f"target {target.name!r} weight must be >= 1")
        for dependency in target.depends_on:
            if dependency not in targets:
                raise TargetGraphError(
                    f"target {target.name!r} depends on unknown target {dependency!r}"
                )


def _cycle_check(targets: Mapping[str, BuildTarget]) -> None:
    """Reject dependency cycles (a target depending on itself, directly or not)."""
    state: dict[str, int] = {}

    def visit(name: str, trail: list[str]) -> None:
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            cycle = trail[trail.index(name):] + [name]
            raise TargetGraphError("dependency cycle: " + " -> ".join(cycle))
        state[name] = 1
        for dependency in targets[name].depends_on:
            visit(dependency, trail + [name])
        state[name] = 2

    for name in sorted(targets):
        visit(name, [])


def compute_affected(
    targets: Iterable[BuildTarget],
    changes: Iterable[object],
    root_config_patterns: Iterable[str] = DEFAULT_ROOT_CONFIG_PATTERNS,
) -> AffectedPlan:
    """Return the :class:`AffectedPlan` for ``changes`` over ``targets``.

    ``changes`` may hold :class:`FileChange` records or plain paths.  Unsafe
    paths raise :class:`~repo_ready.diff_hunk_parser_l23_a05.UnsafePathError`.
    If any changed path matches a root-config pattern, every target is
    affected.  Unknown dependencies, duplicate names and cycles raise
    :class:`TargetGraphError`.
    """
    by_name: dict[str, BuildTarget] = {}
    for target in targets:
        if not target.name:
            raise TargetGraphError("target name must be non-empty")
        if target.name in by_name:
            raise TargetGraphError(f"duplicate target name {target.name!r}")
        by_name[target.name] = target
    _validate_graph(by_name)
    _cycle_check(by_name)

    paths = _changed_paths(changes)
    root_patterns = tuple(root_config_patterns)
    invalidate_all = any(
        match_glob(pattern, path) for pattern in root_patterns for path in paths
    )

    if invalidate_all:
        direct: set[str] = set(by_name)
    else:
        direct = {
            name
            for name, target in by_name.items()
            if any(match_glob(pattern, path) for pattern in target.patterns for path in paths)
        }

    dependents: dict[str, set[str]] = {name: set() for name in by_name}
    for name, target in by_name.items():
        for dependency in target.depends_on:
            dependents[dependency].add(name)

    affected: set[str] = set()
    pending = list(direct)
    while pending:
        name = pending.pop()
        if name not in affected:
            affected.add(name)
            pending.extend(dependents[name])

    return AffectedPlan(
        direct=tuple(sorted(direct)),
        affected=tuple(sorted(affected)),
        invalidate_all=invalidate_all,
        changed_paths=paths,
    )


def plan_test_batches(
    targets: Iterable[BuildTarget],
    affected: Iterable[str],
    capacity: int,
) -> tuple[TestBatch, ...]:
    """Pack ``affected`` targets into weight-bounded batches, deterministically.

    Uses first-fit decreasing: targets are ordered by ``(-weight, name)`` and
    each goes into the first batch whose total weight stays within
    ``capacity``.  A target heavier than ``capacity`` raises
    :class:`TargetGraphError`.  ``capacity`` must be a positive integer.
    Unknown affected names raise :class:`TargetGraphError`.
    """
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
        raise TargetGraphError("capacity must be a positive integer")
    by_name = {target.name: target for target in targets}
    names = sorted(set(affected))
    for name in names:
        if name not in by_name:
            raise TargetGraphError(f"unknown affected target {name!r}")
    ordered = sorted(names, key=lambda name: (-by_name[name].weight, name))

    bins: list[list[str]] = []
    totals: list[int] = []
    for name in ordered:
        weight = by_name[name].weight
        if weight > capacity:
            raise TargetGraphError(
                f"target {name!r} weight {weight} exceeds capacity {capacity}"
            )
        for position, total in enumerate(totals):
            if total + weight <= capacity:
                bins[position].append(name)
                totals[position] += weight
                break
        else:
            bins.append([name])
            totals.append(weight)

    batches = []
    for index, members in enumerate(bins):
        members_sorted = tuple(sorted(members))
        batches.append(
            TestBatch(
                index=index,
                targets=members_sorted,
                total_weight=totals[index],
                commands=tuple(
                    by_name[name].test_command for name in members_sorted if by_name[name].test_command
                ),
            )
        )
    return tuple(batches)
