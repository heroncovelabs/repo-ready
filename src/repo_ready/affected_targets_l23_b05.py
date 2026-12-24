"""Map parsed diff file changes to affected build targets and test batches.

A :class:`Target` owns files matched by glob ``patterns`` and lists the names
of the targets it ``depends_on``.  :func:`compute_affected` takes the
:class:`~repo_ready.diff_hunk_parser_l23_b05.FileChange` records produced by
``parse_diff`` and returns:

* ``direct``: targets owning a changed path (old and new side of renames and
  deletions both count);
* ``transitive``: direct targets plus every target that depends on one of
  them, directly or indirectly;
* ``invalidated_all``: True when a change touches a root configuration path
  (lockfiles, global config).  Then every target is affected.
* ``batches``: a deterministic test plan.  Affected targets are packed into
  batches whose total ``weight`` does not exceed ``max_batch_weight``
  (first-fit decreasing, ties broken by name).

Glob syntax: ``*`` and ``?`` do not cross ``/``; ``**`` matches any number of
whole path segments (including none).  Paths are validated with
``validate_repo_path``; traversal or absolute paths raise ``UnsafePathError``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .diff_hunk_parser_l23_b05 import FileChange, validate_repo_path

__all__ = [
    "AffectedReport",
    "Batch",
    "DEFAULT_ROOT_PATTERNS",
    "Target",
    "TargetGraphError",
    "compute_affected",
    "glob_to_regex",
    "match_glob",
]

DEFAULT_ROOT_PATTERNS: tuple[str, ...] = (
    "*.lock",
    "*.lock.json",
    "requirements*.txt",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "Makefile",
    "tox.ini",
    "package.json",
    ".github/workflows/**",
)


class TargetGraphError(ValueError):
    """Raised when targets are duplicated, misspelled or cyclic."""


@dataclass(frozen=True)
class Target:
    """A build target: glob ``patterns`` for owned files, dependencies, weight."""

    name: str
    patterns: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""


@dataclass(frozen=True)
class Batch:
    """One test-plan batch: target names run together and their total weight."""

    targets: tuple[str, ...]
    weight: int


@dataclass(frozen=True)
class AffectedReport:
    """Result of :func:`compute_affected`."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    invalidated_all: bool
    batches: tuple[Batch, ...]
    commands: tuple[str, ...]


_SEGMENT_CHARS = {"*": "[^/]*", "?": "[^/]"}


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a repo glob into an anchored regex (see module docstring)."""
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("glob pattern must be a non-empty string")
    out: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**", index):
            if index + 2 < len(pattern) and pattern[index + 2] == "/":
                out.append("(?:.*/)?")
                index += 3
            else:
                out.append(".*")
                index += 2
            continue
        char = pattern[index]
        out.append(_SEGMENT_CHARS.get(char, re.escape(char)))
        index += 1
    return re.compile("^" + "".join(out) + "$")


def match_glob(pattern: str, path: str) -> bool:
    """Return True when the normalized ``path`` matches ``pattern``."""
    return glob_to_regex(pattern).match(validate_repo_path(path)) is not None


def _validate_targets(targets: Iterable[Target]) -> dict[str, Target]:
    by_name: dict[str, Target] = {}
    for target in targets:
        if not target.name:
            raise TargetGraphError("target name must be non-empty")
        if target.name in by_name:
            raise TargetGraphError(f"duplicate target {target.name!r}")
        if target.weight < 1:
            raise TargetGraphError(f"target {target.name!r} weight must be >= 1")
        for pattern in target.patterns:
            glob_to_regex(pattern)
        by_name[target.name] = target
    for target in by_name.values():
        for dependency in target.depends_on:
            if dependency not in by_name:
                raise TargetGraphError(
                    f"target {target.name!r} depends on unknown target {dependency!r}"
                )
    _check_acyclic(by_name)
    return by_name


def _check_acyclic(by_name: dict[str, Target]) -> None:
    state: dict[str, int] = {}  # 1 = visiting, 2 = done

    def visit(name: str, trail: list[str]) -> None:
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            cycle = trail[trail.index(name) :] + [name]
            raise TargetGraphError("dependency cycle: " + " -> ".join(cycle))
        state[name] = 1
        for dependency in by_name[name].depends_on:
            visit(dependency, trail + [name])
        state[name] = 2

    for name in sorted(by_name):
        visit(name, [])


def _pack(by_name: dict[str, Target], names: list[str], limit: int) -> tuple[Batch, ...]:
    """First-fit decreasing packing of ``names`` into weight-bounded batches."""
    ordered = sorted(names, key=lambda n: (-by_name[n].weight, n))
    bins: list[list[str]] = []
    weights: list[int] = []
    for name in ordered:
        weight = by_name[name].weight
        for position, used in enumerate(weights):
            if used + weight <= limit:
                bins[position].append(name)
                weights[position] += weight
                break
        else:
            bins.append([name])
            weights.append(weight)
    return tuple(
        Batch(tuple(sorted(members)), total)
        for members, total in sorted(
            zip(bins, weights), key=lambda pair: (-pair[1], sorted(pair[0]))
        )
    )


def _direct_owners(by_name: dict[str, Target], paths: Iterable[str]) -> set[str]:
    owners: set[str] = set()
    for path in paths:
        for target in by_name.values():
            if any(match_glob(pattern, path) for pattern in target.patterns):
                owners.add(target.name)
    return owners


def _dependents_closure(by_name: dict[str, Target], seeds: set[str]) -> set[str]:
    reverse: dict[str, set[str]] = {name: set() for name in by_name}
    for target in by_name.values():
        for dependency in target.depends_on:
            reverse[dependency].add(target.name)
    closure = set(seeds)
    pending = list(seeds)
    while pending:
        for dependent in reverse[pending.pop()]:
            if dependent not in closure:
                closure.add(dependent)
                pending.append(dependent)
    return closure


def compute_affected(
    targets: Iterable[Target],
    changes: Iterable[FileChange],
    *,
    root_patterns: Iterable[str] = DEFAULT_ROOT_PATTERNS,
    max_batch_weight: int = 10,
) -> AffectedReport:
    """Return the affected targets and a minimal weight-bounded test plan.

    ``commands`` lists the non-empty ``test_command`` of each batch's targets
    in batch order.  ``max_batch_weight`` must be at least 1; a single target
    heavier than the limit gets a batch of its own.
    """
    if isinstance(max_batch_weight, bool) or not isinstance(max_batch_weight, int):
        raise TypeError("max_batch_weight must be an integer")
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    by_name = _validate_targets(targets)
    roots = tuple(root_patterns)
    for pattern in roots:
        glob_to_regex(pattern)

    changed_paths: list[str] = []
    for change in changes:
        changed_paths.append(validate_repo_path(change.path))
        if change.old_path is not None:
            changed_paths.append(validate_repo_path(change.old_path))
    changed_paths = sorted(set(changed_paths))

    invalidated_all = any(
        match_glob(pattern, path) for pattern in roots for path in changed_paths
    )
    direct = _direct_owners(by_name, changed_paths)
    if invalidated_all:
        direct = set(by_name)
    transitive = _dependents_closure(by_name, direct)

    batches = _pack(by_name, sorted(transitive), max_batch_weight)
    commands = tuple(
        by_name[name].test_command
        for batch in batches
        for name in batch.targets
        if by_name[name].test_command
    )
    return AffectedReport(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        invalidated_all=invalidated_all,
        batches=batches,
        commands=commands,
    )
