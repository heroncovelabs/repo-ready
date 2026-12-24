"""Map parsed diff files to affected build targets and a minimal test plan.

A :class:`Target` owns the files matching its ``patterns`` (glob syntax with
``*``, ``?`` and ``**``) and may depend on other targets by name.

:func:`compute_affected` returns an :class:`AffectedReport`:

* ``direct`` - targets owning a changed file;
* ``affected`` - ``direct`` plus every target that transitively depends on one;
* ``invalidated_all`` - true when a changed file matches a *global* pattern
  (lockfiles and root configs), in which case every target is affected.

:func:`plan_batches` packs the affected targets into batches whose total
weight does not exceed ``max_weight``.  Packing is deterministic: heavier
targets are placed first, ties are broken by name, and each target goes into
the first batch with room.  A target heavier than ``max_weight`` gets a batch
of its own.

Changed paths come from :class:`repo_ready.diff_hunk_parser_l23_b05.FileChange`
records or plain strings; unsafe paths raise
:class:`repo_ready.diff_hunk_parser_l23_b05.PathTraversalError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .diff_hunk_parser_l23_b05 import FileChange, safe_repo_path

__all__ = [
    "AffectedReport",
    "DEFAULT_GLOBAL_PATTERNS",
    "Target",
    "compute_affected",
    "glob_to_regex",
    "plan_batches",
]

# Changes to these files invalidate every target (lockfiles and root configs).
DEFAULT_GLOBAL_PATTERNS: tuple[str, ...] = (
    "*.lock",
    "requirements*.txt",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "Makefile",
)


@dataclass(frozen=True)
class Target:
    """A build target: its name, owning glob patterns, dependencies and weight."""

    name: str
    patterns: tuple[str, ...] = ()
    deps: tuple[str, ...] = ()
    weight: int = 1


@dataclass(frozen=True)
class AffectedReport:
    """Result of :func:`compute_affected`; all name tuples are sorted."""

    direct: tuple[str, ...]
    affected: tuple[str, ...]
    invalidated_all: bool


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a repo-path glob into an anchored regex.

    ``**`` matches any number of path segments (including none), ``*`` and
    ``?`` match within one segment only.  Empty patterns are rejected.
    """
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("glob pattern must be a non-empty string")
    out: list[str] = []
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
    return re.compile("".join(out) + r"\Z")


def _validate_targets(targets: Iterable[Target]) -> dict[str, Target]:
    """Index targets by name, rejecting duplicates, bad weights and unknown deps."""
    by_name: dict[str, Target] = {}
    for target in targets:
        if not isinstance(target.name, str) or not target.name:
            raise ValueError("target name must be a non-empty string")
        if target.name in by_name:
            raise ValueError(f"duplicate target name {target.name!r}")
        if isinstance(target.weight, bool) or not isinstance(target.weight, int) or target.weight < 1:
            raise ValueError(f"target {target.name!r} weight must be an integer >= 1")
        by_name[target.name] = target
    for target in by_name.values():
        for dep in target.deps:
            if dep not in by_name:
                raise ValueError(f"target {target.name!r} depends on unknown target {dep!r}")
    return by_name


def _changed_paths(changed: Iterable[FileChange | str]) -> tuple[str, ...]:
    """Return sorted, unique, validated repo paths from file records or strings."""
    paths: set[str] = set()
    for item in changed:
        raw = item.path if isinstance(item, FileChange) else item
        if not isinstance(raw, str):
            raise ValueError("changed path must be a string or FileChange")
        paths.add(safe_repo_path(raw))
    return tuple(sorted(paths))


def compute_affected(
    targets: Iterable[Target],
    changed: Iterable[FileChange | str],
    global_patterns: Iterable[str] = DEFAULT_GLOBAL_PATTERNS,
) -> AffectedReport:
    """Return the targets affected by ``changed`` files.

    A changed file that matches any ``global_patterns`` entry affects every
    target.  Otherwise a target is direct when one of its patterns matches a
    changed path, and affected when it is direct or depends (transitively) on
    an affected target.
    """
    by_name = _validate_targets(targets)
    paths = _changed_paths(changed)
    globals_ = [glob_to_regex(p) for p in global_patterns]
    if any(regex.match(path) for path in paths for regex in globals_):
        everything = tuple(sorted(by_name))
        return AffectedReport(direct=everything, affected=everything, invalidated_all=True)

    compiled = {
        name: [glob_to_regex(p) for p in target.patterns]
        for name, target in by_name.items()
    }
    direct = {
        name
        for name, regexes in compiled.items()
        if any(regex.match(path) for path in paths for regex in regexes)
    }
    # Reverse edges: dependency -> targets depending on it.
    dependents: dict[str, set[str]] = {name: set() for name in by_name}
    for name, target in by_name.items():
        for dep in target.deps:
            dependents[dep].add(name)
    affected: set[str] = set()
    pending = list(direct)
    while pending:
        name = pending.pop()
        if name not in affected:
            affected.add(name)
            pending.extend(dependents[name])
    return AffectedReport(
        direct=tuple(sorted(direct)),
        affected=tuple(sorted(affected)),
        invalidated_all=False,
    )


def plan_batches(
    targets: Iterable[Target], affected: Iterable[str], max_weight: int
) -> tuple[tuple[str, ...], ...]:
    """Pack ``affected`` target names into deterministic weight-bounded batches.

    Raises ``ValueError`` for an unknown name or a ``max_weight`` below 1.
    Returns an empty tuple when nothing is affected.
    """
    if isinstance(max_weight, bool) or not isinstance(max_weight, int) or max_weight < 1:
        raise ValueError("max_weight must be an integer >= 1")
    by_name = _validate_targets(targets)
    names = set(affected)
    for name in names:
        if name not in by_name:
            raise ValueError(f"unknown affected target {name!r}")
    # Heaviest first, then by name, so the packing never depends on input order.
    ordered = sorted(names, key=lambda name: (-by_name[name].weight, name))
    batches: list[list[str]] = []
    loads: list[int] = []
    for name in ordered:
        weight = by_name[name].weight
        for index, load in enumerate(loads):
            if load + weight <= max_weight:
                batches[index].append(name)
                loads[index] += weight
                break
        else:
            batches.append([name])
            loads.append(weight)
    return tuple(tuple(sorted(batch)) for batch in batches)
