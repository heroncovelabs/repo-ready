"""Map parsed diff changes to affected build targets and a minimal test plan.

A :class:`BuildTarget` owns a set of glob ``patterns`` (``*`` matches within a
path segment, ``**`` matches across segments, ``?`` one non-separator
character), lists the names of the targets it ``depends_on``, has a positive
integer ``weight`` (its test cost) and an optional ``test_command``.

:func:`compute_affected` takes the :class:`FileChange` records produced by
:func:`repo_ready.diff_hunk_parser_l23_d05.parse_diff` and returns an
:class:`ImpactReport`:

* ``direct``: targets owning a changed path (both old and new paths of renames
  and deletions count);
* ``transitive``: targets that depend, directly or indirectly, on a direct one;
* ``all_targets``: true when a change touches a root-config path (see
  ``root_patterns``, by default lockfiles and global configs), in which case
  every target is affected;
* ``unowned``: changed paths that no target owns.

:func:`plan_test_batches` packs the affected targets into batches whose total
weight does not exceed a limit, using first-fit-decreasing on weight, and
:func:`test_commands` returns the sorted distinct test commands to run.

Graph problems (duplicate names, unknown dependencies, cycles) raise
:class:`ValueError`; unsafe change paths raise
:class:`repo_ready.diff_hunk_parser_l23_d05.PathTraversalError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from .diff_hunk_parser_l23_d05 import FileChange, validate_repo_path

__all__ = [
    "DEFAULT_ROOT_PATTERNS",
    "BuildTarget",
    "ImpactReport",
    "compute_affected",
    "glob_to_regex",
    "glob_match",
    "plan_test_batches",
    "test_commands",
]

DEFAULT_ROOT_PATTERNS: tuple[str, ...] = (
    "*.lock",
    "*.lock.json",
    "requirements*.txt",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "tox.ini",
    "Makefile",
    ".github/**",
)


@dataclass(frozen=True)
class BuildTarget:
    """A build target: glob patterns it owns, its dependencies and its test cost."""

    name: str
    patterns: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    weight: int = 1
    test_command: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("target name must be a non-empty string")
        if not self.patterns:
            raise ValueError(f"target {self.name!r} must declare at least one pattern")
        for pattern in self.patterns:
            if not isinstance(pattern, str) or not pattern.strip():
                raise ValueError(f"target {self.name!r} has an empty pattern")
        if isinstance(self.weight, bool) or not isinstance(self.weight, int) or self.weight < 1:
            raise ValueError(f"target {self.name!r} weight must be a positive integer")
        if self.name in self.depends_on:
            raise ValueError(f"target {self.name!r} depends on itself")


@dataclass(frozen=True)
class ImpactReport:
    """Result of :func:`compute_affected`; every tuple is sorted."""

    direct: tuple[str, ...] = ()
    transitive: tuple[str, ...] = ()
    all_targets: bool = False
    unowned: tuple[str, ...] = ()
    root_triggers: tuple[str, ...] = ()
    affected: tuple[str, ...] = field(default=())


_GLOB_CACHE: dict[str, re.Pattern[str]] = {}


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a repo glob into an anchored regular expression.

    ``**/`` matches zero or more directories, ``**`` matches anything,
    ``*`` matches within one segment and ``?`` one non-separator character.
    Patterns are validated with :func:`validate_repo_path` semantics: an
    absolute pattern or one with ``..`` segments raises ``ValueError``.
    """
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("glob pattern must be a non-empty string")
    cached = _GLOB_CACHE.get(pattern)
    if cached is not None:
        return cached
    raw = pattern.replace("\\", "/")
    if raw.startswith("/") or ".." in raw.split("/"):
        raise ValueError(f"unsafe glob pattern: {pattern!r}")
    out: list[str] = []
    index = 0
    while index < len(raw):
        if raw.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif raw.startswith("**", index):
            out.append(".*")
            index += 2
        elif raw[index] == "*":
            out.append("[^/]*")
            index += 1
        elif raw[index] == "?":
            out.append("[^/]")
            index += 1
        else:
            out.append(re.escape(raw[index]))
            index += 1
    compiled = re.compile("^" + "".join(out) + "$")
    _GLOB_CACHE[pattern] = compiled
    return compiled


def glob_match(pattern: str, path: str) -> bool:
    """Return True when the repo-relative ``path`` matches ``pattern``."""
    return glob_to_regex(pattern).match(validate_repo_path(path)) is not None


def _index_targets(targets: Iterable[BuildTarget]) -> dict[str, BuildTarget]:
    """Index targets by name, rejecting duplicates and unknown dependencies."""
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
    _check_acyclic(by_name)
    return by_name


def _check_acyclic(by_name: dict[str, BuildTarget]) -> None:
    """Raise ValueError naming a cycle if the dependency graph has one."""
    state: dict[str, int] = {}  # 1 = on stack, 2 = finished
    for root in sorted(by_name):
        if state.get(root) == 2:
            continue
        stack: list[tuple[str, int]] = [(root, 0)]
        path: list[str] = [root]
        state[root] = 1
        while stack:
            name, position = stack[-1]
            deps = sorted(by_name[name].depends_on)
            if position < len(deps):
                stack[-1] = (name, position + 1)
                dep = deps[position]
                if state.get(dep) == 1:
                    cycle = path[path.index(dep) :] + [dep]
                    raise ValueError("dependency cycle: " + " -> ".join(cycle))
                if state.get(dep) is None:
                    state[dep] = 1
                    path.append(dep)
                    stack.append((dep, 0))
            else:
                state[name] = 2
                path.pop()
                stack.pop()


def _dependents(by_name: dict[str, BuildTarget]) -> dict[str, set[str]]:
    """Map each target name to the names of targets that directly depend on it."""
    reverse: dict[str, set[str]] = {name: set() for name in by_name}
    for target in by_name.values():
        for dependency in target.depends_on:
            reverse[dependency].add(target.name)
    return reverse


def _is_root_trigger(path: str, root_patterns: tuple[str, ...]) -> bool:
    return any(glob_match(pattern, path) for pattern in root_patterns)


def compute_affected(
    targets: Iterable[BuildTarget],
    changes: Iterable[FileChange],
    root_patterns: Iterable[str] = DEFAULT_ROOT_PATTERNS,
) -> ImpactReport:
    """Return the :class:`ImpactReport` for ``changes`` against ``targets``.

    A change to a path matching a root pattern makes every target affected
    (``all_targets=True``).  Paths of renames and deletions count on both
    sides.  Unsafe paths raise :class:`PathTraversalError` before any
    matching happens.
    """
    by_name = _index_targets(targets)
    roots = tuple(root_patterns)
    for pattern in roots:
        glob_to_regex(pattern)

    changed_paths: set[str] = set()
    for change in changes:
        if not isinstance(change, FileChange):
            raise TypeError("changes must be FileChange instances")
        changed_paths.add(validate_repo_path(change.path))
        if change.old_path is not None:
            changed_paths.add(validate_repo_path(change.old_path))

    root_triggers = tuple(sorted(p for p in changed_paths if _is_root_trigger(p, roots)))
    unowned: set[str] = set()
    direct: set[str] = set()
    for path in changed_paths:
        owners = {name for name, target in by_name.items()
                  if any(glob_match(pattern, path) for pattern in target.patterns)}
        if owners:
            direct |= owners
        else:
            unowned.add(path)

    reverse = _dependents(by_name)
    transitive: set[str] = set()
    pending = list(direct)
    while pending:
        name = pending.pop()
        for dependent in reverse[name]:
            if dependent not in direct and dependent not in transitive:
                transitive.add(dependent)
                pending.append(dependent)

    all_targets = bool(root_triggers)
    if all_targets:
        transitive = set(by_name) - direct
    affected = tuple(sorted(direct | transitive))
    return ImpactReport(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        all_targets=all_targets,
        unowned=tuple(sorted(unowned)),
        root_triggers=root_triggers,
        affected=affected,
    )


def plan_test_batches(
    targets: Iterable[BuildTarget], names: Iterable[str], max_weight: int
) -> tuple[tuple[str, ...], ...]:
    """Pack the named targets into batches whose total weight is at most ``max_weight``.

    Uses first-fit-decreasing: targets are taken by descending weight (ties by
    name) and placed in the first batch with room.  Each batch's names are
    sorted, and batches are returned in creation order.  Unknown names raise
    ``ValueError``; a target heavier than ``max_weight`` raises ``ValueError``.
    """
    by_name = _index_targets(targets)
    if isinstance(max_weight, bool) or not isinstance(max_weight, int) or max_weight < 1:
        raise ValueError("max_weight must be a positive integer")
    wanted = sorted(set(names))
    for name in wanted:
        if name not in by_name:
            raise ValueError(f"unknown target {name!r}")
    ordered = sorted(wanted, key=lambda name: (-by_name[name].weight, name))
    batches: list[list[str]] = []
    loads: list[int] = []
    for name in ordered:
        weight = by_name[name].weight
        if weight > max_weight:
            raise ValueError(
                f"target {name!r} weight {weight} exceeds max_weight {max_weight}"
            )
        for position, load in enumerate(loads):
            if load + weight <= max_weight:
                batches[position].append(name)
                loads[position] += weight
                break
        else:
            batches.append([name])
            loads.append(weight)
    return tuple(tuple(sorted(batch)) for batch in batches)


def test_commands(
    targets: Iterable[BuildTarget], names: Iterable[str]
) -> tuple[str, ...]:
    """Return the sorted distinct ``test_command`` values of the named targets."""
    by_name = _index_targets(targets)
    commands: set[str] = set()
    for name in names:
        if name not in by_name:
            raise ValueError(f"unknown target {name!r}")
        command = by_name[name].test_command
        if command:
            commands.add(command)
    return tuple(sorted(commands))
