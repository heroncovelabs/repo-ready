"""Map parsed git diff files to affected build targets and minimal test batches.

Model
-----
* ``Target``: a named build target with glob ``patterns`` selecting the
  repo files it owns, ``deps`` (names of targets it depends on), an integer
  ``weight`` (test cost) and the ``test_command`` used to test it.
* ``TargetGraph``: validated set of targets. Unknown dependencies, duplicate
  names and dependency cycles raise ``AffectedTargetsError``.
* ``RootConfig``: glob patterns of global files (lockfiles, root configs).
  Changing any of them invalidates every target.
* ``compute_affected``: direct targets are those owning a touched path; the
  affected set adds every transitive dependent (reverse dependencies).
* ``plan_test_batches``: deterministic first-fit-decreasing packing of the
  affected targets into batches whose total weight does not exceed a cap.

Glob syntax: ``**`` matches any number of path segments (including none),
``*`` matches within one segment, ``?`` matches one non-slash character.
All other characters match literally.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from repo_ready.diff_hunk_parser_l23_d05 import (
    FileDiff,
    validate_repo_path,
)

DEFAULT_ROOT_PATTERNS: tuple[str, ...] = ("pyproject.toml", "requirements.lock", "*.lock")


class AffectedTargetsError(ValueError):
    """Raised for invalid target definitions, graphs or batching arguments."""


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a repo glob into an anchored regular expression.

    Raises ``AffectedTargetsError`` for empty patterns and
    ``PathTraversalError`` for patterns containing a '..' segment or an
    absolute path.
    """
    if not isinstance(pattern, str):
        raise AffectedTargetsError(f"glob must be a string, got {type(pattern).__name__}")
    if pattern.strip() == "":
        raise AffectedTargetsError("glob must not be empty")
    validate_repo_path(pattern)
    out: list[str] = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(ch))
        i += 1
    return re.compile("".join(out) + r"\Z")


def path_matches(path: str, pattern: str) -> bool:
    """True if the repo-relative ``path`` fully matches the glob ``pattern``."""
    return glob_to_regex(pattern).match(validate_repo_path(path)) is not None


@dataclass(frozen=True)
class Target:
    """A build target: owned glob patterns, dependencies, weight and test command."""

    name: str
    patterns: tuple[str, ...]
    test_command: str
    deps: tuple[str, ...] = ()
    weight: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or self.name.strip() == "":
            raise AffectedTargetsError("target name must be a non-empty string")
        if not self.patterns:
            raise AffectedTargetsError(f"target {self.name!r} has no patterns")
        for pattern in self.patterns:
            glob_to_regex(pattern)
        if not isinstance(self.test_command, str) or self.test_command.strip() == "":
            raise AffectedTargetsError(f"target {self.name!r} has an empty test command")
        if isinstance(self.weight, bool) or not isinstance(self.weight, int) or self.weight < 1:
            raise AffectedTargetsError(f"target {self.name!r} weight must be an integer >= 1")
        if self.name in self.deps:
            raise AffectedTargetsError(f"target {self.name!r} depends on itself")


class TargetGraph:
    """Validated target set with forward and reverse dependency lookup."""

    def __init__(self, targets: list[Target] | tuple[Target, ...]) -> None:
        self._targets: dict[str, Target] = {}
        for target in targets:
            if not isinstance(target, Target):
                raise AffectedTargetsError("graph entries must be Target instances")
            if target.name in self._targets:
                raise AffectedTargetsError(f"duplicate target name {target.name!r}")
            self._targets[target.name] = target
        for target in self._targets.values():
            for dep in target.deps:
                if dep not in self._targets:
                    raise AffectedTargetsError(
                        f"target {target.name!r} depends on unknown target {dep!r}"
                    )
        self._check_acyclic()
        self._dependents: dict[str, set[str]] = {name: set() for name in self._targets}
        for target in self._targets.values():
            for dep in target.deps:
                self._dependents[dep].add(target.name)

    def _check_acyclic(self) -> None:
        state: dict[str, int] = {}

        def visit(name: str, stack: list[str]) -> None:
            state[name] = 1
            for dep in self._targets[name].deps:
                if state.get(dep) == 1:
                    cycle = " -> ".join(stack + [name, dep])
                    raise AffectedTargetsError(f"dependency cycle: {cycle}")
                if state.get(dep) is None:
                    visit(dep, stack + [name])
            state[name] = 2

        for name in sorted(self._targets):
            if state.get(name) is None:
                visit(name, [])

    def names(self) -> tuple[str, ...]:
        """All target names in sorted order."""
        return tuple(sorted(self._targets))

    def get(self, name: str) -> Target:
        """Return the target called ``name`` or raise ``AffectedTargetsError``."""
        if name not in self._targets:
            raise AffectedTargetsError(f"unknown target {name!r}")
        return self._targets[name]

    def owners(self, path: str) -> tuple[str, ...]:
        """Sorted names of targets whose patterns match ``path``."""
        safe = validate_repo_path(path)
        return tuple(
            sorted(
                name
                for name, target in self._targets.items()
                if any(path_matches(safe, p) for p in target.patterns)
            )
        )

    def transitive_dependents(self, names: set[str] | frozenset[str]) -> frozenset[str]:
        """``names`` plus every target that directly or transitively depends on them."""
        seen: set[str] = set()
        pending = list(names)
        while pending:
            name = pending.pop()
            if name not in self._targets:
                raise AffectedTargetsError(f"unknown target {name!r}")
            if name in seen:
                continue
            seen.add(name)
            pending.extend(self._dependents[name] - seen)
        return frozenset(seen)


@dataclass(frozen=True)
class RootConfig:
    """Global files whose change invalidates every target."""

    patterns: tuple[str, ...] = DEFAULT_ROOT_PATTERNS

    def __post_init__(self) -> None:
        for pattern in self.patterns:
            glob_to_regex(pattern)

    def triggers(self, path: str) -> bool:
        """True if ``path`` matches any root-invalidation pattern."""
        return any(path_matches(path, p) for p in self.patterns)


@dataclass(frozen=True)
class AffectedResult:
    """Outcome of mapping a diff onto a target graph.

    * ``direct``: targets owning at least one touched path.
    * ``affected``: ``direct`` plus all transitive dependents (sorted).
    * ``root_invalidated``: True when a root config path changed; then
      ``affected`` is every target.
    * ``root_paths``: the touched paths that triggered root invalidation.
    * ``unowned``: touched paths no target owns (and no root trigger).
    """

    direct: tuple[str, ...]
    affected: tuple[str, ...]
    root_invalidated: bool
    root_paths: tuple[str, ...]
    unowned: tuple[str, ...]


def touched_paths(diffs: list[FileDiff] | tuple[FileDiff, ...]) -> tuple[str, ...]:
    """Sorted unique repo paths touched by ``diffs`` (both sides of renames).

    Every path is validated; unsafe paths raise ``PathTraversalError``.
    """
    paths: set[str] = set()
    for diff in diffs:
        if not isinstance(diff, FileDiff):
            raise AffectedTargetsError("diffs must be FileDiff instances")
        paths.update(diff.touched_paths())
    return tuple(sorted(paths))


def compute_affected(
    diffs: list[FileDiff] | tuple[FileDiff, ...],
    graph: TargetGraph,
    root: RootConfig | None = None,
) -> AffectedResult:
    """Compute direct, transitive and root-invalidated targets for ``diffs``."""
    root = root or RootConfig()
    paths = touched_paths(diffs)
    root_paths = tuple(p for p in paths if root.triggers(p))
    if root_paths:
        everything = tuple(graph.names())
        return AffectedResult(
            direct=everything,
            affected=everything,
            root_invalidated=True,
            root_paths=root_paths,
            unowned=(),
        )
    direct: set[str] = set()
    unowned: list[str] = []
    for path in paths:
        owners = graph.owners(path)
        if owners:
            direct.update(owners)
        else:
            unowned.append(path)
    affected = graph.transitive_dependents(direct)
    return AffectedResult(
        direct=tuple(sorted(direct)),
        affected=tuple(sorted(affected)),
        root_invalidated=False,
        root_paths=(),
        unowned=tuple(unowned),
    )


@dataclass(frozen=True)
class TestBatch:
    """One batch of targets run together; ``commands`` are their test commands."""

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


def plan_test_batches(
    graph: TargetGraph, names: tuple[str, ...] | list[str] | frozenset[str], max_weight: int
) -> list[TestBatch]:
    """Pack ``names`` into minimal-ish batches whose total weight is <= ``max_weight``.

    Uses first-fit decreasing: targets are sorted by (-weight, name) and each
    goes into the first existing batch with room, else a new batch. The result
    is deterministic. Each batch's commands are the distinct test commands of
    its targets in target-name order. An empty ``names`` yields no batches.

    Raises ``AffectedTargetsError`` for a non-positive or non-integer
    ``max_weight``, or when a single target weighs more than ``max_weight``.
    """
    if isinstance(max_weight, bool) or not isinstance(max_weight, int) or max_weight < 1:
        raise AffectedTargetsError("max_weight must be an integer >= 1")
    unique = sorted(set(names))
    targets = [graph.get(name) for name in unique]
    for target in targets:
        if target.weight > max_weight:
            raise AffectedTargetsError(
                f"target {target.name!r} weight {target.weight} exceeds max_weight {max_weight}"
            )
    ordered = sorted(targets, key=lambda t: (-t.weight, t.name))
    bins: list[list[Target]] = []
    loads: list[int] = []
    for target in ordered:
        for index, load in enumerate(loads):
            if load + target.weight <= max_weight:
                bins[index].append(target)
                loads[index] += target.weight
                break
        else:
            bins.append([target])
            loads.append(target.weight)
    batches: list[TestBatch] = []
    for members, load in zip(bins, loads):
        members.sort(key=lambda t: t.name)
        commands: list[str] = []
        for member in members:
            if member.test_command not in commands:
                commands.append(member.test_command)
        batches.append(
            TestBatch(
                targets=tuple(m.name for m in members),
                weight=load,
                commands=tuple(commands),
            )
        )
    return batches
