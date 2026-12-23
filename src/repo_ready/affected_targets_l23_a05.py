"""Map parsed diff changes to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning files through glob
patterns and depending on other targets.  A changed file directly affects every
target whose globs match it; the change then propagates to every target that
depends on a directly affected one, transitively.  Changes to root-level
configuration (lockfiles, ``pyproject.toml`` and similar) invalidate every
target.

:func:`plan_test_batches` turns the affected targets into deterministic batches
of de-duplicated test commands packed by target weight.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_a05 import FileChange, parse_unified_diff, validate_repo_path

DEFAULT_ROOT_INVALIDATION_PATTERNS: tuple[str, ...] = (
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "pyproject.toml",
    "poetry.lock",
    "requirements*.txt",
    "requirements.lock",
    "setup.cfg",
    "setup.py",
    "tox.ini",
    "Cargo.toml",
    "Cargo.lock",
    "go.mod",
    "go.sum",
    "WORKSPACE",
    "MODULE.bazel",
    ".bazelrc",
)


class TargetGraphError(ValueError):
    """Raised for invalid target definitions (unknown deps, cycles, duplicates)."""


@lru_cache(maxsize=None)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    if pattern.endswith("/"):
        pattern += "**"
    parts: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("/**", i) and i + 3 == len(pattern):
            parts.append("(?:/.*)?")
            i += 3
        elif pattern.startswith("**", i):
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(parts) + r"\Z")


def glob_match(path: str, pattern: str) -> bool:
    """Match a repository path against a glob.

    ``*`` and ``?`` never cross ``/``; ``**`` matches any number of directories
    and a trailing ``/`` matches everything below that directory.
    """
    return _glob_regex(pattern).match(path) is not None


@dataclass(frozen=True)
class Target:
    """A build target owning files by glob and depending on other targets."""

    name: str
    globs: tuple[str, ...]
    test_command: str
    deps: tuple[str, ...] = ()
    weight: int = 1

    def owns(self, path: str) -> bool:
        return any(glob_match(path, pattern) for pattern in self.globs)


@dataclass(frozen=True)
class AffectedTargets:
    """Result of impact analysis, with every name tuple sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_triggers: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))

    @property
    def invalidated_all(self) -> bool:
        return bool(self.root_triggers)


@dataclass(frozen=True)
class TestBatch:
    """A group of test commands whose combined weight fits one batch."""

    __test__ = False

    commands: tuple[str, ...]
    targets: tuple[str, ...]
    weight: int


class TargetGraph:
    """Validated, acyclic dependency graph of build targets."""

    def __init__(
        self,
        targets: Iterable[Target],
        root_invalidation_patterns: Iterable[str] = DEFAULT_ROOT_INVALIDATION_PATTERNS,
    ) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name}")
            if not isinstance(target.weight, int) or target.weight < 1:
                raise TargetGraphError(f"target {target.name} needs a positive integer weight")
            self.targets[target.name] = target
        self.root_invalidation_patterns = tuple(root_invalidation_patterns)
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"target {target.name} depends on unknown target {dep}")
                self._dependents[dep].add(target.name)
        self._check_acyclic()

    def _check_acyclic(self) -> None:
        visiting: set[str] = set()
        done: set[str] = set()

        def visit(name: str, trail: tuple[str, ...]) -> None:
            if name in done:
                return
            if name in visiting:
                cycle = " -> ".join(trail[trail.index(name) :] + (name,))
                raise TargetGraphError(f"dependency cycle: {cycle}")
            visiting.add(name)
            for dep in self.targets[name].deps:
                visit(dep, trail + (name,))
            visiting.discard(name)
            done.add(name)

        for name in sorted(self.targets):
            visit(name, ())

    def is_root_invalidation(self, path: str) -> bool:
        return any(glob_match(path, pattern) for pattern in self.root_invalidation_patterns)

    def direct_targets(self, path: str) -> set[str]:
        validate_repo_path(path)
        return {name for name, target in self.targets.items() if target.owns(path)}

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """Every target reachable through reverse dependency edges, excluding ``names``."""
        start = set(names)
        seen: set[str] = set()
        queue = deque(sorted(start))
        while queue:
            for dependent in sorted(self._dependents[queue.popleft()]):
                if dependent not in seen and dependent not in start:
                    seen.add(dependent)
                    queue.append(dependent)
        return seen

    def affected_by_paths(self, paths: Iterable[str]) -> AffectedTargets:
        direct: set[str] = set()
        triggers: set[str] = set()
        for path in paths:
            direct |= self.direct_targets(path)
            if self.is_root_invalidation(path):
                triggers.add(path)
        if triggers:
            transitive = set(self.targets) - direct
        else:
            transitive = self.dependents_closure(direct)
        return AffectedTargets(
            direct=tuple(sorted(direct)),
            transitive=tuple(sorted(transitive)),
            root_triggers=tuple(sorted(triggers)),
        )

    def affected(self, changes: Iterable[FileChange]) -> AffectedTargets:
        """Affected targets for parsed changes; renames count both old and new paths."""
        return self.affected_by_paths(path for change in changes for path in change.paths)


def plan_test_batches(graph: TargetGraph, target_names: Iterable[str], max_batch_weight: int) -> list[TestBatch]:
    """Pack the targets' test commands into deterministic weight-bounded batches.

    Targets sharing a test command run it once; that command weighs as much as
    its heaviest target.  Commands are packed first-fit-decreasing by weight
    (ties broken by command text); a command heavier than ``max_batch_weight``
    gets a batch of its own.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be a positive integer")
    owners: dict[str, list[Target]] = {}
    for name in sorted(set(target_names)):
        if name not in graph.targets:
            raise TargetGraphError(f"unknown target: {name}")
        target = graph.targets[name]
        owners.setdefault(target.test_command, []).append(target)
    items = sorted(
        ((max(t.weight for t in group), command, tuple(t.name for t in group)) for command, group in owners.items()),
        key=lambda item: (-item[0], item[1]),
    )
    bins: list[tuple[list[str], list[str], int]] = []
    for weight, command, names in items:
        for index, (commands, members, used) in enumerate(bins):
            if used + weight <= max_batch_weight:
                commands.append(command)
                members.extend(names)
                bins[index] = (commands, members, used + weight)
                break
        else:
            bins.append(([command], list(names), weight))
    return [TestBatch(tuple(commands), tuple(sorted(members)), used) for commands, members, used in bins]


def plan_from_diff(
    graph: TargetGraph, diff_text: str, max_batch_weight: int
) -> tuple[AffectedTargets, list[TestBatch]]:
    """Parse ``diff_text`` and return the affected targets with their test batches."""
    affected = graph.affected(parse_unified_diff(diff_text))
    return affected, plan_test_batches(graph, affected.all, max_batch_weight)
