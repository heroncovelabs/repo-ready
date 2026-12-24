"""Map changed files to affected build targets and a minimal batched test plan.

A :class:`TargetGraph` holds build targets, each owning files via glob
patterns and depending on other targets.  Changed paths select *direct*
targets by glob; every target that (transitively) depends on a direct target
is *transitively* affected.  A change to a root config (global lockfiles and
build configs) invalidates every target.

``plan_test_batches`` turns affected targets into deterministic batches:
targets sharing an identical test command collapse into one unit, units are
packed first-fit by descending weight (ties broken by command) into batches
of at most ``max_batch_weight``; a unit heavier than the limit gets its own
batch.

Glob syntax: ``*`` and ``?`` stay within one path segment, ``**`` spans any
number of segments (``src/**`` matches everything under ``src/``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_d05 import (
    FileChange,
    PathTraversalError,
    parse_unified_diff,
    validate_path,
)

__all__ = [
    "DEFAULT_ROOT_CONFIGS",
    "AffectedTargets",
    "PathTraversalError",
    "Target",
    "TargetGraph",
    "TargetGraphError",
    "TestBatch",
    "glob_match",
    "paths_from_changes",
    "plan_for_diff",
    "plan_test_batches",
]

DEFAULT_ROOT_CONFIGS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "requirements.lock",
    "poetry.lock",
    "Pipfile.lock",
    "uv.lock",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "go.sum",
    "WORKSPACE",
    "MODULE.bazel",
    ".bazelrc",
)


class TargetGraphError(ValueError):
    """Raised for an invalid target graph or batching request."""


@lru_cache(maxsize=None)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            parts.append(".*")
            index += 2
        elif pattern[index] == "*":
            parts.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            parts.append("[^/]")
            index += 1
        else:
            parts.append(re.escape(pattern[index]))
            index += 1
    return re.compile("".join(parts))


def glob_match(path: str, pattern: str) -> bool:
    """Return whether repository path ``path`` matches glob ``pattern``."""
    return _compile_glob(pattern).fullmatch(path) is not None


@dataclass(frozen=True)
class Target:
    """A build target owning files matched by ``globs``."""

    name: str
    globs: tuple[str, ...]
    test_command: str
    deps: tuple[str, ...] = ()
    weight: int = 1


@dataclass(frozen=True)
class AffectedTargets:
    """Affected target names, each tuple sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...] = ()

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.direct) | set(self.transitive)))


@dataclass(frozen=True)
class TestBatch:
    """One batch of the test plan."""

    __test__ = False

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


class TargetGraph:
    """Build targets, their dependencies and the root-config invalidation rules."""

    def __init__(
        self,
        targets: Iterable[Target],
        root_configs: Iterable[str] = DEFAULT_ROOT_CONFIGS,
    ) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name!r} weight must be >= 1")
            self.targets[target.name] = target
        self.root_configs = tuple(root_configs)
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(
                        f"target {target.name!r} depends on unknown target {dep!r}"
                    )
                self._dependents[dep].add(target.name)

    def direct_targets(self, path: str) -> tuple[str, ...]:
        """Targets owning ``path`` through one of their globs."""
        return tuple(
            sorted(
                name
                for name, target in self.targets.items()
                if any(glob_match(path, pattern) for pattern in target.globs)
            )
        )

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """``names`` plus every target that depends on them, transitively."""
        seen = set(names)
        stack = sorted(seen)
        while stack:
            for dependent in self._dependents[stack.pop()]:
                if dependent not in seen:
                    seen.add(dependent)
                    stack.append(dependent)
        return seen

    def affected(self, paths: Iterable[str]) -> AffectedTargets:
        """Compute affected targets for changed repository ``paths``.

        Raises :class:`PathTraversalError` if any path is unsafe.
        """
        checked = sorted({validate_path(path) for path in paths})
        triggers = tuple(
            path
            for path in checked
            if any(glob_match(path, pattern) for pattern in self.root_configs)
        )
        if triggers:
            return AffectedTargets(
                direct=tuple(sorted(self.targets)),
                transitive=(),
                root_invalidated=True,
                root_triggers=triggers,
            )
        direct = {name for path in checked for name in self.direct_targets(path)}
        transitive = self.dependents_closure(direct) - direct
        return AffectedTargets(
            direct=tuple(sorted(direct)),
            transitive=tuple(sorted(transitive)),
            root_invalidated=False,
        )


def paths_from_changes(changes: Iterable[FileChange]) -> tuple[str, ...]:
    """All paths touched by ``changes``; renames contribute both old and new paths."""
    return tuple(sorted({path for change in changes for path in change.touched_paths}))


def plan_test_batches(
    graph: TargetGraph, names: Iterable[str], max_batch_weight: int
) -> tuple[TestBatch, ...]:
    """Pack the test commands of targets ``names`` into deterministic batches."""
    if max_batch_weight < 1:
        raise TargetGraphError("max_batch_weight must be >= 1")
    units: dict[str, tuple[list[str], int]] = {}
    for name in sorted(set(names)):
        target = graph.targets[name]
        members, weight = units.get(target.test_command, ([], 0))
        members.append(name)
        units[target.test_command] = (members, max(weight, target.weight))

    ordered = sorted(units.items(), key=lambda item: (-item[1][1], item[0]))
    bins: list[tuple[list[str], list[str], int]] = []
    for command, (members, weight) in ordered:
        for index, (bin_targets, bin_commands, bin_weight) in enumerate(bins):
            if bin_weight + weight <= max_batch_weight:
                bins[index] = (bin_targets + members, bin_commands + [command], bin_weight + weight)
                break
        else:
            bins.append((list(members), [command], weight))
    return tuple(
        TestBatch(targets=tuple(sorted(targets)), commands=tuple(commands), weight=weight)
        for targets, commands, weight in bins
    )


def plan_for_diff(
    diff_text: str, graph: TargetGraph, max_batch_weight: int
) -> tuple[AffectedTargets, tuple[TestBatch, ...]]:
    """Parse ``diff_text`` and return its affected targets and batched test plan."""
    affected = graph.affected(paths_from_changes(parse_unified_diff(diff_text)))
    return affected, plan_test_batches(graph, affected.all, max_batch_weight)
