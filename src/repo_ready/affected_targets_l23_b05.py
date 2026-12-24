"""Map parsed diff files to affected build targets and a minimal test plan.

Targets own files through glob patterns and depend on other targets.  A file
change directly affects every target whose globs match it; targets that depend
(transitively) on a directly affected target are affected as well.  Changes to
root configuration files such as lockfiles invalidate every target.

The resulting targets are turned into a deterministic test plan: targets that
share a test command run it once, and commands are packed into batches whose
summed weight stays within a budget (first-fit decreasing, ties by name).
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_b05 import FileChange, parse_unified_diff, validate_path

DEFAULT_ROOT_CONFIG_GLOBS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "requirements*.txt",
    "requirements.lock",
    "poetry.lock",
    "uv.lock",
    "Pipfile.lock",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "go.mod",
    "go.sum",
    "WORKSPACE",
    "MODULE.bazel",
    ".bazelrc",
)


class TargetGraphError(ValueError):
    """Raised for invalid target definitions (unknown deps, bad weights, duplicates)."""


@dataclass(frozen=True)
class Target:
    """A build target owning files via globs and depending on other targets."""

    name: str
    globs: tuple[str, ...]
    test_command: str
    deps: tuple[str, ...] = ()
    weight: int = 1


@dataclass(frozen=True)
class ImpactResult:
    """Targets affected by a set of file changes."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]
    unmatched_paths: tuple[str, ...]

    @property
    def affected(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


@dataclass(frozen=True)
class TestBatch:
    """A group of test commands to run together."""

    __test__ = False  # not a pytest test class

    commands: tuple[str, ...]
    targets: tuple[str, ...]
    weight: int


@lru_cache(maxsize=512)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:[^/]+/)*")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def glob_match(path: str, pattern: str) -> bool:
    """Match a POSIX *path* against *pattern*.

    ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories
    and a trailing ``**`` matches everything below a directory.
    """
    return _glob_regex(pattern).match(path) is not None


class TargetGraph:
    """Dependency graph of build targets."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self._targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self._targets:
                raise TargetGraphError(f"duplicate target: {target.name}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name} must have weight >= 1")
            self._targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self._targets}
        for target in self._targets.values():
            for dep in target.deps:
                if dep not in self._targets:
                    raise TargetGraphError(f"target {target.name} depends on unknown target {dep}")
                self._dependents[dep].add(target.name)

    @property
    def targets(self) -> Mapping[str, Target]:
        return self._targets

    def owners(self, path: str) -> tuple[str, ...]:
        """Targets whose globs match *path*, sorted by name."""
        return tuple(
            sorted(
                name
                for name, target in self._targets.items()
                if any(glob_match(path, pattern) for pattern in target.globs)
            )
        )

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """Every target that transitively depends on any of *names* (excluding *names*)."""
        start = set(names)
        seen: set[str] = set()
        queue = deque(start)
        while queue:
            for dependent in self._dependents[queue.popleft()]:
                if dependent not in seen:
                    seen.add(dependent)
                    queue.append(dependent)
        return seen - start


def compute_affected(
    changes: Iterable[FileChange],
    graph: TargetGraph,
    root_globs: Iterable[str] = DEFAULT_ROOT_CONFIG_GLOBS,
) -> ImpactResult:
    """Compute the targets affected by *changes*.

    Renames affect owners of both the old and new path; deletions affect the
    owners of the removed path.  A change matching any of *root_globs*
    invalidates every target.
    """
    root_patterns = tuple(root_globs)
    direct: set[str] = set()
    triggers: set[str] = set()
    unmatched: set[str] = set()
    for change in changes:
        for path in change.touched_paths:
            validate_path(path)
            if any(glob_match(path, pattern) for pattern in root_patterns):
                triggers.add(path)
                continue
            owners = graph.owners(path)
            if owners:
                direct.update(owners)
            else:
                unmatched.add(path)
    if triggers:
        return ImpactResult(
            direct=tuple(sorted(graph.targets)),
            transitive=(),
            root_invalidated=True,
            root_triggers=tuple(sorted(triggers)),
            unmatched_paths=tuple(sorted(unmatched)),
        )
    return ImpactResult(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(graph.dependents_closure(direct))),
        root_invalidated=False,
        root_triggers=(),
        unmatched_paths=tuple(sorted(unmatched)),
    )


def plan_test_batches(
    graph: TargetGraph,
    target_names: Iterable[str],
    max_batch_weight: int,
) -> tuple[TestBatch, ...]:
    """Pack the test commands of *target_names* into weight-bounded batches.

    Targets sharing a command run it once at the largest of their weights.
    Commands are placed first-fit in order of decreasing weight, then command
    text, so the plan is identical for identical inputs.  A command heavier than
    *max_batch_weight* gets a batch of its own.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    by_command: dict[str, list[Target]] = {}
    for name in sorted(set(target_names)):
        if name not in graph.targets:
            raise TargetGraphError(f"unknown target: {name}")
        target = graph.targets[name]
        by_command.setdefault(target.test_command, []).append(target)
    items = sorted(
        (
            (max(t.weight for t in owners), command, tuple(t.name for t in owners))
            for command, owners in by_command.items()
        ),
        key=lambda item: (-item[0], item[1]),
    )
    bins: list[tuple[list[str], list[str], list[int]]] = []
    for weight, command, names in items:
        for commands, targets, total in bins:
            if total[0] + weight <= max_batch_weight:
                break
        else:
            commands, targets, total = [], [], [0]
            bins.append((commands, targets, total))
        commands.append(command)
        targets.extend(names)
        total[0] += weight
    return tuple(
        TestBatch(commands=tuple(commands), targets=tuple(sorted(targets)), weight=total[0])
        for commands, targets, total in bins
    )


def plan_from_diff(
    diff_text: str,
    graph: TargetGraph,
    max_batch_weight: int,
    root_globs: Iterable[str] = DEFAULT_ROOT_CONFIG_GLOBS,
) -> tuple[ImpactResult, tuple[TestBatch, ...]]:
    """Parse *diff_text* and return its impact together with the test plan."""
    impact = compute_affected(parse_unified_diff(diff_text), graph, root_globs)
    return impact, plan_test_batches(graph, impact.affected, max_batch_weight)
