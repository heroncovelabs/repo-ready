"""Map parsed diff files to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning files through glob
patterns and depending on other targets.  :func:`compute_impact` finds the
targets that directly own a changed path, then walks reverse dependencies to
find transitively affected targets.  Changes to global lockfiles or configs
(see :data:`DEFAULT_ROOT_GLOBS`) invalidate every target.

:func:`plan_test_batches` turns the affected set into deterministic batches:
targets sharing a test command run it once, and commands are packed
first-fit-decreasing by weight so each batch stays within a weight budget.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_a05 import FileChange, parse_unified_diff, validate_path

DEFAULT_ROOT_GLOBS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "tox.ini",
    "conftest.py",
    "requirements*.txt",
    "requirements*.lock",
    "poetry.lock",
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
    """Raised for an invalid target definition or graph."""


@lru_cache(maxsize=None)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate a path glob into an anchored regex.

    ``**`` spans directories (``**/`` may match nothing), ``*`` and ``?`` stay
    within one segment, and a trailing ``/`` means "everything below".
    """
    if pattern.endswith("/"):
        pattern += "**"
    parts: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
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


def match_glob(pattern: str, path: str) -> bool:
    """Return whether repository-relative ``path`` matches ``pattern``."""
    return _glob_regex(pattern).match(path) is not None


@dataclass(frozen=True)
class Target:
    """A build target: owned file globs, dependencies, and its test command."""

    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    test_command: str = ""
    weight: int = 1

    def owns(self, path: str) -> bool:
        return any(match_glob(pattern, path) for pattern in self.globs)


class TargetGraph:
    """Validated set of targets with reverse-dependency lookup."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if not target.name:
                raise TargetGraphError("target name must be non-empty")
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name} weight must be >= 1")
            self.targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"{target.name} depends on unknown {dep}")
                self._dependents[dep].add(target.name)

    def owners(self, path: str) -> set[str]:
        """Names of targets whose globs match ``path``."""
        return {name for name, target in self.targets.items() if target.owns(path)}

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """All targets that depend, directly or not, on any of ``names``."""
        seen: set[str] = set()
        stack = sorted(names)
        while stack:
            for dependent in sorted(self._dependents[stack.pop()]):
                if dependent not in seen:
                    seen.add(dependent)
                    stack.append(dependent)
        return seen


@dataclass(frozen=True)
class ImpactReport:
    """Targets affected by a change set, split by how they were reached."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_triggers: tuple[str, ...]
    unowned_paths: tuple[str, ...]

    @property
    def root_invalidated(self) -> bool:
        return bool(self.root_triggers)

    @property
    def affected(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.direct) | set(self.transitive)))


def compute_impact(
    changes: Iterable[FileChange],
    graph: TargetGraph,
    root_globs: Sequence[str] = DEFAULT_ROOT_GLOBS,
) -> ImpactReport:
    """Compute direct and transitive targets affected by ``changes``.

    Both sides of a rename and the old path of a deletion count, so moving a
    file between targets affects both owners.  Any path matching
    ``root_globs`` invalidates every target (reported as direct).
    """
    paths = sorted({validate_path(p) for change in changes for p in change.paths})
    root_triggers = tuple(p for p in paths if any(match_glob(g, p) for g in root_globs))
    direct: set[str] = set()
    unowned: list[str] = []
    for path in paths:
        owners = graph.owners(path)
        direct |= owners
        if not owners and path not in root_triggers:
            unowned.append(path)
    if root_triggers:
        direct = set(graph.targets)
    transitive = graph.dependents_closure(direct) - direct
    return ImpactReport(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_triggers=root_triggers,
        unowned_paths=tuple(unowned),
    )


def compute_impact_from_diff(
    diff_text: str,
    graph: TargetGraph,
    root_globs: Sequence[str] = DEFAULT_ROOT_GLOBS,
) -> ImpactReport:
    """Parse ``diff_text`` and compute its impact on ``graph``."""
    return compute_impact(parse_unified_diff(diff_text), graph, root_globs)


@dataclass(frozen=True)
class TestBatch:
    """A group of test commands to run together, within the weight budget."""

    __test__ = False  # Not a pytest test class despite the name.

    commands: tuple[str, ...]
    targets: tuple[str, ...]
    weight: int


def plan_test_batches(
    graph: TargetGraph,
    affected: Iterable[str],
    max_batch_weight: int,
) -> list[TestBatch]:
    """Pack the affected targets' test commands into deterministic batches.

    Targets sharing a command are merged (the command runs once, weighted by
    the heaviest such target).  Commands are then placed first-fit-decreasing
    by weight, ties broken by command text; a command heavier than the budget
    gets a batch of its own.  Targets without a test command are skipped.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    by_command: dict[str, list[Target]] = {}
    for name in sorted(set(affected)):
        if name not in graph.targets:
            raise TargetGraphError(f"unknown target: {name}")
        target = graph.targets[name]
        if target.test_command:
            by_command.setdefault(target.test_command, []).append(target)
    units = sorted(
        (
            (max(t.weight for t in owners), command, tuple(t.name for t in owners))
            for command, owners in by_command.items()
        ),
        key=lambda unit: (-unit[0], unit[1]),
    )
    bins: list[tuple[list[str], list[str], int]] = []
    for weight, command, names in units:
        for index, (commands, targets, used) in enumerate(bins):
            if used + weight <= max_batch_weight:
                commands.append(command)
                targets.extend(names)
                bins[index] = (commands, targets, used + weight)
                break
        else:
            bins.append(([command], list(names), weight))
    return [
        TestBatch(commands=tuple(commands), targets=tuple(sorted(targets)), weight=used)
        for commands, targets, used in bins
    ]
