"""Map parsed diff changes to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning a set of path globs and
depending on other targets.  A changed path *directly* affects every target
whose globs match it; every target depending (transitively) on an affected
target is affected too.  Changes to root configuration such as global lockfiles
invalidate every target.

:func:`plan_test_batches` turns the affected targets into deterministic batches
of de-duplicated test commands, packed first-fit-decreasing by target weight.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_b05 import FileChange, parse_unified_diff, validate_repo_path

DEFAULT_ROOT_CONFIG_GLOBS: tuple[str, ...] = (
    "pyproject.toml",
    "requirements*.lock",
    "requirements*.txt",
    "setup.cfg",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "go.sum",
    "WORKSPACE",
    "MODULE.bazel",
)


class TargetGraphError(ValueError):
    """Raised for invalid target definitions or batching parameters."""


@lru_cache(maxsize=512)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Compile a path glob: ``**`` spans directories, ``*`` and ``?`` do not."""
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
    return re.compile("".join(parts) + r"\Z")


def glob_match(path: str, pattern: str) -> bool:
    """Return whether repository path ``path`` matches glob ``pattern``."""
    return _glob_regex(pattern).match(path) is not None


@dataclass(frozen=True)
class Target:
    """A build target owning ``globs`` and depending on targets in ``deps``."""

    name: str
    globs: tuple[str, ...]
    test_command: str
    deps: tuple[str, ...] = ()
    weight: int = 1


class TargetGraph:
    """Build targets with their dependency edges, validated on construction."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if target.weight <= 0:
                raise TargetGraphError(f"target {target.name!r} needs a positive weight")
            self.targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)

    def owners(self, path: str) -> set[str]:
        """Names of targets whose globs match ``path``."""
        return {
            name
            for name, target in self.targets.items()
            if any(glob_match(path, pattern) for pattern in target.globs)
        }

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """Every target that depends, directly or transitively, on ``names``."""
        seen: set[str] = set()
        queue = deque(names)
        while queue:
            for dependent in self._dependents[queue.popleft()]:
                if dependent not in seen:
                    seen.add(dependent)
                    queue.append(dependent)
        return seen


@dataclass(frozen=True)
class AffectedTargets:
    """Result of impact analysis; all name tuples are sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


def compute_affected(
    changes: Iterable[FileChange],
    graph: TargetGraph,
    root_globs: Sequence[str] = DEFAULT_ROOT_CONFIG_GLOBS,
) -> AffectedTargets:
    """Compute direct and transitive targets affected by ``changes``.

    Both sides of a rename count as changed.  Every path is re-validated so
    hand-built changes cannot bypass the traversal check.  A change matching a
    root glob marks all targets not directly hit as transitively affected.
    """
    direct: set[str] = set()
    triggers: set[str] = set()
    for change in changes:
        for path in change.paths:
            validate_repo_path(path)
            if any(glob_match(path, pattern) for pattern in root_globs):
                triggers.add(path)
            direct |= graph.owners(path)
    if triggers:
        transitive = set(graph.targets) - direct
    else:
        transitive = graph.dependents_closure(direct) - direct
    return AffectedTargets(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_invalidated=bool(triggers),
        root_triggers=tuple(sorted(triggers)),
    )


@dataclass(frozen=True)
class TestBatch:
    """A group of test commands whose combined weight fits one batch."""

    __test__ = False  # not a pytest test class

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


def plan_test_batches(
    graph: TargetGraph, names: Iterable[str], max_batch_weight: int
) -> list[TestBatch]:
    """Pack the test commands of ``names`` into deterministic weighted batches.

    Targets sharing a test command run it once, costing their largest weight.
    Commands are packed first-fit-decreasing (ties broken by command text); a
    command heavier than ``max_batch_weight`` gets a batch of its own.
    """
    if max_batch_weight <= 0:
        raise TargetGraphError("max_batch_weight must be positive")
    by_command: dict[str, list[Target]] = {}
    for name in sorted(set(names)):
        if name not in graph.targets:
            raise TargetGraphError(f"unknown target: {name!r}")
        target = graph.targets[name]
        by_command.setdefault(target.test_command, []).append(target)
    units = sorted(
        ((max(t.weight for t in group), command, group) for command, group in by_command.items()),
        key=lambda unit: (-unit[0], unit[1]),
    )
    bins: list[tuple[int, list[str], list[str]]] = []
    for weight, command, group in units:
        for index, (used, commands, targets) in enumerate(bins):
            if used + weight <= max_batch_weight:
                commands.append(command)
                targets.extend(t.name for t in group)
                bins[index] = (used + weight, commands, targets)
                break
        else:
            bins.append((weight, [command], [t.name for t in group]))
    return [
        TestBatch(targets=tuple(sorted(targets)), commands=tuple(commands), weight=used)
        for used, commands, targets in bins
    ]


def plan_from_diff(
    diff_text: str,
    graph: TargetGraph,
    max_batch_weight: int,
    root_globs: Sequence[str] = DEFAULT_ROOT_CONFIG_GLOBS,
) -> tuple[AffectedTargets, list[TestBatch]]:
    """Parse ``diff_text`` and return the affected targets and their test batches."""
    affected = compute_affected(parse_unified_diff(diff_text), graph, root_globs)
    return affected, plan_test_batches(graph, affected.all, max_batch_weight)
