"""Map parsed diff changes to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning files through glob
patterns (``*``, ``?``, ``[...]`` within one path segment and ``**`` across
segments) and depending on other targets by name.  ``affected_targets``
returns the targets whose files changed (direct) plus every target that
depends on them (transitive).  Changes to root configuration files such as
lockfiles invalidate every target.

``plan_test_batches`` groups the affected targets' test commands into batches
bounded by total target weight using deterministic first-fit-decreasing
packing; targets sharing an identical command run it once.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_b05 import (
    FileChange,
    UnsafePathError,
    parse_unified_diff,
    validate_repo_path,
)

__all__ = [
    "DEFAULT_ROOT_PATTERNS",
    "AffectedTargets",
    "ImpactReport",
    "Target",
    "TargetGraph",
    "TargetGraphError",
    "TestBatch",
    "UnsafePathError",
    "affected_targets",
    "analyze_diff",
    "glob_match",
    "plan_test_batches",
]

DEFAULT_ROOT_PATTERNS: tuple[str, ...] = (
    "pyproject.toml",
    "requirements.lock",
    "requirements*.txt",
    "setup.cfg",
    "setup.py",
    "tox.ini",
    "poetry.lock",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "Cargo.lock",
    "go.sum",
    ".github/workflows/**",
)


class TargetGraphError(ValueError):
    """Raised for invalid target definitions or graph references."""


def _translate_segment(segment: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(segment):
        ch = segment[i]
        i += 1
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        elif ch == "[" and (end := segment.find("]", i + 1)) != -1:
            body = segment[i:end]
            if body.startswith("!"):
                body = "^" + body[1:]
            out.append("[" + body.replace("\\", "\\\\") + "]")
            i = end + 1
        else:
            out.append(re.escape(ch))
    return "".join(out)


@lru_cache(maxsize=512)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    parts = pattern.split("/")
    out: list[str] = []
    for position, part in enumerate(parts):
        last = position == len(parts) - 1
        if part == "**":
            out.append(".*" if last else "(?:[^/]+/)*")
        else:
            out.append(_translate_segment(part) + ("" if last else "/"))
    return re.compile("".join(out) + r"\Z")


def glob_match(pattern: str, path: str) -> bool:
    """Return whether the repository-relative ``path`` matches ``pattern``."""
    return _compile_glob(pattern).match(path) is not None


@dataclass(frozen=True)
class Target:
    """A build target owning files by glob and depending on other targets."""

    name: str
    patterns: tuple[str, ...]
    deps: tuple[str, ...] = ()
    test_command: str | None = None
    weight: int = 1

    def __post_init__(self) -> None:
        if not self.name:
            raise TargetGraphError("target name must be non-empty")
        if not isinstance(self.weight, int) or self.weight < 1:
            raise TargetGraphError(
                f"target {self.name!r} weight must be a positive integer"
            )
        object.__setattr__(self, "patterns", tuple(self.patterns))
        object.__setattr__(self, "deps", tuple(self.deps))

    def owns(self, path: str) -> bool:
        return any(glob_match(pattern, path) for pattern in self.patterns)


class TargetGraph:
    """Targets keyed by name plus the reverse-dependency index."""

    def __init__(
        self,
        targets: Iterable[Target],
        root_patterns: Iterable[str] = DEFAULT_ROOT_PATTERNS,
    ) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            self.targets[target.name] = target
        self.root_patterns = tuple(root_patterns)
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(
                        f"target {target.name!r} depends on unknown {dep!r}"
                    )
                self._dependents[dep].add(target.name)

    def owners(self, path: str) -> set[str]:
        return {name for name, target in self.targets.items() if target.owns(path)}

    def is_root_config(self, path: str) -> bool:
        return any(glob_match(pattern, path) for pattern in self.root_patterns)

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """Every target that transitively depends on any of ``names``."""
        seen: set[str] = set()
        stack = list(names)
        while stack:
            for dependent in self._dependents[stack.pop()]:
                if dependent not in seen:
                    seen.add(dependent)
                    stack.append(dependent)
        return seen


@dataclass(frozen=True)
class AffectedTargets:
    """Targets touched by a diff.

    ``root_triggers`` lists root-config paths that invalidated every target;
    when non-empty, ``affected`` contains all targets in the graph.
    """

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_triggers: tuple[str, ...]
    affected: tuple[str, ...]


def affected_targets(
    changes: Iterable[FileChange], graph: TargetGraph
) -> AffectedTargets:
    """Compute direct, transitive and root-invalidated targets for ``changes``.

    Both sides of a rename and the old path of a deletion are considered, so
    the target losing a file is affected as well as the one gaining it.
    """
    paths = sorted(
        {validate_repo_path(path) for change in changes for path in change.paths}
    )
    direct = set().union(*(graph.owners(path) for path in paths))
    transitive = graph.dependents_closure(direct) - direct
    root_triggers = tuple(path for path in paths if graph.is_root_config(path))
    affected = set(graph.targets) if root_triggers else direct | transitive
    return AffectedTargets(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_triggers=root_triggers,
        affected=tuple(sorted(affected)),
    )


@dataclass(frozen=True)
class TestBatch:
    """One batch of test commands with the targets they cover."""

    __test__ = False

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


def plan_test_batches(
    names: Iterable[str], graph: TargetGraph, max_batch_weight: int
) -> tuple[TestBatch, ...]:
    """Pack the test commands of ``names`` into weight-bounded batches.

    Targets without a test command are skipped.  Targets sharing a command
    form one unit whose weight is their sum; units are placed heaviest first
    (ties broken by command) into the first batch with room.  A unit heavier
    than ``max_batch_weight`` gets a batch of its own.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be a positive integer")
    units: dict[str, list[Target]] = {}
    for name in sorted(set(names)):
        if name not in graph.targets:
            raise TargetGraphError(f"unknown target: {name!r}")
        target = graph.targets[name]
        if target.test_command is not None:
            units.setdefault(target.test_command, []).append(target)

    ordered = sorted(
        units.items(),
        key=lambda item: (-sum(t.weight for t in item[1]), item[0]),
    )
    bins: list[tuple[list[str], list[Target], int]] = []
    for command, targets in ordered:
        weight = sum(t.weight for t in targets)
        for index, (commands, members, used) in enumerate(bins):
            if used + weight <= max_batch_weight:
                commands.append(command)
                members.extend(targets)
                bins[index] = (commands, members, used + weight)
                break
        else:
            bins.append(([command], list(targets), weight))
    return tuple(
        TestBatch(
            targets=tuple(sorted(t.name for t in members)),
            commands=tuple(commands),
            weight=used,
        )
        for commands, members, used in bins
    )


@dataclass(frozen=True)
class ImpactReport:
    changes: tuple[FileChange, ...]
    affected: AffectedTargets
    batches: tuple[TestBatch, ...]


def analyze_diff(
    diff_text: str, graph: TargetGraph, max_batch_weight: int
) -> ImpactReport:
    """Parse ``diff_text`` and produce affected targets plus a test plan."""
    changes = parse_unified_diff(diff_text)
    affected = affected_targets(changes, graph)
    batches = plan_test_batches(affected.affected, graph, max_batch_weight)
    return ImpactReport(changes=changes, affected=affected, batches=batches)
