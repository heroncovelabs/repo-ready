"""Map parsed diff changes to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds :class:`Target` definitions: each target owns
files via glob patterns and may depend on other targets.  A target is
*directly* affected when one of its globs matches a changed path (both sides of
a rename count) and *transitively* affected when any target it depends on,
directly or indirectly, is affected.  Changes to root configuration files such
as lockfiles invalidate every target.

Glob semantics: ``*`` and ``?`` never cross ``/``; ``**`` as a whole segment
matches zero or more segments.

:func:`plan_test_batches` packs the affected targets' test commands into
deterministic batches capped by total target weight.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

from .diff_hunk_parser_l23_c05 import FileChange, parse_unified_diff, validate_repo_path

DEFAULT_ROOT_PATTERNS: tuple[str, ...] = (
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
    "go.mod",
    "go.sum",
    "Cargo.lock",
    "WORKSPACE",
    "MODULE.bazel",
    ".github/workflows/**",
)


class TargetGraphError(ValueError):
    """Raised for invalid target definitions."""


@dataclass(frozen=True)
class Target:
    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    test_command: str | None = None
    weight: int = 1


@dataclass(frozen=True)
class ImpactReport:
    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]
    unmatched_paths: tuple[str, ...]

    @property
    def affected(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.direct) | set(self.transitive)))


@dataclass(frozen=True)
class TestBatch:
    __test__ = False  # not a pytest test class

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


class _Unit(NamedTuple):
    weight: int
    command: str
    targets: tuple[str, ...]


@lru_cache(maxsize=None)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    segments = pattern.split("/")
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            parts.append(".*" if last else "(?:[^/]+/)*")
            continue
        regex = ""
        for char in segment:
            if char == "*":
                regex += "[^/]*"
            elif char == "?":
                regex += "[^/]"
            else:
                regex += re.escape(char)
        parts.append(regex if last else regex + "/")
    return re.compile("".join(parts) + r"\Z")


def glob_match(pattern: str, path: str) -> bool:
    """Return whether repository path ``path`` matches glob ``pattern``."""
    return _compile_glob(pattern).match(path) is not None


class TargetGraph:
    """Validated set of targets with reverse-dependency lookup."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name!r} weight must be >= 1")
            self.targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)

    def direct_targets(self, path: str) -> tuple[str, ...]:
        """Targets owning ``path``; the path is validated fail-closed."""
        validate_repo_path(path)
        return tuple(
            sorted(
                name
                for name, target in self.targets.items()
                if any(glob_match(pattern, path) for pattern in target.globs)
            )
        )

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """All targets reachable from ``names`` via reverse dependencies."""
        seen: set[str] = set()
        queue = deque(sorted(names))
        while queue:
            for dependent in sorted(self._dependents[queue.popleft()]):
                if dependent not in seen:
                    seen.add(dependent)
                    queue.append(dependent)
        return seen


def compute_impact(
    graph: TargetGraph,
    changes: Iterable[FileChange],
    root_patterns: Iterable[str] = DEFAULT_ROOT_PATTERNS,
) -> ImpactReport:
    """Compute direct and transitive targets affected by ``changes``."""
    root_patterns = tuple(root_patterns)
    paths = sorted({path for change in changes for path in change.paths})
    direct: set[str] = set()
    root_triggers: list[str] = []
    unmatched: list[str] = []
    for path in paths:
        owners = graph.direct_targets(path)
        direct.update(owners)
        if any(glob_match(pattern, path) for pattern in root_patterns):
            root_triggers.append(path)
        elif not owners:
            unmatched.append(path)
    if root_triggers:
        direct = set(graph.targets)
        transitive: set[str] = set()
    else:
        transitive = graph.dependents_closure(direct) - direct
    return ImpactReport(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_invalidated=bool(root_triggers),
        root_triggers=tuple(root_triggers),
        unmatched_paths=tuple(unmatched),
    )


def compute_impact_from_diff(
    graph: TargetGraph,
    diff_text: str,
    root_patterns: Iterable[str] = DEFAULT_ROOT_PATTERNS,
) -> ImpactReport:
    """Parse ``diff_text`` and compute its impact on ``graph``."""
    return compute_impact(graph, parse_unified_diff(diff_text), root_patterns)


def plan_test_batches(
    graph: TargetGraph,
    target_names: Iterable[str],
    max_batch_weight: int,
) -> tuple[TestBatch, ...]:
    """Pack targets' test commands into batches of at most ``max_batch_weight``.

    Uses first-fit decreasing over (weight desc, name asc), so the plan is
    deterministic.  Targets without a test command are skipped, identical
    commands run once, and a target heavier than the cap gets its own batch.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    by_command: dict[str, list[Target]] = {}
    for name in sorted(set(target_names)):
        target = graph.targets[name]
        if target.test_command:
            by_command.setdefault(target.test_command, []).append(target)
    # A shared command runs once, so it costs its heaviest owner's weight.
    units = sorted(
        (
            _Unit(max(t.weight for t in owners), command, tuple(t.name for t in owners))
            for command, owners in by_command.items()
        ),
        key=lambda unit: (-unit.weight, unit.targets, unit.command),
    )
    batches: list[list[_Unit]] = []
    loads: list[int] = []
    for unit in units:
        for index, load in enumerate(loads):
            if load + unit.weight <= max_batch_weight:
                batches[index].append(unit)
                loads[index] += unit.weight
                break
        else:
            batches.append([unit])
            loads.append(unit.weight)
    return tuple(
        TestBatch(
            targets=tuple(sorted(name for unit in batch for name in unit.targets)),
            weight=load,
            commands=tuple(unit.command for unit in batch),
        )
        for batch, load in zip(batches, loads)
    )
