"""Map parsed diff changes to affected build targets and a minimal test plan.

Targets own files through glob patterns (``*`` and ``?`` stay within one path
segment, ``**`` spans any number of segments) and depend on other targets.  A
change to a file owned by a target affects it *directly*; every target that
depends on an affected target, at any depth, is affected *transitively*.

Changes to root-level configuration such as lockfiles invalidate every target.
The resulting set is packed into deterministic test batches by target weight
using first-fit decreasing, with duplicate test commands collapsed.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_c05 import FileChange, validate_repo_path

DEFAULT_ROOT_CONFIG_PATTERNS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "tox.ini",
    "requirements*.txt",
    "requirements.lock",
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
    ".github/workflows/**",
)


@lru_cache(maxsize=512)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            parts.append("(?:[^/]+/)*")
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


def match_glob(path: str, pattern: str) -> bool:
    """Return whether repository-relative ``path`` matches glob ``pattern``."""
    return _compile_glob(pattern).match(validate_repo_path(path)) is not None


@dataclass(frozen=True)
class Target:
    """A build target owning files by glob and depending on other targets."""

    name: str
    patterns: tuple[str, ...]
    deps: tuple[str, ...] = ()
    test_command: str = ""
    weight: int = 1


@dataclass(frozen=True)
class Impact:
    """Affected targets for a set of changes, each tuple sorted by name."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated_by: tuple[str, ...]
    unowned_paths: tuple[str, ...]

    @property
    def affected(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


@dataclass(frozen=True)
class TestBatch:
    """A group of targets run together and their de-duplicated commands."""

    __test__ = False

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


class TargetGraph:
    """Target dependency graph with reverse-dependency lookups."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise ValueError(f"duplicate target: {target.name}")
            if target.weight < 1:
                raise ValueError(f"target weight must be positive: {target.name}")
            self.targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise ValueError(f"target {target.name} depends on unknown {dep}")
                self._dependents[dep].add(target.name)

    def owners(self, path: str) -> tuple[str, ...]:
        """Names of targets whose patterns match ``path``."""
        return tuple(
            sorted(
                name
                for name, target in self.targets.items()
                if any(match_glob(path, pattern) for pattern in target.patterns)
            )
        )

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """All targets reachable through reverse dependencies, excluding ``names``."""
        seeds = set(names)
        seen: set[str] = set()
        queue = deque(sorted(seeds))
        while queue:
            for dependent in sorted(self._dependents[queue.popleft()]):
                if dependent not in seen:
                    seen.add(dependent)
                    queue.append(dependent)
        return seen - seeds


def compute_impact(
    changes: Iterable[FileChange],
    graph: TargetGraph,
    root_config_patterns: Iterable[str] = DEFAULT_ROOT_CONFIG_PATTERNS,
) -> Impact:
    """Compute direct and transitive targets affected by ``changes``.

    Both sides of a rename are considered, so moving a file between targets
    affects both.  Any path matching ``root_config_patterns`` affects every
    target directly.
    """
    root_patterns = tuple(root_config_patterns)
    direct: set[str] = set()
    root_hits: set[str] = set()
    unowned: set[str] = set()
    for change in changes:
        for path in change.paths:
            if any(match_glob(path, pattern) for pattern in root_patterns):
                root_hits.add(path)
                continue
            owners = graph.owners(path)
            if not owners:
                unowned.add(path)
            direct.update(owners)
    if root_hits:
        direct = set(graph.targets)
    return Impact(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(graph.dependents_closure(direct))),
        root_invalidated_by=tuple(sorted(root_hits)),
        unowned_paths=tuple(sorted(unowned)),
    )


def plan_test_batches(
    graph: TargetGraph, names: Iterable[str], max_batch_weight: int
) -> list[TestBatch]:
    """Pack targets with test commands into batches of at most ``max_batch_weight``.

    Targets are placed heaviest first (ties by name) into the first batch with
    room; a target heavier than the limit gets a batch of its own.  The output
    is identical for identical inputs regardless of iteration order.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be positive")
    requested = set(names)
    unknown = sorted(requested - set(graph.targets))
    if unknown:
        raise ValueError(f"unknown targets: {', '.join(unknown)}")
    candidates = sorted(
        (graph.targets[name] for name in requested if graph.targets[name].test_command),
        key=lambda target: (-target.weight, target.name),
    )
    bins: list[list[Target]] = []
    loads: list[int] = []
    for target in candidates:
        for index, load in enumerate(loads):
            if load + target.weight <= max_batch_weight:
                bins[index].append(target)
                loads[index] += target.weight
                break
        else:
            bins.append([target])
            loads.append(target.weight)
    return [
        TestBatch(
            targets=tuple(sorted(target.name for target in members)),
            commands=tuple(sorted({target.test_command for target in members})),
            weight=load,
        )
        for members, load in zip(bins, loads)
    ]
