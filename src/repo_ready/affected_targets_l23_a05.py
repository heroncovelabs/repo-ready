"""Map parsed diff changes to affected build targets and a batched test plan.

A :class:`TargetGraph` holds build targets, each owning a set of glob patterns
and depending on other targets.  A changed file *directly* affects every target
whose globs match it; every target that depends (transitively) on an affected
target is affected too.  Changes to root configuration files such as global
lockfiles invalidate every target.

``plan_test_batches`` packs the affected targets into deterministic batches no
heavier than a weight budget using first-fit decreasing, and emits each
batch's de-duplicated test commands.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_a05 import FileChange, parse_unified_diff, validate_path

DEFAULT_ROOT_CONFIG_PATTERNS: tuple[str, ...] = (
    "requirements.lock",
    "requirements*.txt",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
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
    ".github/workflows/**",
)


class TargetGraphError(ValueError):
    """Raised for duplicate targets, unknown dependencies or dependency cycles."""


@dataclass(frozen=True)
class Target:
    """A build target owning files matched by ``globs``."""

    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""

    @property
    def command(self) -> str:
        return self.test_command or f"pytest -q {self.name}"


@dataclass(frozen=True)
class AffectedTargets:
    """Result of mapping changed paths onto the target graph."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]
    unowned_paths: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


@dataclass(frozen=True)
class TestBatch:
    """A group of targets whose combined weight fits the batch budget."""

    __test__ = False  # not a pytest test class

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


@lru_cache(maxsize=512)
def _glob_regex(pattern: str) -> re.Pattern[str]:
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
    return re.compile("".join(parts))


def glob_match(pattern: str, path: str) -> bool:
    """Match ``path`` against ``pattern``; ``*``/``?`` stop at ``/``, ``**`` does not."""
    return _glob_regex(pattern).fullmatch(path) is not None


class TargetGraph:
    """Build targets plus their dependency edges, validated on construction."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name}")
            if target.weight <= 0:
                raise TargetGraphError(f"target weight must be positive: {target.name}")
            self.targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"{target.name} depends on unknown target {dep}")
                self._dependents[dep].add(target.name)
        self._check_acyclic()

    def _check_acyclic(self) -> None:
        state: dict[str, int] = {}  # 1 = visiting, 2 = done

        def visit(name: str, trail: tuple[str, ...]) -> None:
            if state.get(name) == 2:
                return
            if state.get(name) == 1:
                cycle = " -> ".join((*trail[trail.index(name) :], name))
                raise TargetGraphError(f"dependency cycle: {cycle}")
            state[name] = 1
            for dep in self.targets[name].deps:
                visit(dep, (*trail, name))
            state[name] = 2

        for name in sorted(self.targets):
            visit(name, ())

    def owners(self, path: str) -> tuple[str, ...]:
        """Targets whose globs match ``path``."""
        return tuple(
            sorted(
                name
                for name, target in self.targets.items()
                if any(glob_match(pattern, path) for pattern in target.globs)
            )
        )

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """Every target that depends, directly or transitively, on ``names``."""
        seen: set[str] = set()
        stack = list(names)
        while stack:
            for dependent in self._dependents[stack.pop()]:
                if dependent not in seen:
                    seen.add(dependent)
                    stack.append(dependent)
        return seen


def _changed_paths(changes: Iterable[FileChange]) -> list[str]:
    paths: dict[str, None] = {}
    for change in changes:
        for path in change.paths:
            paths[validate_path(path)] = None
    return list(paths)


def compute_affected(
    changes: Iterable[FileChange],
    graph: TargetGraph,
    root_patterns: Sequence[str] = DEFAULT_ROOT_CONFIG_PATTERNS,
) -> AffectedTargets:
    """Compute direct and transitive targets affected by ``changes``.

    Both sides of a rename and the removed path of a deletion count as changed.
    """
    paths = _changed_paths(changes)
    root_triggers = tuple(
        sorted(p for p in paths if any(glob_match(pat, p) for pat in root_patterns))
    )
    direct: set[str] = set()
    unowned: list[str] = []
    for path in paths:
        owners = graph.owners(path)
        direct.update(owners)
        if not owners and path not in root_triggers:
            unowned.append(path)

    if root_triggers:
        direct = set(graph.targets)
        transitive: set[str] = set()
    else:
        transitive = graph.dependents_closure(direct) - direct
    return AffectedTargets(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_invalidated=bool(root_triggers),
        root_triggers=root_triggers,
        unowned_paths=tuple(sorted(unowned)),
    )


def plan_test_batches(
    graph: TargetGraph, names: Iterable[str], max_batch_weight: int
) -> tuple[TestBatch, ...]:
    """Pack ``names`` into the fewest batches the first-fit decreasing rule finds.

    Targets are ordered by descending weight then name, so the plan is
    deterministic.  A target heavier than the budget gets a batch of its own.
    """
    if max_batch_weight <= 0:
        raise ValueError("max_batch_weight must be positive")
    ordered = sorted(set(names), key=lambda n: (-graph.targets[n].weight, n))
    bins: list[list[Target]] = []
    loads: list[int] = []
    for name in ordered:
        target = graph.targets[name]
        for index, load in enumerate(loads):
            if load + target.weight <= max_batch_weight:
                bins[index].append(target)
                loads[index] += target.weight
                break
        else:
            bins.append([target])
            loads.append(target.weight)
    return tuple(
        TestBatch(
            targets=tuple(t.name for t in members),
            weight=load,
            commands=tuple(dict.fromkeys(t.command for t in members)),
        )
        for members, load in zip(bins, loads)
    )


def plan_from_diff(
    diff_text: str,
    graph: TargetGraph,
    max_batch_weight: int,
    root_patterns: Sequence[str] = DEFAULT_ROOT_CONFIG_PATTERNS,
) -> tuple[AffectedTargets, tuple[TestBatch, ...]]:
    """Parse ``diff_text`` and return the affected targets and their test batches."""
    affected = compute_affected(parse_unified_diff(diff_text), graph, root_patterns)
    return affected, plan_test_batches(graph, affected.all, max_batch_weight)
