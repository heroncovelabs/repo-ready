"""Map parsed diff changes to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning a set of path globs,
depending on other targets and carrying a test command and weight.  Changed
paths select *direct* targets by glob; every target that depends on a direct
target, directly or through other targets, is *transitively* affected.

Changes to root configuration files (lockfiles, global build configs) cannot
be attributed to a single target, so they invalidate every target.

:func:`plan_test_batches` packs the affected targets into deterministic
batches whose total weight stays within a budget, deduplicating identical
test commands so each batch runs the minimal set of commands.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_d05 import FileChange, UnsafePathError, parse_diff, validate_repo_path

DEFAULT_ROOT_CONFIGS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "requirements*.txt",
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
    "tox.ini",
    "conftest.py",
)


class TargetGraphError(ValueError):
    """Raised when the target definitions are inconsistent."""


@dataclass(frozen=True)
class Target:
    """A build target owning ``globs`` and depending on targets in ``deps``."""

    name: str
    globs: tuple[str, ...]
    test_command: str
    deps: tuple[str, ...] = ()
    weight: int = 1


@dataclass(frozen=True)
class AffectedTargets:
    """Affected target names, each tuple sorted for determinism."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]
    unowned_paths: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.direct) | set(self.transitive)))


@dataclass(frozen=True)
class TestBatch:
    """Targets executed together and the distinct commands that cover them."""

    __test__ = False  # not a pytest test class

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


def glob_match(pattern: str, path: str) -> bool:
    """Match a POSIX ``path`` against a glob.

    ``*`` and ``?`` never cross ``/``; ``**`` matches any number of whole
    directories (``src/**`` matches everything below ``src``).
    """
    return _compile_glob(pattern).fullmatch(path) is not None


@lru_cache(maxsize=None)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("/**", index) and index + 3 == len(pattern):
            parts.append("(?:/.*)?")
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


class TargetGraph:
    """Validated set of targets with reverse-dependency lookups."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self._targets: dict[str, Target] = {}
        for target in targets:
            if not target.name:
                raise TargetGraphError("target name must be non-empty")
            if target.name in self._targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name!r} weight must be >= 1")
            if not target.test_command.strip():
                raise TargetGraphError(f"target {target.name!r} needs a test command")
            for pattern in target.globs:
                validate_repo_path(pattern)
            self._targets[target.name] = target

        self._dependents: dict[str, set[str]] = {name: set() for name in self._targets}
        for target in self._targets.values():
            for dep in target.deps:
                if dep not in self._targets:
                    raise TargetGraphError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._targets))

    def __getitem__(self, name: str) -> Target:
        return self._targets[name]

    def owners(self, path: str) -> tuple[str, ...]:
        """Sorted names of targets whose globs match ``path``."""
        return tuple(
            name
            for name in self.names
            if any(glob_match(pattern, path) for pattern in self._targets[name].globs)
        )

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """All targets depending on ``names`` directly or transitively."""
        seen: set[str] = set()
        stack = list(names)
        while stack:
            for dependent in self._dependents[stack.pop()]:
                if dependent not in seen:
                    seen.add(dependent)
                    stack.append(dependent)
        return seen


def compute_affected(
    changes: Iterable[FileChange],
    graph: TargetGraph,
    root_configs: Sequence[str] = DEFAULT_ROOT_CONFIGS,
) -> AffectedTargets:
    """Compute direct and transitive targets affected by ``changes``.

    Both sides of a rename are considered, so moving a file between targets
    affects the old and the new owner.  Deletions use the removed path.
    Unsafe paths raise :class:`UnsafePathError` even for hand-built changes.
    """
    paths: set[str] = set()
    for change in changes:
        for path in change.touched_paths:
            paths.add(validate_repo_path(path))

    root_triggers = sorted(
        path for path in paths if any(glob_match(pattern, path) for pattern in root_configs)
    )
    if root_triggers:
        return AffectedTargets(
            direct=graph.names,
            transitive=(),
            root_invalidated=True,
            root_triggers=tuple(root_triggers),
            unowned_paths=(),
        )

    direct: set[str] = set()
    unowned: list[str] = []
    for path in sorted(paths):
        owners = graph.owners(path)
        if not owners:
            unowned.append(path)
        direct.update(owners)
    transitive = graph.dependents_closure(direct) - direct
    return AffectedTargets(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_invalidated=False,
        root_triggers=(),
        unowned_paths=tuple(unowned),
    )


def affected_from_diff(
    diff_text: str,
    graph: TargetGraph,
    root_configs: Sequence[str] = DEFAULT_ROOT_CONFIGS,
) -> AffectedTargets:
    """Parse ``diff_text`` and compute the affected targets."""
    return compute_affected(parse_diff(diff_text), graph, root_configs)


def plan_test_batches(
    names: Iterable[str],
    graph: TargetGraph,
    max_batch_weight: int,
) -> tuple[TestBatch, ...]:
    """Pack targets into batches of at most ``max_batch_weight``.

    Uses first-fit decreasing over targets ordered by ``(-weight, name)`` so
    the result is deterministic.  A target heavier than the budget gets a
    batch of its own.  Identical test commands within a batch run once.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    ordered = sorted(set(names), key=lambda name: (-graph[name].weight, name))

    bins: list[list[str]] = []
    loads: list[int] = []
    for name in ordered:
        weight = graph[name].weight
        for position, load in enumerate(loads):
            if load + weight <= max_batch_weight:
                bins[position].append(name)
                loads[position] += weight
                break
        else:
            bins.append([name])
            loads.append(weight)

    batches: list[TestBatch] = []
    for members, load in zip(bins, loads):
        commands = dict.fromkeys(graph[name].test_command for name in sorted(members))
        batches.append(TestBatch(targets=tuple(sorted(members)), commands=tuple(commands), weight=load))
    return tuple(batches)


__all__ = [
    "DEFAULT_ROOT_CONFIGS",
    "AffectedTargets",
    "Target",
    "TargetGraph",
    "TargetGraphError",
    "TestBatch",
    "UnsafePathError",
    "affected_from_diff",
    "compute_affected",
    "glob_match",
    "plan_test_batches",
]
