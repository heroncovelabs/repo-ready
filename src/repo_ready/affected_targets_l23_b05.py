"""Map parsed diff files to affected build targets and minimal test batches.

A :class:`TargetGraph` holds build targets, each owning files via glob
patterns and depending on other targets.  :func:`compute_affected` matches the
paths of :class:`~repo_ready.diff_hunk_parser_l23_b05.FileChange` objects
against those globs (both sides of renames, the removed path of deletions) to
find *direct* targets, then walks reverse dependencies to find *transitive*
ones.  A change to a root config or lockfile invalidates every target.

:func:`plan_test_batches` packs the affected targets' test commands into
batches bounded by a total weight using first-fit decreasing, ordered by
``(-weight, name)`` so the plan is deterministic.

Globs are matched against full repository-relative POSIX paths: ``*`` and
``?`` never cross ``/``, ``**`` matches any number of path segments.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_b05 import FileChange, validate_path

DEFAULT_ROOT_CONFIG_GLOBS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "tox.ini",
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
    """Raised when the target definitions are inconsistent."""


@dataclass(frozen=True)
class Target:
    """A build target owning files matched by ``globs``."""

    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    weight: int = 1
    test_command: str | None = None


@dataclass(frozen=True)
class AffectedTargets:
    """Result of mapping a diff onto a :class:`TargetGraph`."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]
    unowned_paths: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        """Every affected target name, sorted."""
        return tuple(sorted(set(self.direct) | set(self.transitive)))


@dataclass(frozen=True)
class TestBatch:
    """A group of targets whose test commands run together."""

    __test__ = False

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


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
    return re.compile("".join(parts) + r"\Z")


def glob_match(path: str, pattern: str) -> bool:
    """Return whether repository path ``path`` matches glob ``pattern``."""
    return _compile_glob(pattern).match(path) is not None


class TargetGraph:
    """Build targets plus the reverse dependency edges between them."""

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
                    raise TargetGraphError(
                        f"target {target.name!r} depends on unknown target {dep!r}"
                    )
                self._dependents[dep].add(target.name)

    @classmethod
    def from_mapping(cls, spec: Mapping[str, Mapping[str, object]]) -> TargetGraph:
        """Build a graph from ``{name: {"globs": [...], "deps": [...], ...}}``."""
        return cls(
            Target(
                name=name,
                globs=tuple(entry.get("globs", ())),
                deps=tuple(entry.get("deps", ())),
                weight=int(entry.get("weight", 1)),
                test_command=entry.get("test_command"),
            )
            for name, entry in spec.items()
        )

    def owners(self, path: str) -> set[str]:
        """Names of targets whose globs match ``path``."""
        return {
            name
            for name, target in self.targets.items()
            if any(glob_match(path, pattern) for pattern in target.globs)
        }

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """Targets that transitively depend on any of ``names`` (excluding them)."""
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
) -> AffectedTargets:
    """Compute direct and transitive targets affected by ``changes``."""
    root_patterns = tuple(root_globs)
    paths = sorted({validate_path(path) for change in changes for path in change.paths})
    direct: set[str] = set()
    unowned: list[str] = []
    triggers: list[str] = []
    for path in paths:
        if any(glob_match(path, pattern) for pattern in root_patterns):
            triggers.append(path)
        owners = graph.owners(path)
        if not owners:
            unowned.append(path)
        direct |= owners
    if triggers:
        transitive = set(graph.targets) - direct
    else:
        transitive = graph.dependents_closure(direct)
    return AffectedTargets(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_invalidated=bool(triggers),
        root_triggers=tuple(triggers),
        unowned_paths=tuple(path for path in unowned if path not in triggers),
    )


def plan_test_batches(
    affected: AffectedTargets, graph: TargetGraph, max_batch_weight: int
) -> list[TestBatch]:
    """Pack affected targets with test commands into weight-bounded batches.

    Uses first-fit decreasing over ``(-weight, name)``; a target heavier than
    ``max_batch_weight`` gets a batch of its own.  Duplicate commands within a
    batch are collapsed.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    candidates = sorted(
        (graph.targets[name] for name in affected.all if graph.targets[name].test_command),
        key=lambda target: (-target.weight, target.name),
    )
    bins: list[list[Target]] = []
    loads: list[int] = []
    for target in candidates:
        for position, load in enumerate(loads):
            if load + target.weight <= max_batch_weight:
                bins[position].append(target)
                loads[position] += target.weight
                break
        else:
            bins.append([target])
            loads.append(target.weight)
    return [
        TestBatch(
            targets=tuple(target.name for target in members),
            weight=load,
            commands=tuple(dict.fromkeys(target.test_command for target in members)),
        )
        for members, load in zip(bins, loads)
    ]
