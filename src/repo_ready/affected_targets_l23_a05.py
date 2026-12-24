"""Map parsed diff changes to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning files via glob
patterns and depending on other targets by name.  A target is *directly*
affected when a changed path matches one of its globs and *transitively*
affected when it depends, at any depth, on an affected target.

Changes to root configuration (lockfiles, ``pyproject.toml`` and similar,
see :data:`DEFAULT_ROOT_INVALIDATION_GLOBS`) invalidate every target.

:func:`plan_test_batches` turns the affected set into deterministic batches of
test commands: identical commands run once, and batches are packed
first-fit-decreasing by target weight up to a capacity.
"""

from __future__ import annotations

import fnmatch
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .diff_hunk_parser_l23_a05 import FileChange, validate_repo_path

DEFAULT_ROOT_INVALIDATION_GLOBS: tuple[str, ...] = (
    "requirements*.lock",
    "requirements*.txt",
    "poetry.lock",
    "Pipfile.lock",
    "uv.lock",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "tox.ini",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "go.sum",
    "WORKSPACE",
    "MODULE.bazel",
)


class TargetGraphError(ValueError):
    """Raised when the target configuration is inconsistent."""


@dataclass(frozen=True)
class Target:
    """A build target owning files matched by ``globs``."""

    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    test_command: str | None = None
    weight: int = 1


@dataclass(frozen=True)
class ImpactReport:
    """Result of mapping changed paths onto the target graph."""

    changed_paths: tuple[str, ...]
    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]
    unowned_paths: tuple[str, ...]

    @property
    def affected(self) -> tuple[str, ...]:
        """All affected target names, sorted."""
        return tuple(sorted(set(self.direct) | set(self.transitive)))


@dataclass(frozen=True)
class TestBatch:
    """One batch of de-duplicated test commands and the targets they cover."""

    __test__ = False  # not a pytest test class

    commands: tuple[str, ...]
    targets: tuple[str, ...]
    weight: int


def glob_match(path: str, pattern: str) -> bool:
    """Match a POSIX ``path`` against a segment-aware glob ``pattern``.

    ``*``, ``?`` and ``[...]`` match within one path segment; a ``**`` segment
    matches zero or more whole segments.  A trailing ``/`` matches everything
    beneath that directory.
    """
    if pattern.endswith("/"):
        pattern += "**"
    return _match_segments(path.split("/"), pattern.split("/"))


def _match_segments(parts: list[str], pats: list[str]) -> bool:
    if not pats:
        return not parts
    head, rest = pats[0], pats[1:]
    if head == "**":
        return any(_match_segments(parts[i:], rest) for i in range(len(parts) + 1))
    if not parts or not fnmatch.fnmatchcase(parts[0], head):
        return False
    return _match_segments(parts[1:], rest)


class TargetGraph:
    """Targets plus the reverse-dependency index used for propagation."""

    def __init__(
        self,
        targets: Iterable[Target],
        root_invalidation_globs: Iterable[str] = DEFAULT_ROOT_INVALIDATION_GLOBS,
    ) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name!r} weight must be >= 1")
            self.targets[target.name] = target
        self.root_invalidation_globs = tuple(root_invalidation_globs)
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(
                        f"target {target.name!r} depends on unknown target {dep!r}"
                    )
                self._dependents[dep].add(target.name)

    @classmethod
    def from_mapping(
        cls,
        config: Mapping[str, Mapping[str, object]],
        root_invalidation_globs: Iterable[str] = DEFAULT_ROOT_INVALIDATION_GLOBS,
    ) -> TargetGraph:
        """Build a graph from ``{name: {"globs": [...], "deps": [...], ...}}``."""
        targets = [
            Target(
                name=name,
                globs=tuple(spec.get("globs", ())),
                deps=tuple(spec.get("deps", ())),
                test_command=spec.get("test_command"),
                weight=int(spec.get("weight", 1)),
            )
            for name, spec in config.items()
        ]
        return cls(targets, root_invalidation_globs)

    def owners(self, path: str) -> tuple[str, ...]:
        """Sorted names of targets whose globs match ``path``."""
        return tuple(
            sorted(
                name
                for name, target in self.targets.items()
                if any(glob_match(path, pattern) for pattern in target.globs)
            )
        )

    def is_root_config(self, path: str) -> bool:
        return any(glob_match(path, pattern) for pattern in self.root_invalidation_globs)

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """Targets depending (at any depth) on ``names``, excluding ``names``."""
        seeds = set(names)
        seen: set[str] = set()
        queue = deque(sorted(seeds))
        while queue:
            for dependent in sorted(self._dependents[queue.popleft()]):
                if dependent not in seen and dependent not in seeds:
                    seen.add(dependent)
                    queue.append(dependent)
        return seen


def changed_paths(changes: Iterable[FileChange]) -> tuple[str, ...]:
    """Sorted unique paths touched by ``changes`` (both sides of renames)."""
    return tuple(sorted({path for change in changes for path in change.paths}))


def compute_impact(graph: TargetGraph, changes: Iterable[FileChange]) -> ImpactReport:
    """Compute direct and transitive affected targets for ``changes``.

    Paths are re-validated so hand-built :class:`FileChange` objects cannot
    smuggle traversal paths past the parser.
    """
    paths = changed_paths(changes)
    for path in paths:
        validate_repo_path(path)

    root_triggers = tuple(path for path in paths if graph.is_root_config(path))
    direct: set[str] = set()
    unowned: list[str] = []
    for path in paths:
        owners = graph.owners(path)
        direct.update(owners)
        if not owners and path not in root_triggers:
            unowned.append(path)

    if root_triggers:
        transitive = set(graph.targets) - direct
    else:
        transitive = graph.dependents_closure(direct)
    return ImpactReport(
        changed_paths=paths,
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_invalidated=bool(root_triggers),
        root_triggers=root_triggers,
        unowned_paths=tuple(unowned),
    )


def plan_test_batches(
    graph: TargetGraph, affected: Iterable[str], max_batch_weight: int
) -> tuple[TestBatch, ...]:
    """Pack the affected targets' test commands into deterministic batches.

    Targets sharing a command are merged and run once, weighted by their
    heaviest member.  Commands are placed heaviest first (ties by command
    text) into the first batch with room; a command heavier than
    ``max_batch_weight`` gets a batch of its own.  Targets without a
    ``test_command`` contribute nothing.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    by_command: dict[str, list[Target]] = {}
    for name in sorted(set(affected)):
        if name not in graph.targets:
            raise TargetGraphError(f"unknown target: {name!r}")
        target = graph.targets[name]
        if target.test_command:
            by_command.setdefault(target.test_command, []).append(target)

    units = sorted(
        (
            (max(t.weight for t in members), command, [t.name for t in members])
            for command, members in by_command.items()
        ),
        key=lambda unit: (-unit[0], unit[1]),
    )

    batches: list[TestBatch] = []
    for weight, command, names in units:
        for index, batch in enumerate(batches):
            if batch.weight + weight <= max_batch_weight:
                batches[index] = TestBatch(
                    commands=batch.commands + (command,),
                    targets=tuple(sorted(batch.targets + tuple(names))),
                    weight=batch.weight + weight,
                )
                break
        else:
            batches.append(TestBatch((command,), tuple(names), weight))
    return tuple(batches)


def impact_test_plan(
    graph: TargetGraph, changes: Iterable[FileChange], max_batch_weight: int
) -> tuple[ImpactReport, tuple[TestBatch, ...]]:
    """Convenience wrapper: impact report plus its batched test plan."""
    report = compute_impact(graph, changes)
    return report, plan_test_batches(graph, report.affected, max_batch_weight)
