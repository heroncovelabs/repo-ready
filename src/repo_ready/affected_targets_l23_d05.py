"""Map parsed diff changes to affected build targets and batched test commands.

A :class:`TargetGraph` holds named targets, each owning source globs, a list
of targets it depends on, a test weight and a test command.  A file change
*directly* affects every target whose globs match one of its touched paths
(both sides of a rename, the old path of a deletion); every target that
depends on an affected target, transitively, is affected too.  Changes to
root configuration files (lockfiles, global build configs) invalidate every
target.

:func:`plan_test_batches` packs affected targets into deterministic batches
whose total weight stays within a budget, using first-fit decreasing order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_d05 import FileChange, validate_repo_path

DEFAULT_ROOT_GLOBS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "requirements*.txt",
    "requirements.lock",
    "poetry.lock",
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
    ".bazelrc",
    "conftest.py",
    "tox.ini",
)


class TargetGraphError(ValueError):
    """Raised for invalid target definitions or planning parameters."""


@lru_cache(maxsize=None)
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
    return re.compile("".join(parts) + r"\Z")


def match_glob(path: str, pattern: str) -> bool:
    """Return whether repository-relative ``path`` matches ``pattern``.

    Patterns are anchored at the repository root: ``*`` and ``?`` never cross
    ``/``, while ``**`` matches any number of directories.
    """
    return _glob_regex(pattern).match(path) is not None


@dataclass(frozen=True)
class Target:
    """A build target with source globs, dependencies and a test command."""

    name: str
    globs: tuple[str, ...]
    test_command: str
    deps: tuple[str, ...] = ()
    weight: int = 1


@dataclass(frozen=True)
class ImpactResult:
    """Affected targets for a set of changes, each tuple sorted by name."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]

    @property
    def affected(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


@dataclass(frozen=True)
class TestBatch:
    """A group of targets run together, with deduplicated commands."""

    __test__ = False  # not a pytest test class

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


class TargetGraph:
    """Targets plus reverse-dependency edges for impact propagation."""

    def __init__(self, targets: Iterable[Target], root_globs: Sequence[str] = DEFAULT_ROOT_GLOBS) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name}")
            if isinstance(target.weight, bool) or not isinstance(target.weight, int) or target.weight < 1:
                raise TargetGraphError(f"target {target.name} weight must be a positive integer")
            self.targets[target.name] = target
        self.root_globs = tuple(root_globs)
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"target {target.name} depends on unknown target {dep}")
                self._dependents[dep].add(target.name)

    def owners(self, path: str) -> set[str]:
        """Targets whose globs match ``path``."""
        return {
            name
            for name, target in self.targets.items()
            if any(match_glob(path, pattern) for pattern in target.globs)
        }

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """All targets that transitively depend on any of ``names``."""
        seen: set[str] = set()
        stack = list(names)
        while stack:
            for dependent in self._dependents[stack.pop()]:
                if dependent not in seen:
                    seen.add(dependent)
                    stack.append(dependent)
        return seen

    def affected(self, changes: Iterable[FileChange]) -> ImpactResult:
        """Compute direct and transitive impact of ``changes``.

        Paths are re-validated so unsafe ``FileChange`` objects built outside
        the parser are rejected with :class:`PathTraversalError`.
        """
        direct: set[str] = set()
        root_triggers: set[str] = set()
        for change in changes:
            for path in change.touched_paths:
                validate_repo_path(path)
                if any(match_glob(path, pattern) for pattern in self.root_globs):
                    root_triggers.add(path)
                direct |= self.owners(path)
        if root_triggers:
            transitive = set(self.targets) - direct
        else:
            transitive = self.dependents_closure(direct) - direct
        return ImpactResult(
            direct=tuple(sorted(direct)),
            transitive=tuple(sorted(transitive)),
            root_invalidated=bool(root_triggers),
            root_triggers=tuple(sorted(root_triggers)),
        )


def plan_test_batches(graph: TargetGraph, names: Iterable[str], max_batch_weight: int) -> list[TestBatch]:
    """Pack ``names`` into batches of total weight <= ``max_batch_weight``.

    Targets are placed heaviest-first (ties broken by name) into the first
    batch with room; a target heavier than the budget gets its own batch.
    The result is deterministic for a given graph and name set.
    """
    if isinstance(max_batch_weight, bool) or not isinstance(max_batch_weight, int) or max_batch_weight < 1:
        raise TargetGraphError("max_batch_weight must be a positive integer")
    wanted = set(names)
    unknown = sorted(wanted - set(graph.targets))
    if unknown:
        raise TargetGraphError(f"unknown targets: {', '.join(unknown)}")
    ordered = sorted(
        (graph.targets[name] for name in wanted),
        key=lambda target: (-target.weight, target.name),
    )
    bins: list[list[Target]] = []
    loads: list[int] = []
    for target in ordered:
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
            targets=tuple(target.name for target in members),
            weight=load,
            commands=tuple(dict.fromkeys(target.test_command for target in members)),
        )
        for members, load in zip(bins, loads)
    ]
