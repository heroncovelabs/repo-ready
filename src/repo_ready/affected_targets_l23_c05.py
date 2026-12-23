"""Map parsed diff files to affected build targets and batched test commands.

A :class:`TargetGraph` holds build targets, each owning source globs, a test
command, a weight (relative test cost) and dependencies on other targets.

* A target is *directly* affected when a changed path matches one of its globs.
  Renames count both the old and the new path; deletions count the old path.
* A target is *transitively* affected when anything it depends on (directly or
  through a chain) is affected.
* A change to a root config (global lockfile or build config) invalidates every
  target.

:func:`plan_test_batches` turns affected targets into a deterministic, minimal
test plan: identical commands run once, and commands are packed into batches
no heavier than ``max_batch_weight`` using first-fit decreasing by weight.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_c05 import FileChange, parse_unified_diff, validate_path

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
    "go.mod",
    "go.sum",
    "WORKSPACE",
    "MODULE.bazel",
)


class TargetGraphError(ValueError):
    """Raised for invalid target definitions (duplicates, unknown deps, cycles)."""


@dataclass(frozen=True)
class Target:
    name: str
    globs: tuple[str, ...]
    test_command: str
    deps: tuple[str, ...] = ()
    weight: int = 1


@dataclass(frozen=True)
class AffectedTargets:
    """Result of an impact computation; all name tuples are sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...] = ()

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


@dataclass(frozen=True)
class TestBatch:
    __test__ = False  # not a pytest test class

    commands: tuple[str, ...]
    targets: tuple[str, ...]
    weight: int


def match_glob(pattern: str, path: str) -> bool:
    """Match ``path`` against a segment-aware glob.

    ``*`` and ``?`` never cross ``/``; ``**`` matches any number of segments.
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
    def __init__(
        self,
        targets: Iterable[Target],
        root_configs: Sequence[str] = DEFAULT_ROOT_CONFIGS,
    ) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name!r} weight must be >= 1")
            self.targets[target.name] = target
        self.root_configs = tuple(root_configs)
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(
                        f"target {target.name!r} depends on unknown target {dep!r}"
                    )
                self._dependents[dep].add(target.name)
        self._check_acyclic()

    def _check_acyclic(self) -> None:
        pending = {name: len(set(t.deps)) for name, t in self.targets.items()}
        ready = [name for name, count in pending.items() if count == 0]
        visited = 0
        while ready:
            name = ready.pop()
            visited += 1
            for dependent in self._dependents[name]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    ready.append(dependent)
        if visited != len(self.targets):
            cyclic = sorted(name for name, count in pending.items() if count > 0)
            raise TargetGraphError(f"dependency cycle among targets: {cyclic}")

    def owners(self, path: str) -> tuple[str, ...]:
        """Names of targets whose globs match ``path``."""
        return tuple(
            sorted(
                name
                for name, target in self.targets.items()
                if any(match_glob(glob, path) for glob in target.globs)
            )
        )

    def affected(self, changes: Iterable[FileChange]) -> AffectedTargets:
        paths = sorted(
            {validate_path(path) for change in changes for path in change.paths}
        )
        triggers = tuple(
            path
            for path in paths
            if any(match_glob(glob, path) for glob in self.root_configs)
        )
        if triggers:
            return AffectedTargets(
                direct=tuple(sorted(self.targets)),
                transitive=(),
                root_invalidated=True,
                root_triggers=triggers,
            )
        direct = {name for path in paths for name in self.owners(path)}
        reached = set(direct)
        frontier = list(direct)
        while frontier:
            for dependent in self._dependents[frontier.pop()]:
                if dependent not in reached:
                    reached.add(dependent)
                    frontier.append(dependent)
        return AffectedTargets(
            direct=tuple(sorted(direct)),
            transitive=tuple(sorted(reached - direct)),
            root_invalidated=False,
        )


def plan_test_batches(
    graph: TargetGraph, names: Iterable[str], max_batch_weight: int
) -> tuple[TestBatch, ...]:
    """Pack the tests of ``names`` into deterministic weight-bounded batches.

    Targets sharing a test command run it once, costing the heaviest of their
    weights.  A command heavier than ``max_batch_weight`` gets its own batch.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    units: dict[str, tuple[int, set[str]]] = {}
    for name in names:
        if name not in graph.targets:
            raise TargetGraphError(f"unknown target: {name!r}")
        target = graph.targets[name]
        weight, owners = units.get(target.test_command, (0, set()))
        units[target.test_command] = (max(weight, target.weight), owners | {name})

    batches: list[TestBatch] = []
    for command, (weight, owners) in sorted(
        units.items(), key=lambda item: (-item[1][0], item[0])
    ):
        for position, batch in enumerate(batches):
            if batch.weight + weight <= max_batch_weight:
                batches[position] = TestBatch(
                    commands=(*batch.commands, command),
                    targets=tuple(sorted({*batch.targets, *owners})),
                    weight=batch.weight + weight,
                )
                break
        else:
            batches.append(TestBatch((command,), tuple(sorted(owners)), weight))
    return tuple(batches)


def plan_from_diff(
    diff_text: str, graph: TargetGraph, max_batch_weight: int
) -> tuple[AffectedTargets, tuple[TestBatch, ...]]:
    """Parse ``diff_text`` and return its impact and the batched test plan."""
    impact = graph.affected(parse_unified_diff(diff_text))
    return impact, plan_test_batches(graph, impact.all, max_batch_weight)
