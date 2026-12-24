"""Map parsed diff files to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning a set of glob
patterns and depending on other targets.  Changed paths are matched against
the globs to find *directly* affected targets; every target that depends on
one of those (transitively) is *transitively* affected.  Changes to a root
configuration file (lockfiles, project configs) invalidate every target.

:func:`plan_test_batches` packs the affected targets into deterministic
batches bounded by a total weight, using first-fit decreasing so the number
of batches stays small.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_b05 import FileChange, parse_unified_diff, validate_path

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
    "tox.ini",
    "conftest.py",
)


class TargetGraphError(ValueError):
    """Raised for an invalid target definition (duplicate or unknown target)."""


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
    """Result of impact analysis; all name tuples are sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...] = ()

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.direct) | set(self.transitive)))


@dataclass(frozen=True)
class TargetBatch:
    """A group of targets whose tests run together."""

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


@lru_cache(maxsize=None)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    """Translate a path glob to a regex.

    ``*`` and ``?`` never cross ``/``; ``**`` matches any number of path
    segments (including none when written as ``**/``).
    """
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def glob_match(path: str, pattern: str) -> bool:
    """Return True if ``path`` matches ``pattern`` in full."""
    return _compile_glob(pattern).match(path) is not None


class TargetGraph:
    """Targets plus their reverse dependency edges."""

    def __init__(
        self,
        targets: Iterable[Target],
        root_configs: Sequence[str] = DEFAULT_ROOT_CONFIGS,
    ) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name}")
            if target.weight < 1:
                raise TargetGraphError(f"target weight must be >= 1: {target.name}")
            self.targets[target.name] = target
        self.root_configs = tuple(root_configs)
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"{target.name} depends on unknown target {dep}")
                self._dependents[dep].add(target.name)

    def owners(self, path: str) -> set[str]:
        """Targets whose globs match ``path``."""
        return {
            target.name
            for target in self.targets.values()
            if any(glob_match(path, pattern) for pattern in target.globs)
        }

    def is_root_config(self, path: str) -> bool:
        return any(glob_match(path, pattern) for pattern in self.root_configs)

    def affected(self, changes: Iterable[FileChange]) -> AffectedTargets:
        """Compute direct and transitive targets affected by ``changes``.

        Both sides of a rename are considered, so moving a file between
        targets affects the source and the destination.
        """
        paths = sorted({validate_path(p) for change in changes for p in change.paths})
        triggers = tuple(p for p in paths if self.is_root_config(p))
        if triggers:
            return AffectedTargets(
                direct=tuple(sorted(self.targets)),
                transitive=(),
                root_invalidated=True,
                root_triggers=triggers,
            )
        direct: set[str] = set()
        for path in paths:
            direct |= self.owners(path)
        reached: set[str] = set()
        stack = sorted(direct)
        while stack:
            for dependent in self._dependents[stack.pop()]:
                if dependent not in direct and dependent not in reached:
                    reached.add(dependent)
                    stack.append(dependent)
        return AffectedTargets(
            direct=tuple(sorted(direct)),
            transitive=tuple(sorted(reached)),
            root_invalidated=False,
        )


def plan_test_batches(
    graph: TargetGraph, names: Iterable[str], max_batch_weight: int
) -> list[TargetBatch]:
    """Pack targets into batches of total weight <= ``max_batch_weight``.

    Targets are placed heaviest first (ties broken by name) into the first
    batch with room; a target heavier than the limit gets its own batch.
    Identical test commands are deduplicated within a batch.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    ordered = sorted(
        (graph.targets[name] for name in set(names)),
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
    batches = []
    for members, load in zip(bins, loads):
        members.sort(key=lambda target: target.name)
        commands = tuple(dict.fromkeys(target.test_command for target in members))
        batches.append(TargetBatch(tuple(t.name for t in members), commands, load))
    return batches


def compute_test_plan(
    diff_text: str, graph: TargetGraph, max_batch_weight: int
) -> tuple[AffectedTargets, list[TargetBatch]]:
    """Parse ``diff_text`` and return the affected targets and test batches."""
    affected = graph.affected(parse_unified_diff(diff_text))
    return affected, plan_test_batches(graph, affected.all, max_batch_weight)
