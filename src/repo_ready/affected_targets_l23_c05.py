"""Map parsed diff files to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning source globs, a test
command, a relative weight (estimated cost) and the names of the targets it
depends on.  Given the :class:`~repo_ready.diff_hunk_parser_l23_c05.FileChange`
records of a diff, :meth:`TargetGraph.affected` reports:

* direct targets, whose globs match a changed path (both sides of a rename);
* transitive targets, which depend (directly or indirectly) on a direct one;
* root invalidation, where a change to a global lockfile/config affects every
  target regardless of globs.

:func:`plan_test_batches` then packs the affected targets into weight-bounded
batches using first-fit-decreasing, deduplicating identical test commands, so
the same inputs always yield the same plan.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_c05 import FileChange, validate_repo_path

DEFAULT_ROOT_INVALIDATION_GLOBS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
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
    "tox.ini",
    "WORKSPACE",
    "MODULE.bazel",
    ".bazelrc",
)


@lru_cache(maxsize=256)
def _glob_regex(pattern: str) -> re.Pattern[str]:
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
    """Match a repository path against a glob anchored at the repository root.

    ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories
    and ``**/`` may also match zero directories.
    """
    return _glob_regex(pattern).match(path) is not None


@dataclass(frozen=True)
class Target:
    """A build target with owned source globs and its test command."""

    name: str
    globs: tuple[str, ...]
    test_command: str
    weight: int = 1
    deps: tuple[str, ...] = ()


@dataclass(frozen=True)
class ImpactReport:
    """Affected target names, each tuple sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]

    @property
    def all_targets(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


@dataclass(frozen=True)
class TestBatch:
    """A group of targets run together, with their deduplicated commands."""

    __test__ = False

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


class TargetGraph:
    """Build targets plus the reverse-dependency index used for propagation."""

    def __init__(
        self,
        targets: Iterable[Target],
        root_globs: Iterable[str] = DEFAULT_ROOT_INVALIDATION_GLOBS,
    ) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise ValueError(f"duplicate target: {target.name!r}")
            if target.weight < 1:
                raise ValueError(f"target {target.name!r} weight must be >= 1")
            self.targets[target.name] = target
        self.root_globs = tuple(root_globs)
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise ValueError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)

    def direct_targets(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Targets owning at least one of ``paths``."""
        paths = tuple(paths)
        return tuple(
            sorted(
                name
                for name, target in self.targets.items()
                if any(glob_match(path, glob) for path in paths for glob in target.globs)
            )
        )

    def dependents_closure(self, names: Iterable[str]) -> tuple[str, ...]:
        """Targets reachable from ``names`` via reverse dependencies, excluding ``names``."""
        seeds = set(names)
        seen = set(seeds)
        queue = deque(sorted(seeds))
        while queue:
            for dependent in sorted(self._dependents[queue.popleft()]):
                if dependent not in seen:
                    seen.add(dependent)
                    queue.append(dependent)
        return tuple(sorted(seen - seeds))

    def affected(self, changes: Iterable[FileChange]) -> ImpactReport:
        """Compute the impact of ``changes``; unsafe paths raise ``PathTraversalError``."""
        paths = sorted({validate_repo_path(p) for change in changes for p in change.paths})
        triggers = tuple(
            path for path in paths if any(glob_match(path, glob) for glob in self.root_globs)
        )
        if triggers:
            return ImpactReport(
                direct=tuple(sorted(self.targets)),
                transitive=(),
                root_invalidated=True,
                root_triggers=triggers,
            )
        direct = self.direct_targets(paths)
        return ImpactReport(
            direct=direct,
            transitive=self.dependents_closure(direct),
            root_invalidated=False,
            root_triggers=(),
        )


def plan_test_batches(
    graph: TargetGraph, names: Iterable[str], max_batch_weight: int
) -> tuple[TestBatch, ...]:
    """Pack ``names`` into the fewest batches first-fit-decreasing finds.

    Targets are placed heaviest first (ties broken by name) into the first
    batch with room; a target heavier than ``max_batch_weight`` gets its own
    batch.  Each batch lists its targets and unique commands sorted by name.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    names = set(names)
    unknown = sorted(names - graph.targets.keys())
    if unknown:
        raise ValueError(f"unknown targets: {', '.join(unknown)}")
    ordered = sorted(
        (graph.targets[name] for name in names),
        key=lambda target: (-target.weight, target.name),
    )
    bins: list[list[Target]] = []
    loads: list[int] = []
    for target in ordered:
        for slot, load in enumerate(loads):
            if load + target.weight <= max_batch_weight:
                bins[slot].append(target)
                loads[slot] += target.weight
                break
        else:
            bins.append([target])
            loads.append(target.weight)
    batches = []
    for members, load in zip(bins, loads):
        members.sort(key=lambda target: target.name)
        commands = tuple(dict.fromkeys(target.test_command for target in members))
        batches.append(
            TestBatch(targets=tuple(t.name for t in members), weight=load, commands=commands)
        )
    return tuple(batches)
