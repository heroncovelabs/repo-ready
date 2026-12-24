"""Map parsed diff files to affected build targets and a batched test plan.

A :class:`TargetGraph` holds build targets, each owning a set of path globs
and depending on other targets.  Changed paths select *direct* targets by glob;
every target that (transitively) depends on a direct target is affected too.

Changes to root configuration files (global lockfiles, ``pyproject.toml`` and
similar) invalidate every target.  :func:`plan_test_batches` packs affected
targets into deterministic batches bounded by total target weight.

Glob syntax: ``*`` and ``?`` never cross ``/``; ``**`` spans directories.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_c05 import FileChange, validate_path

DEFAULT_ROOT_CONFIGS: tuple[str, ...] = (
    "requirements.lock",
    "requirements.txt",
    "poetry.lock",
    "uv.lock",
    "Pipfile.lock",
    "pyproject.toml",
    "setup.cfg",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "go.sum",
)


class TargetGraphError(ValueError):
    """Raised for invalid target definitions (unknown deps, cycles, ...)."""


@lru_cache(maxsize=512)
def compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a path glob into an anchored regular expression."""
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


def glob_match(pattern: str, path: str) -> bool:
    """Return whether repository-relative ``path`` matches ``pattern``."""
    return compile_glob(pattern).match(path) is not None


@dataclass(frozen=True)
class Target:
    """A build target owning ``globs`` and depending on ``deps``."""

    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    test_command: str = ""
    weight: int = 1


@dataclass(frozen=True)
class Impact:
    """Result of mapping changed paths onto the target graph."""

    direct: tuple[str, ...]
    affected: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]
    unmatched_paths: tuple[str, ...]


@dataclass(frozen=True)
class TestBatch:
    """A group of targets whose test commands run together."""

    __test__ = False  # Not a pytest test class.

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


class TargetGraph:
    """Target dependency graph with glob ownership and root invalidation."""

    def __init__(
        self,
        targets: Iterable[Target],
        root_configs: Iterable[str] = DEFAULT_ROOT_CONFIGS,
    ) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name} weight must be >= 1")
            self.targets[target.name] = target
        self.root_configs = tuple(root_configs)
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
                cycle = " -> ".join(trail[trail.index(name):] + (name,))
                raise TargetGraphError(f"dependency cycle: {cycle}")
            state[name] = 1
            for dep in self.targets[name].deps:
                visit(dep, trail + (name,))
            state[name] = 2

        for name in sorted(self.targets):
            visit(name, ())

    def direct_targets(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Targets owning at least one of ``paths``, sorted by name."""
        hits = {
            target.name
            for path in paths
            for target in self.targets.values()
            if any(glob_match(pattern, path) for pattern in target.globs)
        }
        return tuple(sorted(hits))

    def dependents_closure(self, names: Iterable[str]) -> tuple[str, ...]:
        """``names`` plus every target transitively depending on them."""
        seen: set[str] = set()
        stack = list(names)
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            stack.extend(self._dependents[name] - seen)
        return tuple(sorted(seen))

    def impact(self, changes: Iterable[FileChange]) -> Impact:
        """Compute direct and transitive affected targets for ``changes``.

        Every touched path (both sides of a rename, the old path of a
        deletion) is validated; unsafe paths raise ``PathTraversalError``.
        """
        paths = sorted(
            {validate_path(path) for change in changes for path in change.touched_paths}
        )
        direct = self.direct_targets(paths)
        root_triggers = tuple(
            path
            for path in paths
            if any(glob_match(pattern, path) for pattern in self.root_configs)
        )
        if root_triggers:
            affected = tuple(sorted(self.targets))
        else:
            affected = self.dependents_closure(direct)
        unmatched = tuple(
            path
            for path in paths
            if path not in root_triggers and not self.direct_targets([path])
        )
        return Impact(
            direct=direct,
            affected=affected,
            root_invalidated=bool(root_triggers),
            root_triggers=root_triggers,
            unmatched_paths=unmatched,
        )


def plan_test_batches(
    targets: Mapping[str, Target] | TargetGraph,
    names: Iterable[str],
    max_batch_weight: int,
) -> list[TestBatch]:
    """Pack ``names`` into batches whose total weight is <= ``max_batch_weight``.

    Uses first-fit decreasing (heaviest first, ties broken by name), which is
    deterministic and keeps the batch count low.  A target heavier than the
    limit gets a batch of its own.  Identical commands are emitted once per
    batch.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    table = targets.targets if isinstance(targets, TargetGraph) else targets
    wanted = set(names)
    unknown = sorted(wanted - set(table))
    if unknown:
        raise TargetGraphError(f"unknown targets: {', '.join(unknown)}")
    ordered = sorted((table[name] for name in wanted), key=lambda t: (-t.weight, t.name))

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
        commands = tuple(dict.fromkeys(t.test_command for t in members if t.test_command))
        batches.append(TestBatch(tuple(t.name for t in members), commands, load))
    return batches
