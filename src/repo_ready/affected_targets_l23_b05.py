"""Map parsed diff files to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning files via glob patterns
and depending on other targets by name.  Changed files mark their owning
targets as *directly* affected; every target that depends on one of those,
directly or through a chain, is *transitively* affected.  Changes to global
root configs (lockfiles, top-level tool configs) invalidate every target.

:func:`plan_test_batches` packs affected targets into deterministic batches
bounded by total target weight, running each distinct test command once per
batch.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_b05 import FileChange, validate_path

DEFAULT_ROOT_CONFIGS: tuple[str, ...] = (
    "pyproject.toml",
    "requirements.lock",
    "poetry.lock",
    "setup.cfg",
    "tox.ini",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "go.sum",
    "WORKSPACE",
)


class TargetGraphError(ValueError):
    """Raised when the target graph definition is invalid."""


@dataclass(frozen=True)
class Target:
    """A build target owning files matched by ``globs``."""

    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    test_command: str = ""
    weight: int = 1


@dataclass(frozen=True)
class AffectedResult:
    """Targets affected by a set of file changes."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    affected: tuple[str, ...]
    root_triggers: tuple[str, ...]
    unowned_paths: tuple[str, ...]

    @property
    def root_invalidated(self) -> bool:
        return bool(self.root_triggers)


@dataclass(frozen=True)
class TestBatch:
    """One batch of targets whose test commands run together."""

    __test__ = False  # not a pytest test class

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


def glob_match(pattern: str, path: str) -> bool:
    """Return whether repository-relative ``path`` matches ``pattern``.

    ``*`` and ``?`` never cross a ``/``; ``**`` matches any number of whole
    path segments (including none).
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
    """Build targets with file ownership globs and a dependency DAG."""

    def __init__(
        self,
        targets: Iterable[Target],
        root_configs: Sequence[str] = DEFAULT_ROOT_CONFIGS,
    ) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if not isinstance(target.weight, int) or target.weight < 1:
                raise TargetGraphError(f"target {target.name!r} needs a positive integer weight")
            for pattern in target.globs:
                validate_path(pattern)
            self.targets[target.name] = target
        self.root_configs = tuple(validate_path(pattern) for pattern in root_configs)
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)
        self._check_acyclic()

    def owners(self, path: str) -> tuple[str, ...]:
        """Names of targets whose globs match ``path``, sorted."""
        return tuple(
            sorted(
                name
                for name, target in self.targets.items()
                if any(glob_match(pattern, path) for pattern in target.globs)
            )
        )

    def is_root_config(self, path: str) -> bool:
        return any(glob_match(pattern, path) for pattern in self.root_configs)

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """All targets that depend, directly or transitively, on ``names``."""
        seen: set[str] = set()
        stack = list(names)
        while stack:
            for dependent in self._dependents[stack.pop()]:
                if dependent not in seen:
                    seen.add(dependent)
                    stack.append(dependent)
        return seen

    def affected_by(self, changes: Iterable[FileChange]) -> AffectedResult:
        """Compute direct, transitive, and root-invalidated targets for ``changes``.

        Both sides of a rename and the old path of a deletion count as changed,
        so the target that lost a file is affected as well as the one gaining it.
        """
        direct: set[str] = set()
        root_triggers: set[str] = set()
        unowned: set[str] = set()
        for change in changes:
            for path in change.paths:
                path = validate_path(path)
                if self.is_root_config(path):
                    root_triggers.add(path)
                    continue
                owners = self.owners(path)
                if not owners:
                    unowned.add(path)
                direct.update(owners)
        transitive = self.dependents_closure(direct) - direct
        if root_triggers:
            affected = set(self.targets)
        else:
            affected = direct | transitive
        return AffectedResult(
            direct=tuple(sorted(direct)),
            transitive=tuple(sorted(transitive)),
            affected=tuple(sorted(affected)),
            root_triggers=tuple(sorted(root_triggers)),
            unowned_paths=tuple(sorted(unowned)),
        )

    def _check_acyclic(self) -> None:
        visiting: set[str] = set()
        done: set[str] = set()

        def visit(name: str) -> None:
            if name in done:
                return
            if name in visiting:
                raise TargetGraphError(f"dependency cycle through {name!r}")
            visiting.add(name)
            for dep in self.targets[name].deps:
                visit(dep)
            visiting.discard(name)
            done.add(name)

        for name in sorted(self.targets):
            visit(name)


def plan_test_batches(
    graph: TargetGraph, names: Iterable[str], max_batch_weight: int
) -> list[TestBatch]:
    """Pack targets into deterministic batches of at most ``max_batch_weight``.

    Targets are placed heaviest first (ties broken by name) into the first batch
    with room; a target heavier than the limit gets a batch of its own.  Each
    batch lists its distinct, non-empty test commands once, sorted.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be positive")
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
        for slot, load in enumerate(loads):
            if load + target.weight <= max_batch_weight:
                bins[slot].append(target)
                loads[slot] += target.weight
                break
        else:
            bins.append([target])
            loads.append(target.weight)
    return [
        TestBatch(
            targets=tuple(sorted(target.name for target in members)),
            commands=tuple(sorted({t.test_command for t in members if t.test_command})),
            weight=load,
        )
        for members, load in zip(bins, loads)
    ]
