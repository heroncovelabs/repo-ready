"""Map parsed diff files to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds targets that own files via glob patterns and
depend on other targets.  :func:`compute_affected` finds the targets that own
a changed path (*direct*) and every target that depends on them, directly or
indirectly (*transitive*).  Changes to root configuration files such as
lockfiles invalidate every target.

:func:`plan_test_batches` packs affected targets into weight-bounded batches
using first-fit decreasing, so the plan is deterministic for a given input.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_d05 import FileChange, parse_unified_diff, validate_repo_path

DEFAULT_ROOT_PATTERNS: tuple[str, ...] = (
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


@dataclass(frozen=True)
class Target:
    """A build target owning files matched by ``patterns``."""

    name: str
    patterns: tuple[str, ...]
    deps: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("target name must be non-empty")
        if self.weight < 1:
            raise ValueError(f"target {self.name!r} weight must be >= 1")


@dataclass(frozen=True)
class AffectedTargets:
    """Result of :func:`compute_affected`; all name tuples are sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    unowned_paths: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


@dataclass(frozen=True)
class TestBatch:
    """A group of targets run together and the deduplicated commands to run."""

    __test__ = False

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


class TargetGraph:
    """Targets keyed by name, with reverse-dependency edges for propagation."""

    def __init__(
        self,
        targets: Iterable[Target],
        root_patterns: Iterable[str] = DEFAULT_ROOT_PATTERNS,
    ) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise ValueError(f"duplicate target: {target.name!r}")
            self.targets[target.name] = target
        self.root_patterns = tuple(root_patterns)
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise ValueError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)

    def owners(self, path: str) -> tuple[str, ...]:
        """Return the sorted names of targets whose patterns match ``path``."""
        return tuple(
            sorted(
                name
                for name, target in self.targets.items()
                if any(glob_match(pattern, path) for pattern in target.patterns)
            )
        )

    def is_root_config(self, path: str) -> bool:
        return any(glob_match(pattern, path) for pattern in self.root_patterns)

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """Return every target that transitively depends on any of ``names``."""
        seen: set[str] = set()
        stack = list(names)
        while stack:
            for dependent in self._dependents[stack.pop()]:
                if dependent not in seen:
                    seen.add(dependent)
                    stack.append(dependent)
        return seen


def glob_match(pattern: str, path: str) -> bool:
    """Match ``path`` against a glob where ``*`` stays within one segment.

    ``**`` matches across segments, ``**/`` also matches zero directories, and
    ``?`` matches one non-separator character.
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


def compute_affected(graph: TargetGraph, changes: Iterable[FileChange]) -> AffectedTargets:
    """Return the targets affected by ``changes``.

    Both sides of a rename and the old path of a deletion count as changed.
    A root-config change marks every target as directly affected.
    """
    paths = sorted({validate_repo_path(p) for change in changes for p in change.paths})
    if any(graph.is_root_config(path) for path in paths):
        return AffectedTargets(tuple(sorted(graph.targets)), (), True, ())

    direct: set[str] = set()
    unowned: list[str] = []
    for path in paths:
        owners = graph.owners(path)
        direct.update(owners)
        if not owners:
            unowned.append(path)
    transitive = graph.dependents_closure(direct) - direct
    return AffectedTargets(
        tuple(sorted(direct)), tuple(sorted(transitive)), False, tuple(unowned)
    )


def affected_from_diff(graph: TargetGraph, diff_text: str) -> AffectedTargets:
    """Parse ``diff_text`` and return the targets it affects."""
    return compute_affected(graph, parse_unified_diff(diff_text))


def plan_test_batches(
    targets: Mapping[str, Target] | TargetGraph,
    names: Iterable[str],
    max_batch_weight: int,
) -> tuple[TestBatch, ...]:
    """Pack ``names`` into batches whose total weight stays within the limit.

    Targets are placed heaviest first (ties broken by name) into the first
    batch with room; a target heavier than the limit gets a batch of its own.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    by_name = targets.targets if isinstance(targets, TargetGraph) else targets
    ordered = sorted(
        {by_name[name] for name in names}, key=lambda t: (-t.weight, t.name)
    )
    bins: list[list[Target]] = []
    for target in ordered:
        for batch in bins:
            if sum(t.weight for t in batch) + target.weight <= max_batch_weight:
                batch.append(target)
                break
        else:
            bins.append([target])
    return tuple(
        TestBatch(
            targets=tuple(t.name for t in batch),
            weight=sum(t.weight for t in batch),
            commands=tuple(dict.fromkeys(t.test_command for t in batch if t.test_command)),
        )
        for batch in bins
    )
