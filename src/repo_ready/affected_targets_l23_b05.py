"""Map parsed diff changes to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning a set of path globs and
depending on other targets.  :func:`compute_affected` matches every changed
path (both sides of renames, and deleted paths) against the target globs to
find *direct* targets, then walks reverse dependency edges to find
*transitive* dependents.  Changes to root configuration files (lockfiles and
global configs) invalidate every target.

:func:`plan_test_batches` turns the affected targets into a deterministic
test plan: targets sharing a test command run once, and commands are packed
into batches by target weight using first-fit decreasing.

Glob syntax: ``*`` and ``?`` match within one path segment, ``**`` matches any
number of segments (including none), and ``[...]`` is a character class.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_b05 import FileChange, validate_repo_path

DEFAULT_ROOT_INVALIDATION_GLOBS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "requirements*.txt",
    "requirements*.lock",
    "poetry.lock",
    "uv.lock",
    "Pipfile.lock",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "go.sum",
    "Cargo.lock",
    "WORKSPACE",
    "MODULE.bazel",
    ".bazelrc",
    "tox.ini",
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
    """Result of :func:`compute_affected`; all tuples are sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    invalidated_by: tuple[str, ...]
    unmatched_paths: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


@dataclass(frozen=True)
class TestBatch:
    """A group of test commands whose combined weight fits the batch limit."""

    __test__ = False  # keep pytest from collecting this class

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


@lru_cache(maxsize=512)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if pattern.startswith("**/", index):
            parts.append("(?:[^/]+/)*")
            index += 3
            continue
        if pattern.startswith("**", index):
            parts.append(".*")
            index += 2
            continue
        if char == "*":
            parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        elif char == "[" and (end := pattern.find("]", index + 2)) != -1:
            body = pattern[index + 1:end]
            if body.startswith("!"):
                body = "^" + body[1:]
            parts.append(f"(?!/)[{body.replace(chr(92), chr(92) * 2)}]")
            index = end + 1
            continue
        else:
            parts.append(re.escape(char))
        index += 1
    return re.compile("".join(parts))


def match_glob(pattern: str, path: str) -> bool:
    """Return whether repository path ``path`` matches glob ``pattern``."""
    return _glob_regex(pattern).fullmatch(path) is not None


class TargetGraph:
    """Build targets plus their dependency edges."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name!r} weight must be >= 1")
            if not target.test_command.strip():
                raise TargetGraphError(f"target {target.name!r} has no test command")
            self.targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)

    def owners(self, path: str) -> tuple[str, ...]:
        """Targets whose globs match ``path``, sorted by name."""
        return tuple(
            sorted(
                name
                for name, target in self.targets.items()
                if any(match_glob(pattern, path) for pattern in target.globs)
            )
        )

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """All targets reachable from ``names`` along reverse dependency edges."""
        seen = set(names)
        queue = deque(sorted(seen))
        while queue:
            for dependent in sorted(self._dependents[queue.popleft()]):
                if dependent not in seen:
                    seen.add(dependent)
                    queue.append(dependent)
        return seen


def compute_affected(
    changes: Iterable[FileChange],
    graph: TargetGraph,
    root_invalidation_globs: Iterable[str] = DEFAULT_ROOT_INVALIDATION_GLOBS,
) -> AffectedTargets:
    """Compute direct and transitive targets affected by ``changes``.

    Paths are re-validated so hand-built changes fail closed with
    :class:`~repo_ready.diff_hunk_parser_l23_b05.PathTraversalError`.
    """
    root_globs = tuple(root_invalidation_globs)
    paths = sorted({validate_repo_path(path) for change in changes for path in change.paths})
    invalidated_by = tuple(
        path for path in paths if any(match_glob(pattern, path) for pattern in root_globs)
    )
    direct: set[str] = set()
    unmatched: list[str] = []
    for path in paths:
        owners = graph.owners(path)
        direct.update(owners)
        if not owners and path not in invalidated_by:
            unmatched.append(path)
    if invalidated_by:
        direct = set(graph.targets)
    transitive = graph.dependents_closure(direct) - direct
    return AffectedTargets(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        invalidated_by=invalidated_by,
        unmatched_paths=tuple(unmatched),
    )


def plan_test_batches(
    target_names: Iterable[str],
    graph: TargetGraph,
    max_batch_weight: int,
) -> tuple[TestBatch, ...]:
    """Pack the test commands of ``target_names`` into weight-bounded batches.

    Targets sharing a command are merged (weight = their maximum), then
    commands are placed heaviest-first into the first batch with room; a
    command heavier than ``max_batch_weight`` gets a batch of its own.  Ties
    are broken by command text, so the plan is fully deterministic.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    by_command: dict[str, list[Target]] = {}
    for name in sorted(set(target_names)):
        if name not in graph.targets:
            raise TargetGraphError(f"unknown target: {name!r}")
        target = graph.targets[name]
        by_command.setdefault(target.test_command, []).append(target)
    units = sorted(
        (
            (max(t.weight for t in group), command, tuple(t.name for t in group))
            for command, group in by_command.items()
        ),
        key=lambda unit: (-unit[0], unit[1]),
    )
    batches: list[TestBatch] = []
    for weight, command, names in units:
        slot = next(
            (i for i, batch in enumerate(batches) if batch.weight + weight <= max_batch_weight),
            None,
        )
        if slot is None:
            batches.append(TestBatch(targets=names, commands=(command,), weight=weight))
            continue
        batch = batches[slot]
        batches[slot] = TestBatch(
            targets=tuple(sorted((*batch.targets, *names))),
            commands=(*batch.commands, command),
            weight=batch.weight + weight,
        )
    return tuple(batches)
