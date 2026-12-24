"""Map parsed diff files to affected build targets and a batched test plan.

Targets own repository paths through glob patterns (``*`` and ``?`` match
within one path segment, ``**`` matches any number of segments) and declare
dependencies on other targets.  A target is *directly* affected when one of
its globs matches a touched path; it is *transitively* affected when it
depends, directly or indirectly, on a directly affected target.

Changes to global lockfiles or configs (``root_globs``) invalidate every
target.  The resulting targets are packed into deterministic test batches
by weight using first-fit decreasing, so the plan is stable across runs.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

from .diff_hunk_parser_l23_a05 import FileChange, parse_unified_diff, validate_repo_path

DEFAULT_ROOT_GLOBS = (
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "tox.ini",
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
)


class TargetGraphError(ValueError):
    """Raised when the target definitions are inconsistent."""


@lru_cache(maxsize=1024)
def _split_pattern(pattern: str) -> tuple[str, ...]:
    return tuple(pattern.strip("/").split("/"))


def glob_match(path: str, pattern: str) -> bool:
    """Return whether repository path ``path`` matches glob ``pattern``."""
    parts = tuple(validate_repo_path(path).split("/"))
    segments = _split_pattern(pattern)

    @lru_cache(maxsize=None)
    def match(pi: int, si: int) -> bool:
        if si == len(segments):
            return pi == len(parts)
        if segments[si] == "**":
            return any(match(k, si + 1) for k in range(pi, len(parts) + 1))
        return pi < len(parts) and fnmatchcase(parts[pi], segments[si]) and match(pi + 1, si + 1)

    return match(0, 0)


@dataclass(frozen=True)
class Target:
    """A build target owning ``globs`` and depending on targets in ``deps``."""

    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    test_command: str | None = None
    weight: int = 1

    def __post_init__(self) -> None:
        if not self.name:
            raise TargetGraphError("target name must be non-empty")
        if isinstance(self.weight, bool) or not isinstance(self.weight, int) or self.weight < 1:
            raise TargetGraphError(f"target {self.name!r} weight must be a positive integer")

    def owns(self, path: str) -> bool:
        return any(glob_match(path, pattern) for pattern in self.globs)


class TargetGraph:
    """Validated set of targets with reverse-dependency lookup."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            self.targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)

    def owners(self, path: str) -> frozenset[str]:
        return frozenset(name for name, target in self.targets.items() if target.owns(path))

    def dependents_closure(self, names: Iterable[str]) -> frozenset[str]:
        """Return every target that transitively depends on any of ``names``."""
        seen: set[str] = set()
        stack = sorted(names)
        while stack:
            for dependent in sorted(self._dependents[stack.pop()]):
                if dependent not in seen:
                    seen.add(dependent)
                    stack.append(dependent)
        return frozenset(seen)


@dataclass(frozen=True)
class ImpactResult:
    """Affected targets for a set of file changes."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]
    unowned_paths: tuple[str, ...]

    @property
    def affected(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


@dataclass(frozen=True)
class TestBatch:
    """A group of targets run together, with their de-duplicated commands."""

    __test__ = False  # not a pytest test class

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


def compute_affected(
    changes: Iterable[FileChange],
    graph: TargetGraph,
    root_globs: Sequence[str] = DEFAULT_ROOT_GLOBS,
) -> ImpactResult:
    """Compute direct and transitive affected targets for ``changes``."""
    paths = sorted({path for change in changes for path in change.touched_paths})
    root_triggers = tuple(p for p in paths if any(glob_match(p, g) for g in root_globs))
    direct: set[str] = set()
    unowned: list[str] = []
    for path in paths:
        owners = graph.owners(path)
        direct |= owners
        if not owners and path not in root_triggers:
            unowned.append(path)
    if root_triggers:
        direct = set(graph.targets)
    transitive = graph.dependents_closure(direct) - direct
    return ImpactResult(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_invalidated=bool(root_triggers),
        root_triggers=root_triggers,
        unowned_paths=tuple(unowned),
    )


def plan_test_batches(
    names: Iterable[str], graph: TargetGraph, max_batch_weight: int
) -> tuple[TestBatch, ...]:
    """Pack targets with a test command into batches of at most ``max_batch_weight``.

    Targets are placed heaviest first (ties broken by name) into the first
    batch with room; a target heavier than the limit gets a batch of its own.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be a positive integer")
    targets = sorted(
        (graph.targets[name] for name in set(names) if graph.targets[name].test_command),
        key=lambda target: (-target.weight, target.name),
    )
    bins: list[list[Target]] = []
    for target in targets:
        for members in bins:
            if sum(m.weight for m in members) + target.weight <= max_batch_weight:
                members.append(target)
                break
        else:
            bins.append([target])
    return tuple(
        TestBatch(
            targets=tuple(m.name for m in members),
            weight=sum(m.weight for m in members),
            commands=tuple(dict.fromkeys(m.test_command for m in members)),
        )
        for members in bins
    )


def plan_from_diff(
    diff_text: str,
    graph: TargetGraph,
    max_batch_weight: int,
    root_globs: Sequence[str] = DEFAULT_ROOT_GLOBS,
) -> tuple[ImpactResult, tuple[TestBatch, ...]]:
    """Parse ``diff_text`` and return its impact together with the test plan."""
    impact = compute_affected(parse_unified_diff(diff_text), graph, root_globs)
    return impact, plan_test_batches(impact.affected, graph, max_batch_weight)
