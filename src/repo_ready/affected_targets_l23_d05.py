"""Map parsed diff files to affected build targets and a minimal test plan.

A :class:`TargetGraph` holds build targets, each owning a set of glob
patterns and depending on other targets.  A changed file *directly* affects
every target whose globs match it; every target that depends on an affected
target (directly or transitively) is affected too.  Changes to root-level
configuration such as lockfiles invalidate every target.

Affected targets are packed into test batches with first-fit-decreasing by
target weight, giving a deterministic plan with few batches.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_d05 import FileChange, parse_unified_diff, validate_path

DEFAULT_ROOT_CONFIGS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "requirements.lock",
    "poetry.lock",
    "uv.lock",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "go.sum",
    ".github/workflows/**",
)


class TargetGraphError(ValueError):
    """Raised when the target graph is inconsistent."""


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
        if self.weight < 1:
            raise TargetGraphError(f"target {self.name!r} weight must be >= 1")


@dataclass(frozen=True)
class AffectedResult:
    """Targets affected by a change set."""

    direct: tuple[str, ...]
    affected: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]
    unmatched_paths: tuple[str, ...]

    @property
    def transitive(self) -> tuple[str, ...]:
        """Targets affected only through dependency propagation."""
        direct = set(self.direct)
        return tuple(name for name in self.affected if name not in direct)


@dataclass(frozen=True)
class PlanBatch:
    """A group of targets whose tests run together."""

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


def glob_match(pattern: str, path: str) -> bool:
    """Return whether repository path ``path`` matches glob ``pattern``.

    Supports ``**``, ``*``, ``?`` and ``[...]``: ``*`` and ``?`` never cross
    ``/``, ``**/`` matches zero or more directories and a trailing ``/``
    matches everything below a directory.
    """
    return _compile_glob(pattern).fullmatch(path) is not None


@lru_cache(maxsize=512)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    if pattern.endswith("/"):
        pattern += "**"
    out: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif char == "*":
            out.append("[^/]*")
            i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        elif char == "[" and (end := pattern.find("]", i + 2)) != -1:
            body = pattern[i + 1:end]
            if body.startswith("!"):
                body = "^" + body[1:]
            out.append("[" + body.replace("\\", "\\\\") + "]")
            i = end + 1
        else:
            out.append(re.escape(char))
            i += 1
    return re.compile("".join(out))


class TargetGraph:
    """Build targets plus their dependency edges."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self._targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self._targets:
                raise TargetGraphError(f"duplicate target {target.name!r}")
            self._targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self._targets}
        for target in self._targets.values():
            for dep in target.deps:
                if dep not in self._targets:
                    raise TargetGraphError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._targets))

    def __getitem__(self, name: str) -> Target:
        return self._targets[name]

    def owners(self, path: str) -> tuple[str, ...]:
        """Targets whose globs match ``path``."""
        validate_path(path)
        return tuple(
            name
            for name in self.names
            if any(glob_match(pattern, path) for pattern in self._targets[name].globs)
        )

    def dependents_closure(self, names: Iterable[str]) -> tuple[str, ...]:
        """``names`` plus every target depending on them, transitively."""
        seen = set(names)
        queue = deque(sorted(seen))
        while queue:
            for dependent in sorted(self._dependents[queue.popleft()]):
                if dependent not in seen:
                    seen.add(dependent)
                    queue.append(dependent)
        return tuple(sorted(seen))


def compute_affected(
    changes: Iterable[FileChange],
    graph: TargetGraph,
    root_configs: Sequence[str] = DEFAULT_ROOT_CONFIGS,
) -> AffectedResult:
    """Compute directly and transitively affected targets for ``changes``.

    Both sides of a rename and the old path of a deletion are considered, so
    moving a file between targets affects both of them.
    """
    paths = sorted({validate_path(path) for change in changes for path in change.paths})
    root_triggers = tuple(
        path for path in paths if any(glob_match(pattern, path) for pattern in root_configs)
    )
    direct: set[str] = set()
    unmatched: list[str] = []
    for path in paths:
        owners = graph.owners(path)
        direct.update(owners)
        if not owners and path not in root_triggers:
            unmatched.append(path)
    if root_triggers:
        affected = graph.names
    else:
        affected = graph.dependents_closure(direct)
    return AffectedResult(
        direct=tuple(sorted(direct)),
        affected=affected,
        root_invalidated=bool(root_triggers),
        root_triggers=root_triggers,
        unmatched_paths=tuple(unmatched),
    )


def plan_test_batches(
    graph: TargetGraph,
    target_names: Iterable[str],
    max_batch_weight: int,
) -> list[PlanBatch]:
    """Pack targets with a test command into batches of bounded weight.

    Uses first-fit-decreasing ordered by ``(-weight, name)`` so the plan is
    deterministic.  A target heavier than ``max_batch_weight`` gets its own
    batch.  Identical commands within a batch are emitted once.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    testable = sorted(
        (graph[name] for name in set(target_names) if graph[name].test_command),
        key=lambda target: (-target.weight, target.name),
    )
    bins: list[list[Target]] = []
    loads: list[int] = []
    for target in testable:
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
        commands = dict.fromkeys(target.test_command for target in members)
        batches.append(
            PlanBatch(
                targets=tuple(target.name for target in members),
                commands=tuple(commands),  # type: ignore[arg-type]
                weight=load,
            )
        )
    return batches


def analyze_diff(
    diff_text: str,
    graph: TargetGraph,
    max_batch_weight: int,
    root_configs: Sequence[str] = DEFAULT_ROOT_CONFIGS,
) -> tuple[AffectedResult, list[PlanBatch]]:
    """Parse ``diff_text`` and return affected targets plus the test plan."""
    result = compute_affected(parse_unified_diff(diff_text), graph, root_configs)
    return result, plan_test_batches(graph, result.affected, max_batch_weight)
