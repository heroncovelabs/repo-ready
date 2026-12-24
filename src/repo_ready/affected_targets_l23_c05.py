"""Map parsed diff changes to affected build targets and a minimal test plan.

A :class:`Target` owns the files matched by its glob patterns, depends on
other targets by name, and names the test command that verifies it together
with a positive ``weight`` (its relative test cost).

:func:`compute_affected_targets` matches every changed path (both sides of a
rename or copy, the old path of a deletion) against the target globs.  Targets
owning a changed path are *direct*; every target that transitively depends on
a direct target is *transitive*.  A changed path that matches one of the
graph's root-invalidation globs (global lockfiles and configs such as
``pyproject.toml`` or ``package-lock.json``) affects every target.

:func:`plan_test_batches` turns the affected targets into a deterministic
minimal test plan: targets sharing a test command run it once, and the
resulting commands are packed first-fit-decreasing by weight into batches of
at most ``max_batch_weight`` (a single command heavier than that gets a batch
of its own).

Every path and glob is validated with
:func:`repo_ready.diff_hunk_parser_l23_c05.validate_repo_path`, so a
``..`` segment or an absolute path raises :class:`PathTraversalError`.  Graph
errors (duplicate names, unknown dependencies, cycles, bad weights) raise
``ValueError`` (:class:`DependencyCycleError` for cycles).  All results are
sorted, so they never depend on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache

from repo_ready.diff_hunk_parser_l23_c05 import FileChange, PathTraversalError, validate_repo_path

__all__ = [
    "AffectedTargets",
    "DEFAULT_ROOT_INVALIDATION_GLOBS",
    "DependencyCycleError",
    "PathTraversalError",
    "Target",
    "TargetGraph",
    "TestBatch",
    "compute_affected_targets",
    "glob_matches",
    "plan_test_batches",
]

DEFAULT_ROOT_INVALIDATION_GLOBS: tuple[str, ...] = (
    "requirements.lock",
    "requirements*.txt",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "poetry.lock",
    "uv.lock",
    "Pipfile.lock",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "Cargo.lock",
    "go.sum",
    "WORKSPACE",
    "MODULE.bazel",
    ".bazelrc",
)


class DependencyCycleError(ValueError):
    """Raised when target dependencies form a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("dependency cycle: " + " -> ".join(cycle))


def _validate_glob(pattern: str) -> str:
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"glob pattern must be a non-empty string, got {pattern!r}")
    directory = pattern.replace("\\", "/").endswith("/")
    normalized = validate_repo_path(pattern)
    return normalized + "/**" if directory else normalized


@lru_cache(maxsize=1024)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    out: list[str] = []
    index = 0
    length = len(pattern)
    while index < length:
        char = pattern[index]
        if char == "*":
            if pattern.startswith("**", index):
                at_segment_start = index == 0 or pattern[index - 1] == "/"
                end = index + 2
                if at_segment_start and end < length and pattern[end] == "/":
                    out.append("(?:[^/]+/)*")  # ``**/`` = zero or more directories
                    index = end + 1
                    continue
                if at_segment_start and end == length:
                    out.append(".*")
                    index = end
                    continue
                out.append("[^/]*")
                index = end
                continue
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "[":
            start = index + 1
            if pattern[start : start + 1] == "!":
                start += 1
            if pattern[start : start + 1] == "]":
                start += 1
            close = pattern.find("]", start)
            if close < 0:
                out.append(re.escape(char))
            else:
                body = pattern[index + 1 : close]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\").replace("/", "") + "]")
                index = close + 1
                continue
        else:
            out.append(re.escape(char))
        index += 1
    return re.compile("".join(out) + r"\Z")


def glob_matches(pattern: str, path: str) -> bool:
    """Return whether repository path ``path`` matches glob ``pattern``.

    ``*`` and ``?`` never cross ``/``; ``**`` as a whole segment matches any
    number of directories (``src/**`` matches everything below ``src``); a
    pattern ending in ``/`` matches everything below that directory.
    """
    return _compile_glob(_validate_glob(pattern)).match(validate_repo_path(path)) is not None


@dataclass(frozen=True)
class Target:
    """A build target: owned file globs, dependencies and its test command."""

    name: str
    globs: tuple[str, ...]
    dependencies: tuple[str, ...] = ()
    test_command: str = ""
    weight: int = 1


@dataclass(frozen=True)
class AffectedTargets:
    """The result of :func:`compute_affected_targets`."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...]
    unmatched_paths: tuple[str, ...]
    owners: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.direct) | set(self.transitive)))


@dataclass(frozen=True)
class TestBatch:
    """One batch of the test plan."""

    __test__ = False  # not a pytest test class

    index: int
    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


@dataclass(frozen=True)
class TargetGraph:
    """A validated set of targets plus the root-invalidation globs."""

    targets: tuple[Target, ...]
    root_invalidation_globs: tuple[str, ...] = DEFAULT_ROOT_INVALIDATION_GLOBS
    _by_name: dict[str, Target] = field(init=False, repr=False, compare=False)
    _dependents: dict[str, tuple[str, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        targets = tuple(self.targets)
        object.__setattr__(self, "targets", targets)
        by_name: dict[str, Target] = {}
        for target in targets:
            if not isinstance(target.name, str) or not target.name:
                raise ValueError(f"target name must be a non-empty string, got {target.name!r}")
            if target.name in by_name:
                raise ValueError(f"duplicate target name {target.name!r}")
            if type(target.weight) is not int or target.weight < 1:
                raise ValueError(f"target {target.name!r}: weight must be a positive integer")
            if not target.globs:
                raise ValueError(f"target {target.name!r}: at least one glob is required")
            for pattern in target.globs:
                _validate_glob(pattern)
            by_name[target.name] = target
        dependents: dict[str, set[str]] = {name: set() for name in by_name}
        for target in targets:
            for dependency in target.dependencies:
                if dependency not in by_name:
                    raise ValueError(f"target {target.name!r} depends on unknown target {dependency!r}")
                if dependency == target.name:
                    raise DependencyCycleError((target.name, target.name))
                dependents[dependency].add(target.name)
        root_globs = tuple(self.root_invalidation_globs)
        for pattern in root_globs:
            _validate_glob(pattern)
        object.__setattr__(self, "root_invalidation_globs", root_globs)
        object.__setattr__(self, "_by_name", by_name)
        object.__setattr__(self, "_dependents", {name: tuple(sorted(found)) for name, found in dependents.items()})
        self._check_cycles()

    def _check_cycles(self) -> None:
        state: dict[str, int] = {}
        stack: list[str] = []

        def visit(name: str) -> None:
            state[name] = 1
            stack.append(name)
            for dependency in sorted(self._by_name[name].dependencies):
                if state.get(dependency) == 1:
                    start = stack.index(dependency)
                    raise DependencyCycleError(tuple(stack[start:]) + (dependency,))
                if dependency not in state:
                    visit(dependency)
            stack.pop()
            state[name] = 2

        for name in sorted(self._by_name):
            if name not in state:
                visit(name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_name))

    def target(self, name: str) -> Target:
        return self._by_name[name]

    def dependents(self, name: str) -> tuple[str, ...]:
        """Targets that depend directly on ``name``."""
        return self._dependents[name]

    def owners(self, path: str) -> tuple[str, ...]:
        """Every target with a glob matching ``path``."""
        normalized = validate_repo_path(path)
        return tuple(
            name
            for name in sorted(self._by_name)
            if any(glob_matches(pattern, normalized) for pattern in self._by_name[name].globs)
        )

    def is_root_config(self, path: str) -> bool:
        normalized = validate_repo_path(path)
        return any(glob_matches(pattern, normalized) for pattern in self.root_invalidation_globs)


def _changed_paths(changes: Iterable[FileChange | str]) -> tuple[str, ...]:
    paths: set[str] = set()
    for change in changes:
        if isinstance(change, str):
            paths.add(validate_repo_path(change))
        elif isinstance(change, FileChange):
            for path in change.paths:
                paths.add(validate_repo_path(path))
        else:
            raise TypeError(f"expected FileChange or path string, got {type(change).__name__}")
    return tuple(sorted(paths))


def compute_affected_targets(graph: TargetGraph, changes: Iterable[FileChange | str]) -> AffectedTargets:
    """Compute the targets affected directly and transitively by ``changes``."""
    paths = _changed_paths(changes)
    root_triggers = tuple(path for path in paths if graph.is_root_config(path))
    owners: list[tuple[str, tuple[str, ...]]] = []
    unmatched: list[str] = []
    direct: set[str] = set()
    for path in paths:
        found = graph.owners(path)
        owners.append((path, found))
        if found:
            direct.update(found)
        elif path not in root_triggers:
            unmatched.append(path)
    if root_triggers:
        direct = set(graph.names)
        transitive: set[str] = set()
    else:
        transitive = set()
        queue = sorted(direct)
        while queue:
            name = queue.pop()
            for dependent in graph.dependents(name):
                if dependent not in direct and dependent not in transitive:
                    transitive.add(dependent)
                    queue.append(dependent)
    return AffectedTargets(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_invalidated=bool(root_triggers),
        root_triggers=root_triggers,
        unmatched_paths=tuple(unmatched),
        owners=tuple(owners),
    )


def plan_test_batches(
    graph: TargetGraph,
    affected: AffectedTargets | Iterable[str],
    max_batch_weight: int,
) -> tuple[TestBatch, ...]:
    """Pack the affected targets' test commands into deterministic batches.

    Targets with the same ``test_command`` share one run, weighted by the
    heaviest of them; targets without a command contribute nothing.  Commands
    are sorted by weight (heaviest first, then by command text) and placed
    first-fit into batches of total weight at most ``max_batch_weight``.
    """
    if type(max_batch_weight) is not int or max_batch_weight < 1:
        raise ValueError("max_batch_weight must be a positive integer")
    names = affected.all if isinstance(affected, AffectedTargets) else tuple(sorted(set(affected)))
    units: dict[str, tuple[int, list[str]]] = {}
    for name in names:
        if name not in graph.names:
            raise ValueError(f"unknown target {name!r}")
        target = graph.target(name)
        command = target.test_command.strip()
        if not command:
            continue
        weight, members = units.get(command, (0, []))
        members.append(name)
        units[command] = (max(weight, target.weight), members)
    ordered = sorted(units.items(), key=lambda item: (-item[1][0], item[0]))
    bins: list[tuple[int, list[str], list[str]]] = []
    for command, (weight, members) in ordered:
        for position, (used, commands, targets) in enumerate(bins):
            if used + weight <= max_batch_weight:
                commands.append(command)
                targets.extend(members)
                bins[position] = (used + weight, commands, targets)
                break
        else:
            bins.append((weight, [command], list(members)))
    return tuple(
        TestBatch(index=position, targets=tuple(sorted(targets)), commands=tuple(commands), weight=used)
        for position, (used, commands, targets) in enumerate(bins)
    )
