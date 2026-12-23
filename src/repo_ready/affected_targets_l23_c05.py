"""Map parsed diff changes to affected build targets and a minimal test plan.

Targets own files through glob patterns (``*``, ``?``, ``[...]`` and ``**``
spanning directories) and declare the targets they depend on.  A changed file
directly affects every target whose globs match it; every target depending on
an affected target, directly or transitively, is affected as well.  Renames
affect the targets owning either side; deletions affect the old path's owners.

Changes to root configuration files (global lockfiles and build configs at the
repository root) invalidate every target.  The resulting targets are packed into
test batches deterministically by weight, running each distinct test command
only once.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_c05 import FileChange, validate_path

DEFAULT_ROOT_CONFIGS: tuple[str, ...] = (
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
    """Raised for invalid target definitions: duplicates, unknown deps or cycles."""


@dataclass(frozen=True)
class Target:
    """A build target owning files matched by ``globs`` and depending on ``deps``."""

    name: str
    globs: tuple[str, ...]
    test_command: str
    deps: tuple[str, ...] = ()
    weight: int = 1


@dataclass(frozen=True)
class AffectedResult:
    """Sorted target names split by how they were reached."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_triggers: tuple[str, ...]
    unowned_paths: tuple[str, ...]

    @property
    def all_targets(self) -> tuple[str, ...]:
        return tuple(sorted(self.direct + self.transitive))

    @property
    def root_invalidated(self) -> bool:
        return bool(self.root_triggers)


@dataclass(frozen=True)
class TestBatch:
    """A group of test commands whose combined weight fits the batch budget."""

    __test__ = False  # not a pytest test class

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


@lru_cache(maxsize=256)
def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a path glob; ``**`` spans directories, ``*`` and ``?`` do not."""
    out: list[str] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if pattern.startswith("**/", index):
            out.append("(?:[^/]+/)*")
            index += 3
        elif pattern.startswith("**", index):
            out.append(".*")
            index += 2
        elif char == "*":
            out.append("[^/]*")
            index += 1
        elif char == "?":
            out.append("[^/]")
            index += 1
        elif char == "[" and (close := pattern.find("]", index + 2)) != -1:
            body = pattern[index + 1:close]
            if body.startswith("!"):
                body = "^" + body[1:]
            out.append("[" + body.replace("\\", "\\\\") + "]")
            index = close + 1
        else:
            out.append(re.escape(char))
            index += 1
    return re.compile("".join(out) + r"\Z")


def match_path(path: str, pattern: str) -> bool:
    """Return whether the repository-relative ``path`` matches ``pattern``."""
    return glob_to_regex(pattern).match(path) is not None


class TargetGraph:
    """Validated, acyclic dependency graph of targets."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self.targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self.targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name!r} weight must be >= 1")
            self.targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self.targets}
        for target in self.targets.values():
            for dep in target.deps:
                if dep not in self.targets:
                    raise TargetGraphError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)
        self._check_acyclic()

    def _check_acyclic(self) -> None:
        state: dict[str, int] = {}  # 1 = visiting, 2 = done

        def visit(name: str, stack: list[str]) -> None:
            if state.get(name) == 2:
                return
            if state.get(name) == 1:
                cycle = stack[stack.index(name):] + [name]
                raise TargetGraphError("dependency cycle: " + " -> ".join(cycle))
            state[name] = 1
            for dep in self.targets[name].deps:
                visit(dep, stack + [name])
            state[name] = 2

        for name in sorted(self.targets):
            visit(name, [])

    def owners(self, path: str) -> tuple[str, ...]:
        """Sorted names of targets whose globs match ``path``."""
        return tuple(sorted(
            name for name, target in self.targets.items()
            if any(match_path(path, pattern) for pattern in target.globs)
        ))

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """All targets depending on any of ``names``, excluding ``names`` themselves."""
        seeds = set(names)
        seen: set[str] = set()
        pending = list(seeds)
        while pending:
            for dependent in self._dependents[pending.pop()]:
                if dependent not in seen:
                    seen.add(dependent)
                    pending.append(dependent)
        return seen - seeds


def compute_affected(
    changes: Iterable[FileChange],
    graph: TargetGraph,
    root_configs: Sequence[str] = DEFAULT_ROOT_CONFIGS,
) -> AffectedResult:
    """Compute direct and transitive affected targets for ``changes``.

    Paths are re-validated so hand-built :class:`FileChange` objects cannot
    smuggle traversal paths past the parser.
    """
    paths = sorted({validate_path(path) for change in changes for path in change.paths})
    triggers = tuple(path for path in paths
                     if any(match_path(path, pattern) for pattern in root_configs))
    direct: set[str] = set()
    unowned: list[str] = []
    for path in paths:
        owners = graph.owners(path)
        direct.update(owners)
        if not owners and path not in triggers:
            unowned.append(path)
    if triggers:
        direct = set(graph.targets)
    transitive = graph.dependents_closure(direct)
    return AffectedResult(tuple(sorted(direct)), tuple(sorted(transitive)), triggers, tuple(unowned))


def plan_test_batches(
    target_names: Iterable[str],
    graph: TargetGraph,
    max_batch_weight: int,
) -> tuple[TestBatch, ...]:
    """Pack targets into batches with deterministic first-fit-decreasing.

    Targets sharing a test command run it once, weighted by the heaviest of
    them.  Commands heavier than ``max_batch_weight`` get a batch of their own.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be >= 1")
    by_command: dict[str, list[Target]] = {}
    for name in sorted(set(target_names)):
        if name not in graph.targets:
            raise TargetGraphError(f"unknown target: {name!r}")
        target = graph.targets[name]
        by_command.setdefault(target.test_command, []).append(target)
    items = sorted(
        ((max(t.weight for t in group), command, [t.name for t in group])
         for command, group in by_command.items()),
        key=lambda item: (-item[0], item[1]),
    )
    bins: list[tuple[int, list[str], list[str]]] = []
    for weight, command, names in items:
        for index, (used, bin_targets, bin_commands) in enumerate(bins):
            if used + weight <= max_batch_weight:
                bins[index] = (used + weight, bin_targets + names, bin_commands + [command])
                break
        else:
            bins.append((weight, list(names), [command]))
    return tuple(TestBatch(tuple(sorted(names)), tuple(commands), used)
                 for used, names, commands in bins)
