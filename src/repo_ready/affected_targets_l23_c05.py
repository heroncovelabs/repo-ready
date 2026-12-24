"""Map parsed diff file changes to affected build targets and a test plan.

A :class:`TargetGraph` holds :class:`Target` definitions: each target owns
files via glob patterns (``*`` and ``?`` stay within one path segment, ``**``
spans any number of segments) and may depend on other targets.  A changed path
directly affects every target owning it; dependents of those targets are
affected transitively.  Changes to root-config files (global lockfiles and
build configs) invalidate every target.

``plan_test_batches`` turns affected targets into a deterministic, minimal set
of test commands: targets sharing a command run it once, and commands are
packed first-fit-decreasing by weight into batches of bounded total weight.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_c05 import FileChange, parse_unified_diff, validate_repo_path

DEFAULT_ROOT_CONFIG_GLOBS = (
    "pyproject.toml",
    "setup.cfg",
    "requirements*.txt",
    "requirements.lock",
    "poetry.lock",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "go.sum",
    ".github/workflows/**",
)


class TargetGraphError(ValueError):
    """Raised for invalid target definitions or unknown target names."""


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
    return re.compile("".join(parts) + r"\Z")


def glob_match(pattern: str, path: str) -> bool:
    """Return whether repository path ``path`` matches glob ``pattern``."""
    return _compile_glob(pattern).match(path) is not None


@dataclass(frozen=True)
class Target:
    """A build target owning files matched by ``globs``."""

    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    test_command: str | None = None
    weight: int = 1


class TargetGraph:
    """Validated, acyclic target dependency graph."""

    def __init__(
        self,
        targets: Iterable[Target],
        root_globs: Iterable[str] = DEFAULT_ROOT_CONFIG_GLOBS,
    ) -> None:
        self._targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self._targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if isinstance(target.weight, bool) or not isinstance(target.weight, int) or target.weight < 1:
                raise TargetGraphError(f"target {target.name!r} needs a positive integer weight")
            self._targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self._targets}
        for target in self._targets.values():
            for dep in target.deps:
                if dep not in self._targets:
                    raise TargetGraphError(f"target {target.name!r} depends on unknown {dep!r}")
                self._dependents[dep].add(target.name)
        self._check_acyclic()
        self.root_globs = tuple(root_globs)

    def _check_acyclic(self) -> None:
        done: set[str] = set()
        active: list[str] = []

        def visit(name: str) -> None:
            if name in done:
                return
            if name in active:
                cycle = active[active.index(name) :] + [name]
                raise TargetGraphError("dependency cycle: " + " -> ".join(cycle))
            active.append(name)
            for dep in sorted(self._targets[name].deps):
                visit(dep)
            active.pop()
            done.add(name)

        for name in sorted(self._targets):
            visit(name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._targets))

    def target(self, name: str) -> Target:
        try:
            return self._targets[name]
        except KeyError:
            raise TargetGraphError(f"unknown target: {name!r}") from None

    def is_root_config(self, path: str) -> bool:
        return any(glob_match(pattern, path) for pattern in self.root_globs)

    def owners(self, path: str) -> tuple[str, ...]:
        """Names of targets whose globs match ``path``, sorted."""
        return tuple(
            name
            for name in self.names
            if any(glob_match(pattern, path) for pattern in self._targets[name].globs)
        )

    def dependents_closure(self, names: Iterable[str]) -> frozenset[str]:
        """``names`` plus every target that transitively depends on them."""
        seen: set[str] = set()
        pending = [self.target(name).name for name in names]
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                pending.extend(self._dependents[name])
        return frozenset(seen)


@dataclass(frozen=True)
class ImpactReport:
    """Affected targets grouped by why they are affected."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    invalidated: tuple[str, ...]
    root_triggers: tuple[str, ...]
    unmatched_paths: tuple[str, ...]

    @property
    def affected(self) -> tuple[str, ...]:
        return tuple(sorted(self.direct + self.transitive + self.invalidated))

    @property
    def root_invalidated(self) -> bool:
        return bool(self.root_triggers)


def compute_impact(changes: Iterable[FileChange], graph: TargetGraph) -> ImpactReport:
    """Compute direct, transitive and root-invalidated targets for ``changes``.

    Paths are re-validated so hand-built changes fail closed as well.
    """
    direct: set[str] = set()
    roots: set[str] = set()
    unmatched: set[str] = set()
    for change in changes:
        for raw_path in change.touched_paths:
            path = validate_repo_path(raw_path)
            owners = graph.owners(path)
            direct.update(owners)
            if graph.is_root_config(path):
                roots.add(path)
            elif not owners:
                unmatched.add(path)
    transitive = graph.dependents_closure(direct) - direct
    invalidated = set(graph.names) - direct - transitive if roots else set()
    return ImpactReport(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        invalidated=tuple(sorted(invalidated)),
        root_triggers=tuple(sorted(roots)),
        unmatched_paths=tuple(sorted(unmatched)),
    )


def affected_from_diff(diff_text: str, graph: TargetGraph) -> ImpactReport:
    """Parse ``diff_text`` and compute its impact on ``graph``."""
    return compute_impact(parse_unified_diff(diff_text), graph)


@dataclass(frozen=True)
class CommandBatch:
    """Test commands to run together and the targets they cover."""

    commands: tuple[str, ...]
    targets: tuple[str, ...]
    weight: int


def plan_test_batches(
    targets: Iterable[str], graph: TargetGraph, max_batch_weight: int
) -> tuple[CommandBatch, ...]:
    """Pack the test commands of ``targets`` into weight-bounded batches.

    Targets without a test command are skipped.  Targets sharing a command
    run it once, costing the heaviest of their weights.  Commands are placed
    heaviest first (ties by command text) into the first batch with room; a
    command heavier than ``max_batch_weight`` gets a batch of its own.
    """
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be positive")
    units: dict[str, tuple[int, set[str]]] = {}
    for name in set(targets):
        target = graph.target(name)
        if not target.test_command:
            continue
        weight, covered = units.get(target.test_command, (0, set()))
        units[target.test_command] = (max(weight, target.weight), covered | {name})

    batches: list[tuple[list[str], set[str], int]] = []
    for command, (weight, covered) in sorted(units.items(), key=lambda item: (-item[1][0], item[0])):
        for position, (commands, batch_targets, total) in enumerate(batches):
            if total + weight <= max_batch_weight:
                commands.append(command)
                batches[position] = (commands, batch_targets | covered, total + weight)
                break
        else:
            batches.append(([command], set(covered), weight))
    return tuple(
        CommandBatch(commands=tuple(commands), targets=tuple(sorted(covered)), weight=total)
        for commands, covered, total in batches
    )
