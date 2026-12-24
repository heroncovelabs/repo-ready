"""Map parsed diff files to affected build targets and a batched test plan.

A :class:`TargetGraph` holds build targets, each owning a set of path globs,
depending on other targets, and optionally carrying a test command and a
weight (relative cost).  ``affected`` matches every path a diff touches (both
sides of a rename, the old path of a deletion) against target globs to find
*direct* targets, then walks reverse dependencies to find *transitive* ones.
A change to a root config such as a lockfile invalidates every target.

``plan_test_batches`` turns affected targets into a deterministic, minimal
test plan: targets sharing a command run it once, and commands are packed
first-fit-decreasing by weight into batches bounded by ``max_batch_weight``.

Globs use ``/`` separators; ``*`` and ``?`` never cross a ``/`` while ``**``
matches any number of directories.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .diff_hunk_parser_l23_a05 import DiffFile, validate_path

DEFAULT_ROOT_CONFIGS: tuple[str, ...] = (
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "requirements*.txt",
    "requirements.lock",
    "poetry.lock",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "go.sum",
)


class TargetGraphError(ValueError):
    """Raised for an invalid target graph or an unknown target name."""


@dataclass(frozen=True)
class Target:
    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    test_command: str | None = None
    weight: int = 1


@dataclass(frozen=True)
class Impact:
    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_triggers: tuple[str, ...]
    unmatched_paths: tuple[str, ...]

    @property
    def root_invalidated(self) -> bool:
        return bool(self.root_triggers)

    @property
    def affected(self) -> tuple[str, ...]:
        return tuple(sorted({*self.direct, *self.transitive}))


@dataclass(frozen=True)
class Batch:
    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


@lru_cache(maxsize=None)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            parts.append("(?:[^/]+/)*")
            index += 3
            continue
        if pattern.startswith("**", index):
            parts.append(".*")
            index += 2
            continue
        char = pattern[index]
        end = pattern.find("]", index + 1) if char == "[" else -1
        if char == "*":
            parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        elif end != -1:
            body = pattern[index + 1: end].replace("\\", "\\\\")
            if body.startswith("!"):
                body = "^" + body[1:]
            parts.append(f"[{body}]")
            index = end
        else:
            parts.append(re.escape(char))
        index += 1
    return re.compile("".join(parts) + r"\Z")


def match_glob(pattern: str, path: str) -> bool:
    """Return whether the repository-relative ``path`` matches ``pattern``."""
    return _glob_regex(pattern).match(path) is not None


class TargetGraph:
    def __init__(
        self,
        targets: Iterable[Target],
        root_configs: Iterable[str] = DEFAULT_ROOT_CONFIGS,
    ) -> None:
        self._targets: dict[str, Target] = {}
        for target in targets:
            if target.name in self._targets:
                raise TargetGraphError(f"duplicate target: {target.name!r}")
            if target.weight < 1:
                raise TargetGraphError(f"target {target.name!r} needs weight >= 1")
            self._targets[target.name] = target
        self._dependents: dict[str, set[str]] = {name: set() for name in self._targets}
        for target in self._targets.values():
            for dep in target.deps:
                if dep not in self._targets:
                    raise TargetGraphError(
                        f"target {target.name!r} depends on unknown {dep!r}"
                    )
                self._dependents[dep].add(target.name)
        self._check_acyclic()
        self.root_configs = tuple(root_configs)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._targets))

    def owners(self, path: str) -> tuple[str, ...]:
        """Targets whose globs match ``path``."""
        return tuple(
            name
            for name in self.names
            if any(match_glob(glob, path) for glob in self._targets[name].globs)
        )

    def dependents_closure(self, names: Iterable[str]) -> set[str]:
        """Every target that depends, directly or transitively, on ``names``."""
        pending = [self._require(name) for name in names]
        seen: set[str] = set()
        while pending:
            for dependent in self._dependents[pending.pop()]:
                if dependent not in seen:
                    seen.add(dependent)
                    pending.append(dependent)
        return seen

    def affected(self, diff_files: Iterable[DiffFile]) -> Impact:
        paths = sorted({validate_path(p) for diff in diff_files for p in diff.paths})
        triggers = tuple(
            p for p in paths if any(match_glob(g, p) for g in self.root_configs)
        )
        direct: set[str] = set()
        unmatched: list[str] = []
        for path in paths:
            owners = self.owners(path)
            direct.update(owners)
            if not owners and path not in triggers:
                unmatched.append(path)
        if triggers:
            transitive = set(self._targets) - direct
        else:
            transitive = self.dependents_closure(direct) - direct
        return Impact(
            direct=tuple(sorted(direct)),
            transitive=tuple(sorted(transitive)),
            root_triggers=triggers,
            unmatched_paths=tuple(unmatched),
        )

    def plan_test_batches(
        self, names: Iterable[str], max_batch_weight: int
    ) -> tuple[Batch, ...]:
        """Pack the test commands of ``names`` into weight-bounded batches.

        Targets sharing a command form one unit weighted by its heaviest
        member.  Units are placed first-fit in (weight desc, command asc)
        order; a unit heavier than ``max_batch_weight`` gets its own batch.
        """
        if max_batch_weight < 1:
            raise ValueError("max_batch_weight must be >= 1")
        units: dict[str, list[Target]] = {}
        for name in sorted(set(names)):
            target = self._targets[self._require(name)]
            if target.test_command:
                units.setdefault(target.test_command, []).append(target)
        weighted = sorted(
            ((max(t.weight for t in members), command, members)
             for command, members in units.items()),
            key=lambda unit: (-unit[0], unit[1]),
        )
        bins: list[tuple[list[str], list[str], int]] = []
        for weight, command, members in weighted:
            for index, (commands, targets, load) in enumerate(bins):
                if load + weight <= max_batch_weight:
                    bins[index] = (commands, targets, load + weight)
                    break
            else:
                commands, targets = [], []
                bins.append((commands, targets, weight))
            commands.append(command)
            targets.extend(t.name for t in members)
        return tuple(
            Batch(targets=tuple(sorted(targets)), commands=tuple(commands), weight=load)
            for commands, targets, load in bins
        )

    def _require(self, name: str) -> str:
        if name not in self._targets:
            raise TargetGraphError(f"unknown target: {name!r}")
        return name

    def _check_acyclic(self) -> None:
        state: dict[str, int] = {}  # 1 = visiting, 2 = done

        def visit(name: str, trail: tuple[str, ...]) -> None:
            if state.get(name) == 2:
                return
            if state.get(name) == 1:
                cycle = " -> ".join((*trail[trail.index(name):], name))
                raise TargetGraphError(f"dependency cycle: {cycle}")
            state[name] = 1
            for dep in self._targets[name].deps:
                visit(dep, (*trail, name))
            state[name] = 2

        for name in sorted(self._targets):
            visit(name, ())
