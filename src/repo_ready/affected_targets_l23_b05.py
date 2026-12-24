"""Map parsed diff changes to affected build targets and minimal test commands.

A :class:`Target` owns the files under one or more glob ``patterns`` and lists
the targets it ``depends_on``.  :func:`compute_impact` takes the
:class:`~repo_ready.diff_hunk_parser_l23_b05.FileChange` records from a diff and
returns:

* ``direct``: targets owning a changed file (the old path of a rename also
  counts, so a moved file marks its former owner);
* ``transitive``: targets that depend, directly or indirectly, on a direct one;
* ``all_targets`` when a root-config file (``ROOT_CONFIG_PATTERNS``, such as a
  lockfile or the workspace config) changed: every target is then affected.

:func:`plan_test_batches` splits the affected targets into batches whose total
weight stays within ``max_weight`` (greedy, heaviest first, ties by name).
Each batch becomes one test command.  Unsafe paths raise
:class:`~repo_ready.diff_hunk_parser_l23_b05.UnsafePathError`.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable
from dataclasses import dataclass

from .diff_hunk_parser_l23_b05 import FileChange, validate_repo_path

__all__ = [
    "ImpactResult",
    "Target",
    "TargetGraphError",
    "TestBatch",
    "ROOT_CONFIG_PATTERNS",
    "compute_impact",
    "plan_test_batches",
]

# Changes to these files invalidate every target (lockfiles and global config).
ROOT_CONFIG_PATTERNS: tuple[str, ...] = (
    "requirements.lock",
    "pyproject.toml",
    "*.lock",
    "package-lock.json",
    "poetry.lock",
    "Cargo.lock",
    "go.sum",
    "build.root.*",
)


class TargetGraphError(ValueError):
    """Raised when the target graph is malformed (duplicates, unknown deps, cycles)."""


@dataclass(frozen=True)
class Target:
    """A build target: unique ``name``, owning glob ``patterns``, ``weight`` and deps."""

    name: str
    patterns: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""


@dataclass(frozen=True)
class TestBatch:
    """One minimal test run: the targets it covers and their total weight."""

    targets: tuple[str, ...]
    weight: int
    command: str


@dataclass
class ImpactResult:
    """Affected targets for one diff. All tuples are sorted by name."""

    direct: tuple[str, ...] = ()
    transitive: tuple[str, ...] = ()
    all_targets: bool = False
    root_config_changed: tuple[str, ...] = ()

    @property
    def affected(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.direct) | set(self.transitive)))


def _validate_graph(targets: Iterable[Target]) -> dict[str, Target]:
    by_name: dict[str, Target] = {}
    for target in targets:
        if not isinstance(target.name, str) or not target.name:
            raise TargetGraphError("target name must be a non-empty string")
        if target.name in by_name:
            raise TargetGraphError(f"duplicate target name {target.name!r}")
        if isinstance(target.weight, bool) or not isinstance(target.weight, int) or target.weight < 1:
            raise TargetGraphError(f"target {target.name!r} weight must be a positive integer")
        if not target.patterns:
            raise TargetGraphError(f"target {target.name!r} has no patterns")
        by_name[target.name] = target
    for target in by_name.values():
        for dependency in target.depends_on:
            if dependency not in by_name:
                raise TargetGraphError(
                    f"target {target.name!r} depends on unknown target {dependency!r}"
                )
    _check_acyclic(by_name)
    return by_name


def _check_acyclic(by_name: dict[str, Target]) -> None:
    """Depth-first search; raise on the first back edge."""
    state: dict[str, int] = {}  # 1 = on stack, 2 = finished

    def visit(name: str, trail: list[str]) -> None:
        state[name] = 1
        for dependency in by_name[name].depends_on:
            if state.get(dependency) == 1:
                cycle = trail[trail.index(dependency):] + [dependency] if dependency in trail else [name, dependency]
                raise TargetGraphError("dependency cycle: " + " -> ".join(cycle))
            if dependency not in state:
                visit(dependency, trail + [dependency])
        state[name] = 2

    for name in sorted(by_name):
        if name not in state:
            visit(name, [name])


def _match(path: str, pattern: str) -> bool:
    """Glob match: ``*``/``?`` stay inside one segment; ``**`` spans any depth.

    Both the path and the pattern are split on ``/``.  A ``**`` segment matches
    zero or more whole path segments; every other segment is matched with
    :func:`fnmatch.fnmatchcase` against exactly one path segment.
    """
    pattern_parts = [part for part in pattern.replace("\\", "/").split("/") if part not in ("", ".")]
    path_parts = path.split("/")
    return _match_parts(tuple(path_parts), tuple(pattern_parts))


def _match_parts(path: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == "**":
        return any(_match_parts(path[i:], rest) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatch.fnmatchcase(path[0], head) and _match_parts(path[1:], rest)


def _owns(target: Target, path: str) -> bool:
    return any(_match(path, pattern) for pattern in target.patterns)


def _is_root_config(path: str) -> bool:
    # Root patterns are anchored to the repository root: a nested lockfile
    # such as docs/vendor/Cargo.lock is an ordinary file, not global config.
    return any(_match(path, pattern) for pattern in ROOT_CONFIG_PATTERNS)


def _changed_paths(change: FileChange) -> list[str]:
    paths = [validate_repo_path(change.path)]
    if change.old_path is not None:
        paths.append(validate_repo_path(change.old_path))
    return paths


def compute_impact(targets: Iterable[Target], changes: Iterable[FileChange]) -> ImpactResult:
    """Return the :class:`ImpactResult` for ``changes`` against ``targets``.

    Raises :class:`TargetGraphError` for a malformed graph and
    :class:`~repo_ready.diff_hunk_parser_l23_b05.UnsafePathError` for unsafe paths.
    """
    by_name = _validate_graph(targets)
    changed: set[str] = set()
    for change in changes:
        changed.update(_changed_paths(change))

    root_hits = tuple(sorted(path for path in changed if _is_root_config(path)))
    if root_hits:
        names = tuple(sorted(by_name))
        return ImpactResult(direct=names, transitive=(), all_targets=True,
                            root_config_changed=root_hits)

    direct = {name for name, target in by_name.items()
              if any(_owns(target, path) for path in changed)}

    dependents: dict[str, set[str]] = {name: set() for name in by_name}
    for name, target in by_name.items():
        for dependency in target.depends_on:
            dependents[dependency].add(name)

    transitive: set[str] = set()
    pending = list(direct)
    while pending:
        current = pending.pop()
        for dependent in dependents[current]:
            if dependent not in direct and dependent not in transitive:
                transitive.add(dependent)
                pending.append(dependent)

    return ImpactResult(direct=tuple(sorted(direct)), transitive=tuple(sorted(transitive)))


def plan_test_batches(
    targets: Iterable[Target], affected: Iterable[str], max_weight: int
) -> tuple[TestBatch, ...]:
    """Split ``affected`` target names into weight-bounded batches.

    Greedy first-fit over targets sorted by (-weight, name).  Each batch's
    ``command`` joins the targets' ``test_command`` values (or a default
    ``test --target NAME``) with `` && ``.  Raises ``ValueError`` when
    ``max_weight`` is not a positive integer or a name is unknown, and
    :class:`TargetGraphError` for a malformed graph.
    """
    if isinstance(max_weight, bool) or not isinstance(max_weight, int) or max_weight < 1:
        raise ValueError("max_weight must be a positive integer")
    by_name = _validate_graph(targets)
    names = set(affected)
    for name in names:
        if name not in by_name:
            raise ValueError(f"unknown affected target {name!r}")
    ordered = sorted(names, key=lambda name: (-by_name[name].weight, name))

    bins: list[list[str]] = []
    weights: list[int] = []
    for name in ordered:
        weight = by_name[name].weight
        for index, total in enumerate(weights):
            if total + weight <= max_weight:
                bins[index].append(name)
                weights[index] += weight
                break
        else:
            bins.append([name])
            weights.append(weight)

    batches = []
    for members, total in zip(bins, weights):
        members = sorted(members)
        commands = [by_name[name].test_command or f"test --target {name}" for name in members]
        batches.append(TestBatch(targets=tuple(members), weight=total,
                                 command=" && ".join(commands)))
    return tuple(batches)
