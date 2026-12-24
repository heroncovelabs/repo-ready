"""Map changed files to affected build targets and a minimal test plan.

A :class:`Target` owns glob patterns (``**`` matches any number of directory
segments), a tuple of direct dependency names, a test command and an integer
``weight`` used for batching.  :func:`compute_affected` takes the changed files
(``FileChange`` records from :mod:`repo_ready.diff_hunk_parser_l23_d05` or plain
path strings) and returns:

* ``direct``: targets whose patterns match a changed file;
* ``transitive``: every target that depends, directly or indirectly, on a
  direct target (the full affected set is ``affected``);
* ``invalidate_all``: true when a changed path matches a root-config pattern
  (for example a global lockfile), in which case every target is affected.

:func:`plan_test_batches` splits the commands of the affected targets into at
most ``max_batches`` batches with a deterministic longest-weight-first
assignment.  Invalid graphs (duplicate names, unknown dependencies, cycles,
bad weights) raise ``ValueError``; unsafe paths raise
:class:`repo_ready.diff_hunk_parser_l23_d05.UnsafePathError`.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from .diff_hunk_parser_l23_d05 import FileChange, validate_repo_path

__all__ = [
    "DEFAULT_ROOT_CONFIG_PATTERNS",
    "AffectedResult",
    "Target",
    "TestBatch",
    "compute_affected",
    "glob_match",
    "plan_test_batches",
]

# Changes to these files affect every target (global lockfiles and configs).
DEFAULT_ROOT_CONFIG_PATTERNS: tuple[str, ...] = (
    "*.lock",
    "*.lock.json",
    "requirements*.lock",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
    "Makefile",
    "**/conftest.py",
)


@dataclass(frozen=True)
class Target:
    """A build target: its file globs, dependencies, test command and weight."""

    name: str
    patterns: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    test_command: str = ""
    weight: int = 1


@dataclass(frozen=True)
class AffectedResult:
    """Outcome of :func:`compute_affected`; all tuples are sorted by name."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    invalidate_all: bool
    affected: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class TestBatch:
    """One batch of test commands with the target names it covers."""

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int


def _segments_match(pattern: list[str], path: list[str]) -> bool:
    if not pattern:
        return not path
    head = pattern[0]
    if head == "**":
        # "**" matches zero or more whole segments.
        return any(_segments_match(pattern[1:], path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatch.fnmatchcase(path[0], head) and _segments_match(pattern[1:], path[1:])


def glob_match(pattern: str, path: str) -> bool:
    """Return True when the repo-relative ``path`` matches ``pattern``.

    ``*`` and ``?`` do not cross ``/``; ``**`` as a whole segment matches any
    number of segments (including none).  Both arguments are normalized first.
    """
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("glob pattern must be a non-empty string")
    pattern_norm = "/".join(p for p in pattern.replace("\\", "/").split("/") if p not in ("", "."))
    if not pattern_norm:
        raise ValueError("glob pattern must be a non-empty string")
    return _segments_match(pattern_norm.split("/"), validate_repo_path(path).split("/"))


def _changed_paths(changes: Iterable[object]) -> tuple[str, ...]:
    """Collect every safe path a change touches (old and new side of renames)."""
    paths: set[str] = set()
    for change in changes:
        if isinstance(change, FileChange):
            candidates = [change.old_path, change.new_path]
        elif isinstance(change, str):
            candidates = [change]
        else:
            raise TypeError("changes must be FileChange records or path strings")
        for candidate in candidates:
            if candidate is not None:
                paths.add(validate_repo_path(candidate))
    return tuple(sorted(paths))


def _validate_graph(targets: Mapping[str, Target]) -> None:
    for name, target in targets.items():
        if not name:
            raise ValueError("target name must be non-empty")
        if target.weight < 1:
            raise ValueError(f"target {name!r} weight must be >= 1")
        for dependency in target.dependencies:
            if dependency not in targets:
                raise ValueError(f"target {name!r} depends on unknown target {dependency!r}")
    state: dict[str, int] = {}

    def visit(name: str, trail: list[str]) -> None:
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            cycle = trail[trail.index(name) :] + [name]
            raise ValueError("dependency cycle: " + " -> ".join(cycle))
        state[name] = 1
        for dependency in sorted(set(targets[name].dependencies)):
            visit(dependency, trail + [name])
        state[name] = 2

    for name in sorted(targets):
        visit(name, [])


def _index(targets: Iterable[Target]) -> dict[str, Target]:
    indexed: dict[str, Target] = {}
    for target in targets:
        if not isinstance(target, Target):
            raise TypeError("targets must be Target instances")
        if target.name in indexed:
            raise ValueError(f"duplicate target name {target.name!r}")
        indexed[target.name] = target
    _validate_graph(indexed)
    return indexed


def compute_affected(
    targets: Iterable[Target],
    changes: Iterable[object],
    root_config_patterns: Iterable[str] = DEFAULT_ROOT_CONFIG_PATTERNS,
) -> AffectedResult:
    """Compute direct, transitive and invalidate-all affected targets.

    ``changes`` may hold :class:`FileChange` records or plain path strings.
    A change that matches any root-config pattern sets ``invalidate_all`` and
    marks every target as affected.  Otherwise a target is *direct* when one of
    its patterns matches a changed path, and *transitive* when it depends on a
    direct or transitive target.  ``affected`` is the union, sorted by name.
    """
    graph = _index(targets)
    paths = _changed_paths(changes)
    roots = tuple(root_config_patterns)
    for pattern in roots:
        glob_match(pattern, "x")  # validates the pattern

    invalidate_all = any(glob_match(pattern, path) for pattern in roots for path in paths)
    if invalidate_all:
        everything = tuple(sorted(graph))
        return AffectedResult(direct=everything, transitive=(), invalidate_all=True, affected=everything)

    direct = {
        name
        for name, target in graph.items()
        if any(glob_match(pattern, path) for pattern in target.patterns for path in paths)
    }
    # Reverse edges: dependency -> targets that depend on it.
    dependents: dict[str, set[str]] = {name: set() for name in graph}
    for name, target in graph.items():
        for dependency in target.dependencies:
            dependents[dependency].add(name)
    affected = set(direct)
    pending = list(direct)
    while pending:
        current = pending.pop()
        for dependent in dependents[current]:
            if dependent not in affected:
                affected.add(dependent)
                pending.append(dependent)
    transitive = affected - direct
    return AffectedResult(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        invalidate_all=False,
        affected=tuple(sorted(affected)),
    )


def plan_test_batches(
    targets: Iterable[Target],
    affected: Iterable[str],
    max_batches: int = 1,
) -> tuple[TestBatch, ...]:
    """Split the test commands of ``affected`` targets into weighted batches.

    Targets are sorted by ``(-weight, name)`` and each is placed into the batch
    with the lowest total weight (ties go to the lowest index), which keeps the
    plan deterministic.  Targets with an empty ``test_command`` are skipped.
    Returns at most ``max_batches`` non-empty batches ordered by index.  Unknown
    names in ``affected`` raise ``ValueError``.  ``max_batches`` must be >= 1.
    """
    if isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches < 1:
        raise ValueError("max_batches must be an integer >= 1")
    graph = _index(targets)
    names = set(affected)
    for name in names:
        if name not in graph:
            raise ValueError(f"unknown affected target {name!r}")
    chosen = sorted((graph[name] for name in names if graph[name].test_command), key=lambda t: (-t.weight, t.name))
    bins: list[list[Target]] = [[] for _ in range(min(max_batches, len(chosen)))]
    loads = [0] * len(bins)
    for target in chosen:
        index = min(range(len(bins)), key=lambda i: (loads[i], i))
        bins[index].append(target)
        loads[index] += target.weight
    batches = []
    for members, load in zip(bins, loads):
        if not members:
            continue
        members.sort(key=lambda t: t.name)
        batches.append(
            TestBatch(
                targets=tuple(t.name for t in members),
                commands=tuple(t.test_command for t in members),
                weight=load,
            )
        )
    return tuple(batches)
