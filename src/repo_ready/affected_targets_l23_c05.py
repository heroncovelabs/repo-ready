"""Map parsed diff changes to affected build targets and minimal test batches.

A :class:`Target` names its source glob patterns, the names of the targets it
depends on, a positive integer ``weight`` (its test cost) and an optional
``test_command``.  Glob patterns use ``*`` (no ``/``), ``?`` and ``**`` (any
number of path segments, including none).

:func:`compute_affected` takes the :class:`~repo_ready.diff_hunk_parser_l23_c05.FileChange`
records from a diff and returns an :class:`ImpactReport`:

* ``direct``: targets owning a changed path through their source globs;
* ``transitive``: targets that depend, directly or indirectly, on a direct one;
* ``affected``: the union of both, sorted;
* ``invalidated_all``: true when a changed path matches a root configuration
  pattern (for example a lockfile), in which case every target is affected.

:func:`plan_test_batches` splits affected targets into at most ``batch_count``
batches using the longest-processing-time rule on weights, so batches are
balanced and the result is deterministic.  :func:`test_commands` lists the
distinct test commands of the affected targets.

Target graphs are validated: names must be non-empty and unique, dependencies
must exist, weights must be positive integers and dependency cycles raise
:class:`TargetCycleError`.  Unsafe glob patterns or paths raise
:class:`~repo_ready.diff_hunk_parser_l23_c05.PathTraversalError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .diff_hunk_parser_l23_c05 import FileChange, PathTraversalError, validate_repo_path

__all__ = [
    "ImpactReport",
    "Target",
    "TargetCycleError",
    "compute_affected",
    "glob_to_regex",
    "glob_matches",
    "plan_test_batches",
    "test_commands",
]


class TargetCycleError(ValueError):
    """Raised when target dependencies form a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("target dependency cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class Target:
    """A build target: its source globs, dependencies, test weight and test command."""

    name: str
    sources: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""


@dataclass(frozen=True)
class ImpactReport:
    """Result of mapping changes onto targets."""

    direct: tuple[str, ...] = ()
    transitive: tuple[str, ...] = ()
    affected: tuple[str, ...] = ()
    invalidated_all: bool = False
    changed_paths: tuple[str, ...] = ()
    root_triggers: tuple[str, ...] = ()


_GLOB_CACHE: dict[str, re.Pattern[str]] = {}


def glob_to_regex(pattern: str) -> str:
    """Translate a repo glob into an anchored regular expression string.

    ``**/`` matches zero or more whole directories, ``**`` matches anything,
    ``*`` matches within one segment and ``?`` matches one non-separator char.
    """
    if not isinstance(pattern, str):
        raise TypeError("glob pattern must be a string")
    if not pattern.strip():
        raise ValueError("glob pattern must be non-empty")
    normalized = pattern.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise PathTraversalError(pattern)
    if ".." in normalized.split("/"):
        raise PathTraversalError(pattern)
    out: list[str] = []
    index = 0
    while index < len(normalized):
        if normalized.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif normalized.startswith("**", index):
            out.append(".*")
            index += 2
        elif normalized[index] == "*":
            out.append("[^/]*")
            index += 1
        elif normalized[index] == "?":
            out.append("[^/]")
            index += 1
        else:
            out.append(re.escape(normalized[index]))
            index += 1
    return "^" + "".join(out) + "$"


def glob_matches(pattern: str, path: str) -> bool:
    """Return whether repo-relative ``path`` matches glob ``pattern``."""
    compiled = _GLOB_CACHE.get(pattern)
    if compiled is None:
        compiled = re.compile(glob_to_regex(pattern))
        _GLOB_CACHE[pattern] = compiled
    return compiled.match(validate_repo_path(path)) is not None


DEFAULT_ROOT_PATTERNS: tuple[str, ...] = (
    "*.lock",
    "requirements*.txt",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
)


def _validate_targets(targets: Iterable[Target]) -> dict[str, Target]:
    by_name: dict[str, Target] = {}
    for target in targets:
        if not isinstance(target, Target):
            raise TypeError("targets must be Target instances")
        if not target.name or not target.name.strip():
            raise ValueError("target name must be non-empty")
        if target.name in by_name:
            raise ValueError(f"duplicate target name {target.name!r}")
        if isinstance(target.weight, bool) or not isinstance(target.weight, int) or target.weight < 1:
            raise ValueError(f"target {target.name!r} weight must be a positive integer")
        for pattern in target.sources:
            glob_to_regex(pattern)
        by_name[target.name] = target
    for target in by_name.values():
        for dependency in target.depends_on:
            if dependency not in by_name:
                raise ValueError(f"target {target.name!r} depends on unknown target {dependency!r}")
    cycle = _find_target_cycle(by_name)
    if cycle is not None:
        raise TargetCycleError(cycle)
    return by_name


def _find_target_cycle(by_name: Mapping[str, Target]) -> tuple[str, ...] | None:
    state: dict[str, int] = {}  # 1 = on stack, 2 = done
    for root in sorted(by_name):
        if state.get(root) == 2:
            continue
        stack: list[str] = [root]
        iterators = [iter(sorted(set(by_name[root].depends_on)))]
        state[root] = 1
        while iterators:
            dependency = next(iterators[-1], None)
            if dependency is None:
                iterators.pop()
                state[stack.pop()] = 2
            elif state.get(dependency) == 1:
                return tuple(stack[stack.index(dependency) :]) + (dependency,)
            elif state.get(dependency) != 2:
                stack.append(dependency)
                state[dependency] = 1
                iterators.append(iter(sorted(set(by_name[dependency].depends_on))))
    return None


def compute_affected(
    targets: Iterable[Target],
    changes: Iterable[FileChange],
    root_patterns: Iterable[str] = DEFAULT_ROOT_PATTERNS,
) -> ImpactReport:
    """Return the targets affected by ``changes``.

    Direct targets own a touched path through their source globs.  Transitive
    targets depend on a direct target.  If any touched path matches a root
    pattern, every target is affected and ``invalidated_all`` is set.
    """
    by_name = _validate_targets(targets)
    roots = tuple(root_patterns)
    for pattern in roots:
        glob_to_regex(pattern)

    changed: set[str] = set()
    for change in changes:
        if not isinstance(change, FileChange):
            raise TypeError("changes must be FileChange instances")
        changed.update(change.touched_paths())
    changed_paths = tuple(sorted(changed))

    root_hits = tuple(
        path for path in changed_paths if any(glob_matches(pattern, path) for pattern in roots)
    )
    if root_hits:
        names = tuple(sorted(by_name))
        return ImpactReport(
            direct=names,
            transitive=(),
            affected=names,
            invalidated_all=True,
            changed_paths=changed_paths,
            root_triggers=root_hits,
        )

    direct = sorted(
        name
        for name, target in by_name.items()
        if any(glob_matches(pattern, path) for pattern in target.sources for path in changed_paths)
    )
    dependents: dict[str, set[str]] = {name: set() for name in by_name}
    for name, target in by_name.items():
        for dependency in target.depends_on:
            dependents[dependency].add(name)
    reached: set[str] = set()
    pending = list(direct)
    while pending:
        current = pending.pop()
        for dependent in dependents[current]:
            if dependent not in reached:
                reached.add(dependent)
                pending.append(dependent)
    transitive = sorted(reached - set(direct))
    return ImpactReport(
        direct=tuple(direct),
        transitive=tuple(transitive),
        affected=tuple(sorted(set(direct) | reached)),
        invalidated_all=False,
        changed_paths=changed_paths,
        root_triggers=(),
    )


def plan_test_batches(
    targets: Iterable[Target], names: Iterable[str], batch_count: int
) -> tuple[tuple[str, ...], ...]:
    """Split ``names`` into at most ``batch_count`` weight-balanced batches.

    Targets are assigned heaviest first (ties by name) to the batch with the
    smallest total weight (ties to the lowest index).  Each batch is sorted by
    name and empty batches are dropped.  Unknown names raise ``ValueError``.
    """
    if isinstance(batch_count, bool) or not isinstance(batch_count, int) or batch_count < 1:
        raise ValueError("batch_count must be a positive integer")
    by_name = _validate_targets(targets)
    selected = sorted(set(names))
    for name in selected:
        if name not in by_name:
            raise ValueError(f"unknown target {name!r}")
    if not selected:
        return ()
    slots = min(batch_count, len(selected))
    batches: list[list[str]] = [[] for _ in range(slots)]
    loads = [0] * slots
    order = sorted(selected, key=lambda name: (-by_name[name].weight, name))
    for name in order:
        index = min(range(slots), key=lambda i: (loads[i], i))
        batches[index].append(name)
        loads[index] += by_name[name].weight
    return tuple(tuple(sorted(batch)) for batch in batches if batch)


def test_commands(targets: Iterable[Target], names: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted distinct non-empty test commands of the named targets."""
    by_name = _validate_targets(targets)
    commands: set[str] = set()
    for name in names:
        if name not in by_name:
            raise ValueError(f"unknown target {name!r}")
        if by_name[name].test_command:
            commands.add(by_name[name].test_command)
    return tuple(sorted(commands))
