"""Map parsed diff files to affected build targets and a minimal test plan.

A :class:`BuildTarget` owns repository files through glob ``patterns``, lists
the names of the targets it ``depends_on``, carries an integer ``weight`` (for
example an estimated test cost) and a ``test_command``.

:func:`compute_affected` takes the :class:`~repo_ready.diff_hunk_parser_l23_c05.FileDiff`
records of a change and returns an :class:`AffectedReport`:

* ``direct``: targets owning a touched path (old and new side of renames and
  deletions both count).
* ``transitive``: every target that depends, directly or indirectly, on a
  direct target.
* ``affected``: the sorted union of both.
* ``invalidated_all``: true when a touched path matches one of the root
  ``global_patterns`` (for example a lockfile or root config); then every
  target is affected.

:func:`plan_test_batches` packs affected targets into batches whose total
weight does not exceed a capacity, using a deterministic largest-first
assignment.  Each batch has one combined test command.

Glob patterns support ``*``, ``?``, ``[...]`` within a path segment and ``**``
for any number of whole segments.  Unsafe patterns and paths (absolute or
containing ``..``) raise :class:`~repo_ready.diff_hunk_parser_l23_c05.UnsafePathError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

from .diff_hunk_parser_l23_c05 import FileDiff, validate_repo_path

__all__ = [
    "AffectedReport",
    "BuildTarget",
    "TargetConfigError",
    "TestBatch",
    "compute_affected",
    "glob_match",
    "plan_test_batches",
]


class TargetConfigError(ValueError):
    """Raised when the target configuration is malformed."""


@dataclass(frozen=True)
class BuildTarget:
    """A build or test target: owned file patterns, dependencies and cost."""

    name: str
    patterns: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""


@dataclass(frozen=True)
class AffectedReport:
    """Result of :func:`compute_affected`; all name tuples are sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    affected: tuple[str, ...]
    invalidated_all: bool
    changed_paths: tuple[str, ...]


@dataclass(frozen=True)
class TestBatch:
    """One batch of targets run together under a single command."""

    index: int
    targets: tuple[str, ...]
    weight: int
    command: str


@dataclass
class _Batch:
    weight: int = 0
    names: list[str] = field(default_factory=list)


def _segments(path: str) -> list[str]:
    return [segment for segment in path.split("/") if segment not in ("", ".")]


def _match_segments(pattern: list[str], path: list[str]) -> bool:
    if not pattern:
        return not path
    head = pattern[0]
    if head == "**":
        return any(_match_segments(pattern[1:], path[i:]) for i in range(len(path) + 1))
    if not path:
        return False
    return fnmatchcase(path[0], head) and _match_segments(pattern[1:], path[1:])


def _normalize_pattern(pattern: str) -> str:
    if not isinstance(pattern, str):
        raise TargetConfigError(f"pattern must be a string, got {type(pattern).__name__}")
    if pattern.strip() == "":
        raise TargetConfigError("pattern must not be empty")
    if pattern.startswith("/") or "\\" in pattern:
        raise TargetConfigError(f"pattern must be relative and use '/': {pattern!r}")
    if ".." in pattern.split("/"):
        raise TargetConfigError(f"pattern must not traverse upwards: {pattern!r}")
    segments = _segments(pattern)
    if not segments:
        raise TargetConfigError(f"pattern has no components: {pattern!r}")
    return "/".join(segments)


def glob_match(pattern: str, path: str) -> bool:
    """Return whether repo-relative ``path`` matches glob ``pattern``.

    ``path`` is validated first (see :func:`validate_repo_path`), so unsafe
    paths raise instead of matching.
    """
    safe_path = validate_repo_path(path)
    safe_pattern = _normalize_pattern(pattern)
    return _match_segments(_segments(safe_pattern), _segments(safe_path))


def _index_targets(targets: Iterable[BuildTarget]) -> dict[str, BuildTarget]:
    by_name: dict[str, BuildTarget] = {}
    for target in targets:
        if not isinstance(target.name, str) or not target.name.strip():
            raise TargetConfigError("target name must be a non-empty string")
        if target.name in by_name:
            raise TargetConfigError(f"duplicate target name {target.name!r}")
        if isinstance(target.weight, bool) or not isinstance(target.weight, int) or target.weight < 1:
            raise TargetConfigError(f"target {target.name!r} weight must be an integer >= 1")
        for pattern in target.patterns:
            _normalize_pattern(pattern)
        by_name[target.name] = target
    for target in by_name.values():
        for dependency in target.depends_on:
            if dependency not in by_name:
                raise TargetConfigError(
                    f"target {target.name!r} depends on unknown target {dependency!r}"
                )
    return by_name


def _touched_paths(diffs: Iterable[FileDiff]) -> tuple[str, ...]:
    paths: set[str] = set()
    for diff in diffs:
        for raw in diff.touched_paths:
            paths.add(validate_repo_path(raw))
    return tuple(sorted(paths))


def compute_affected(
    targets: Iterable[BuildTarget],
    diffs: Iterable[FileDiff],
    global_patterns: Iterable[str] = (),
) -> AffectedReport:
    """Return the targets affected by ``diffs``; see the module docstring."""
    by_name = _index_targets(targets)
    roots = tuple(_normalize_pattern(pattern) for pattern in global_patterns)
    changed = _touched_paths(diffs)

    invalidated = any(
        _match_segments(_segments(root), _segments(path))
        for root in roots
        for path in changed
    )
    if invalidated:
        everything = tuple(sorted(by_name))
        return AffectedReport(
            direct=everything,
            transitive=(),
            affected=everything,
            invalidated_all=True,
            changed_paths=changed,
        )

    direct = {
        name
        for name, target in by_name.items()
        for pattern in target.patterns
        for path in changed
        if _match_segments(_segments(_normalize_pattern(pattern)), _segments(path))
    }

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

    return AffectedReport(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        affected=tuple(sorted(direct | transitive)),
        invalidated_all=False,
        changed_paths=changed,
    )


def plan_test_batches(
    targets: Iterable[BuildTarget],
    affected: Iterable[str],
    capacity: int,
) -> tuple[TestBatch, ...]:
    """Pack ``affected`` target names into weight-bounded test batches.

    Targets are placed largest weight first (ties broken by name) into the
    first existing batch with room, opening a new batch otherwise.  Each batch
    weight is at most ``capacity``.  Each batch's command joins the non-empty
    ``test_command`` values of its targets with `` && ``, in name order.

    Raises :class:`TargetConfigError` when ``capacity`` is not a positive
    integer, when a name is unknown, or when a single target outweighs
    ``capacity``.  Duplicate affected names are counted once.
    """
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
        raise TargetConfigError("capacity must be an integer >= 1")
    by_name = _index_targets(targets)
    names = set()
    for name in affected:
        if name not in by_name:
            raise TargetConfigError(f"unknown affected target {name!r}")
        names.add(name)

    ordered = sorted(names, key=lambda name: (-by_name[name].weight, name))
    batches: list[_Batch] = []
    for name in ordered:
        weight = by_name[name].weight
        if weight > capacity:
            raise TargetConfigError(
                f"target {name!r} weight {weight} exceeds capacity {capacity}"
            )
        for batch in batches:
            if batch.weight + weight <= capacity:
                break
        else:
            batch = _Batch()
            batches.append(batch)
        batch.weight += weight
        batch.names.append(name)

    result = []
    for index, batch in enumerate(batches):
        member_names = tuple(sorted(batch.names))
        commands = [
            by_name[name].test_command for name in member_names if by_name[name].test_command
        ]
        result.append(
            TestBatch(
                index=index,
                targets=member_names,
                weight=batch.weight,
                command=" && ".join(commands),
            )
        )
    return tuple(result)
