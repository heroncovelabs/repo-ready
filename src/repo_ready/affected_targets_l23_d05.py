"""Map changed files to affected build targets and a minimal test plan.

A :class:`Target` owns the glob ``patterns`` of its source files, may list
``deps`` (names of other targets it depends on), has a positive integer
``weight`` (its test cost) and a ``test_command``.

:func:`compute_impact` takes the parsed :class:`~repo_ready.diff_hunk_parser_l23_d05.FileDiff`
records and returns an :class:`Impact`:

* ``direct``: targets whose patterns match a changed path (including the old
  path of a rename and both sides of a deletion).
* ``transitive``: direct targets plus every target that depends on them,
  directly or indirectly.
* ``invalidate_all``: true when a changed path matches a root-config pattern
  (lockfiles, global configs).  Every target is then affected.
* ``batches``: ``transitive`` split into batches of test commands with a
  total weight not above ``max_batch_weight``, packed deterministically
  (heaviest first, then by name).

Unsafe paths (absolute, empty, or containing ``..``) raise
:class:`UnsafePathError` before anything is computed: fail-closed.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .diff_hunk_parser_l23_d05 import FileDiff, UnsafePathError

__all__ = [
    "DEFAULT_ROOT_PATTERNS",
    "Batch",
    "Impact",
    "Target",
    "TargetGraphError",
    "compute_impact",
    "glob_match",
    "safe_path",
]

DEFAULT_ROOT_PATTERNS: tuple[str, ...] = (
    "requirements*.lock",
    "*.lock",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "Makefile",
    "tox.ini",
    ".github/workflows/*",
)


class TargetGraphError(ValueError):
    """Raised for a malformed target graph (duplicates, unknown deps, cycles)."""


@dataclass(frozen=True)
class Target:
    """A build target with source globs, dependencies and a test cost."""

    name: str
    patterns: tuple[str, ...]
    deps: tuple[str, ...] = ()
    weight: int = 1
    test_command: str = ""


@dataclass(frozen=True)
class Batch:
    """A group of targets whose test commands run together."""

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


@dataclass(frozen=True)
class Impact:
    """Result of :func:`compute_impact`; all tuples are sorted."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    invalidate_all: bool
    batches: tuple[Batch, ...] = field(default_factory=tuple)


def safe_path(raw: object) -> str:
    """Return a normalized repo-relative POSIX path or raise UnsafePathError."""
    if not isinstance(raw, str):
        raise UnsafePathError(f"path must be a string: {raw!r}")
    if raw.strip() == "":
        raise UnsafePathError("empty path")
    text = raw.replace("\\", "/")
    if text.startswith("/") or (len(text) >= 2 and text[1] == ":"):
        raise UnsafePathError(f"absolute path rejected: {raw!r}")
    parts = text.split("/")
    if ".." in parts:
        raise UnsafePathError(f"path traversal rejected: {raw!r}")
    cleaned = "/".join(p for p in parts if p not in ("", "."))
    if not cleaned:
        raise UnsafePathError(f"empty path: {raw!r}")
    return cleaned


def glob_match(pattern: str, path: str) -> bool:
    """Match ``path`` against ``pattern`` where ``**`` spans directories.

    ``*`` and ``?`` do not cross ``/``.  A ``dir/**/x`` pattern also matches
    ``dir/x``.  Matching is case-sensitive and purely lexical.
    """
    if "**" not in pattern:
        return _segment_match(pattern.split("/"), path.split("/"))
    return _globstar_match(pattern.split("/"), path.split("/"))


def _segment_match(pat: list[str], parts: list[str]) -> bool:
    if len(pat) != len(parts):
        return False
    return all(fnmatch.fnmatchcase(p, q) for p, q in zip(parts, pat))


def _globstar_match(pat: list[str], parts: list[str]) -> bool:
    if not pat:
        return not parts
    head, rest = pat[0], pat[1:]
    if head == "**":
        # "**" matches zero or more whole path segments.
        for cut in range(len(parts) + 1):
            if _globstar_match(rest, parts[cut:]):
                return True
        return False
    if not parts:
        return False
    return fnmatch.fnmatchcase(parts[0], head) and _globstar_match(rest, parts[1:])


def _validate_graph(targets: Sequence[Target]) -> dict[str, Target]:
    by_name: dict[str, Target] = {}
    for target in targets:
        if not isinstance(target.name, str) or not target.name:
            raise TargetGraphError("target name must be a non-empty string")
        if target.name in by_name:
            raise TargetGraphError(f"duplicate target name {target.name!r}")
        if isinstance(target.weight, bool) or not isinstance(target.weight, int) or target.weight < 1:
            raise TargetGraphError(f"target {target.name!r} weight must be a positive integer")
        by_name[target.name] = target
    for target in by_name.values():
        for dep in target.deps:
            if dep not in by_name:
                raise TargetGraphError(f"target {target.name!r} depends on unknown target {dep!r}")
    _check_acyclic(by_name)
    return by_name


def _check_acyclic(by_name: dict[str, Target]) -> None:
    state: dict[str, int] = {}  # 1 = on stack, 2 = done

    def visit(name: str, trail: list[str]) -> None:
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            cycle = trail[trail.index(name):] + [name]
            raise TargetGraphError("dependency cycle: " + " -> ".join(cycle))
        state[name] = 1
        for dep in sorted(set(by_name[name].deps)):
            visit(dep, trail + [name])
        state[name] = 2

    for name in sorted(by_name):
        visit(name, [])


def _direct_owners(paths: Iterable[str], by_name: dict[str, Target]) -> set[str]:
    owners: set[str] = set()
    for name, target in by_name.items():
        for pattern in target.patterns:
            if any(glob_match(pattern, path) for path in paths):
                owners.add(name)
                break
    return owners


def _transitive(direct: set[str], by_name: dict[str, Target]) -> set[str]:
    dependents: dict[str, set[str]] = {name: set() for name in by_name}
    for name, target in by_name.items():
        for dep in target.deps:
            dependents[dep].add(name)
    affected: set[str] = set()
    pending = list(direct)
    while pending:
        name = pending.pop()
        if name not in affected:
            affected.add(name)
            pending.extend(dependents[name])
    return affected


def _pack_batches(
    names: Iterable[str], by_name: dict[str, Target], max_batch_weight: int
) -> tuple[Batch, ...]:
    """First-fit-decreasing packing; ties broken by name for determinism.

    A target heavier than ``max_batch_weight`` cannot be split, so it gets a
    batch of its own rather than being dropped.
    """
    ordered = sorted(names, key=lambda n: (-by_name[n].weight, n))
    bins: list[list[str]] = []
    loads: list[int] = []
    for name in ordered:
        weight = by_name[name].weight
        for index, load in enumerate(loads):
            if load + weight <= max_batch_weight:
                bins[index].append(name)
                loads[index] += weight
                break
        else:
            bins.append([name])
            loads.append(weight)
    batches = []
    for members in bins:
        members = sorted(members)
        batches.append(
            Batch(
                targets=tuple(members),
                weight=sum(by_name[m].weight for m in members),
                commands=tuple(
                    by_name[m].test_command for m in members if by_name[m].test_command
                ),
            )
        )
    batches.sort(key=lambda b: (-b.weight, b.targets))
    return tuple(batches)


def compute_impact(
    changed: Iterable[FileDiff],
    targets: Sequence[Target],
    max_batch_weight: int = 10,
    root_patterns: Iterable[str] = DEFAULT_ROOT_PATTERNS,
) -> Impact:
    """Compute direct, transitive and root-invalidated targets for ``changed``.

    Every path involved in a change (the new path, the old path of a rename
    and the path of a deletion) is validated with :func:`safe_path`; an unsafe
    one raises :class:`UnsafePathError`.  If any path matches a root pattern,
    ``invalidate_all`` is set and every target is affected.
    """
    if isinstance(max_batch_weight, bool) or not isinstance(max_batch_weight, int):
        raise TypeError("max_batch_weight must be an integer")
    if max_batch_weight < 1:
        raise ValueError("max_batch_weight must be at least 1")

    by_name = _validate_graph(list(targets))

    paths: set[str] = set()
    for record in changed:
        paths.add(safe_path(record.path))
        if record.old_path is not None:
            paths.add(safe_path(record.old_path))

    roots = tuple(root_patterns)
    invalidate_all = any(glob_match(pattern, path) for pattern in roots for path in paths)

    direct = _direct_owners(paths, by_name)
    if invalidate_all:
        affected = set(by_name)
    else:
        affected = _transitive(direct, by_name)

    names = sorted(affected)
    return Impact(
        direct=tuple(sorted(direct)),
        transitive=tuple(names),
        invalidate_all=invalidate_all,
        batches=_pack_batches(names, by_name, max_batch_weight),
    )
