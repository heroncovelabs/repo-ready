"""Order accepted feature branches for sequential landing.

Each :class:`BranchCandidate` names an accepted branch, the repository paths it
changes and the branches that must land before it.  Two branches *overlap*
when they touch the same path or one touches a directory containing a path
the other touches.  When branches land one after another, a branch that
overlaps any branch landed before it must be rebased and may hit merge
conflicts.

:func:`plan_merge_order` returns a :class:`MergePlan` that respects every
dependency and greedily minimizes the number of branches needing a rebase:
among the branches whose dependencies have landed it prefers one that does
not overlap anything landed so far, then the one overlapping the fewest
branches still waiting, then the highest ``priority``, then the name.  The
plan depends only on the set of candidates, never on their input order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath


class MergeOrderError(ValueError):
    """Raised for malformed branch candidates or unsatisfiable dependencies."""


@dataclass(frozen=True)
class BranchCandidate:
    """An accepted branch waiting to land.

    ``changed_paths`` and ``depends_on`` are normalized to sorted,
    de-duplicated tuples at construction time; invalid values raise
    :class:`MergeOrderError`.
    """

    name: str
    changed_paths: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise MergeOrderError("branch name must be a non-empty string")
        name = self.name.strip()
        object.__setattr__(self, "name", name)
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise MergeOrderError(f"branch {name!r}: priority must be an int")
        paths = _string_tuple(self.changed_paths, name, "changed_paths")
        object.__setattr__(
            self, "changed_paths", tuple(sorted({normalize_path(p) for p in paths}))
        )
        deps = _string_tuple(self.depends_on, name, "depends_on")
        cleaned = set()
        for dep in deps:
            if not dep.strip():
                raise MergeOrderError(f"branch {name!r}: empty dependency name")
            if dep.strip() == name:
                raise MergeOrderError(f"branch {name!r} depends on itself")
            cleaned.add(dep.strip())
        object.__setattr__(self, "depends_on", tuple(sorted(cleaned)))


@dataclass(frozen=True)
class MergeStep:
    """One branch in the landing sequence.

    ``position`` is 1-based.  ``conflicts_with`` lists earlier-landed branches
    that overlap this one and ``shared_paths`` the overlapping paths of this
    branch; both are empty when the branch lands without a rebase.
    """

    position: int
    branch: str
    conflicts_with: tuple[str, ...]
    shared_paths: tuple[str, ...]

    @property
    def needs_rebase(self) -> bool:
        return bool(self.conflicts_with)

    def describe(self) -> str:
        if not self.needs_rebase:
            return f"{self.position}. {self.branch} (clean)"
        return (
            f"{self.position}. {self.branch} (rebase after "
            f"{', '.join(self.conflicts_with)}: {', '.join(self.shared_paths)})"
        )


@dataclass(frozen=True)
class MergePlan:
    """The full landing sequence produced by :func:`plan_merge_order`."""

    steps: tuple[MergeStep, ...]

    @property
    def order(self) -> tuple[str, ...]:
        return tuple(step.branch for step in self.steps)

    @property
    def rebase_count(self) -> int:
        return sum(1 for step in self.steps if step.needs_rebase)

    def describe(self) -> str:
        lines = [
            f"Merge order for {len(self.steps)} branch(es), "
            f"{self.rebase_count} needing a rebase:"
        ]
        lines.extend(f"  {step.describe()}" for step in self.steps)
        return "\n".join(lines)


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Backslashes become ``/`` and ``.`` and empty components are dropped.
    Raises :class:`MergeOrderError` for non-strings, empty paths, the
    repository root, absolute paths and ``..`` components.
    """
    if not isinstance(path, str):
        raise MergeOrderError(f"path must be a string, got {type(path).__name__}")
    text = path.strip().replace("\\", "/")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise MergeOrderError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts:
        raise MergeOrderError(f"path must name a file or directory: {path!r}")
    if ".." in parts:
        raise MergeOrderError(f"path must not escape the repository: {path!r}")
    return "/".join(parts)


def paths_overlap(a: str, b: str) -> bool:
    """Return whether ``a`` and ``b`` are equal or one contains the other."""
    a, b = normalize_path(a), normalize_path(b)
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def shared_paths(first: BranchCandidate, second: BranchCandidate) -> tuple[str, ...]:
    """Return the sorted paths of ``first`` that overlap a path of ``second``."""
    return tuple(
        path
        for path in first.changed_paths
        if any(paths_overlap(path, other) for other in second.changed_paths)
    )


def plan_merge_order(branches: Iterable[BranchCandidate]) -> MergePlan:
    """Return a dependency-respecting landing order that minimizes rebases.

    Raises :class:`MergeOrderError` for non-:class:`BranchCandidate` items,
    duplicate names, unknown dependencies and dependency cycles.
    """
    by_name: dict[str, BranchCandidate] = {}
    for branch in branches:
        if not isinstance(branch, BranchCandidate):
            raise MergeOrderError(
                f"expected BranchCandidate, got {type(branch).__name__}"
            )
        if branch.name in by_name:
            raise MergeOrderError(f"duplicate branch name: {branch.name!r}")
        by_name[branch.name] = branch

    for branch in by_name.values():
        missing = [dep for dep in branch.depends_on if dep not in by_name]
        if missing:
            raise MergeOrderError(
                f"branch {branch.name!r} depends on unknown branch(es): "
                f"{', '.join(missing)}"
            )

    names = sorted(by_name)
    overlaps: dict[str, set[str]] = {name: set() for name in names}
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            if shared_paths(by_name[first], by_name[second]):
                overlaps[first].add(second)
                overlaps[second].add(first)

    landed: list[str] = []
    landed_set: set[str] = set()
    pending = set(names)
    steps: list[MergeStep] = []
    while pending:
        ready = [
            name
            for name in pending
            if all(dep in landed_set for dep in by_name[name].depends_on)
        ]
        if not ready:
            raise MergeOrderError(
                f"dependency cycle among branches: {', '.join(sorted(pending))}"
            )
        chosen = min(
            ready,
            key=lambda name: (
                bool(overlaps[name] & landed_set),
                len(overlaps[name] & pending),
                -by_name[name].priority,
                name,
            ),
        )
        conflicts = tuple(other for other in landed if other in overlaps[chosen])
        paths = sorted(
            {
                path
                for other in conflicts
                for path in shared_paths(by_name[chosen], by_name[other])
            }
        )
        steps.append(MergeStep(len(steps) + 1, chosen, conflicts, tuple(paths)))
        landed.append(chosen)
        landed_set.add(chosen)
        pending.remove(chosen)
    return MergePlan(tuple(steps))


def _string_tuple(value: object, name: str, field: str) -> tuple[str, ...]:
    if isinstance(value, str):
        raise MergeOrderError(f"branch {name!r}: {field} must be a sequence of strings")
    try:
        items = tuple(value)  # type: ignore[call-overload]
    except TypeError:
        raise MergeOrderError(
            f"branch {name!r}: {field} must be a sequence of strings"
        ) from None
    for item in items:
        if not isinstance(item, str):
            raise MergeOrderError(
                f"branch {name!r}: {field} entries must be strings, "
                f"got {type(item).__name__}"
            )
    return items
