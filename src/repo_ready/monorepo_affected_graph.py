"""Work out which monorepo workspace packages a change affects.

Each :class:`WorkspacePackage` has a unique ``name``, a repository-relative
directory ``path`` and the names of the workspace packages it depends on.

:func:`compute_affected_packages` maps every changed file to the package that
owns it (the package with the deepest ``path`` containing the file; a package
with path ``""`` or ``"."`` owns the repository root) and then adds every
package that transitively depends on an owned package.  Files outside every
package are ignored.

:func:`topological_wave_order` splits the packages into verification waves:
each package appears in the first wave after all of its dependencies, so the
waves can be verified in order with every wave run in parallel.

Both functions validate the graph first: duplicate names, unknown
dependencies and malformed paths raise ``ValueError``, and a dependency cycle
raises :class:`DependencyCycleError` naming the packages on the cycle.  All
results are sorted, so they never depend on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DependencyCycleError",
    "WorkspacePackage",
    "compute_affected_packages",
    "topological_wave_order",
]


class DependencyCycleError(ValueError):
    """Raised when workspace package dependencies form a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("dependency cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class WorkspacePackage:
    """One workspace package: its name, directory and direct dependencies."""

    name: str
    path: str
    dependencies: tuple[str, ...] = ()


def _normalize_path(path: str) -> str:
    """Return ``path`` as a POSIX relative path without ``./`` or trailing ``/``."""
    parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
    return "/".join(parts)


def _validate_package_path(package: WorkspacePackage) -> str:
    raw = package.path.replace("\\", "/")
    normalized = _normalize_path(raw)
    if raw.startswith("/") or ".." in normalized.split("/"):
        raise ValueError(f"package {package.name!r} has invalid path {package.path!r}")
    return normalized


def _build_graph(packages: Iterable[WorkspacePackage]) -> dict[str, WorkspacePackage]:
    """Index packages by name, checking names, paths, dependencies and cycles."""
    by_name: dict[str, WorkspacePackage] = {}
    for package in packages:
        if not package.name:
            raise ValueError("package name must be non-empty")
        if package.name in by_name:
            raise ValueError(f"duplicate package name {package.name!r}")
        _validate_package_path(package)
        by_name[package.name] = package
    for package in by_name.values():
        for dependency in package.dependencies:
            if dependency not in by_name:
                raise ValueError(f"package {package.name!r} depends on unknown package {dependency!r}")
    cycle = _find_cycle(by_name)
    if cycle is not None:
        raise DependencyCycleError(cycle)
    return by_name


def _find_cycle(by_name: Mapping[str, WorkspacePackage]) -> tuple[str, ...] | None:
    """Return the first cycle found as ``(a, b, ..., a)``, or ``None``."""
    done: set[str] = set()
    for root in sorted(by_name):
        if root in done:
            continue
        stack = [root]
        on_stack = {root}
        iterators = [iter(sorted(set(by_name[root].dependencies)))]
        while iterators:
            dependency = next(iterators[-1], None)
            if dependency is None:
                iterators.pop()
                finished = stack.pop()
                on_stack.discard(finished)
                done.add(finished)
            elif dependency in on_stack:
                return tuple(stack[stack.index(dependency) :]) + (dependency,)
            elif dependency not in done:
                stack.append(dependency)
                on_stack.add(dependency)
                iterators.append(iter(sorted(set(by_name[dependency].dependencies))))
    return None


def _owner(file_path: str, owners: list[tuple[str, str]]) -> str | None:
    """Return the name of the deepest package containing ``file_path``."""
    for package_path, name in owners:
        if package_path == "" or file_path == package_path or file_path.startswith(package_path + "/"):
            return name
    return None


def compute_affected_packages(
    packages: Iterable[WorkspacePackage], changed_files: Iterable[str]
) -> tuple[str, ...]:
    """Return the sorted names of packages changed directly or via dependencies."""
    by_name = _build_graph(packages)
    owners = sorted(
        ((_validate_package_path(package), name) for name, package in by_name.items()),
        key=lambda entry: (-len(entry[0]), entry[0], entry[1]),
    )
    dependents: dict[str, set[str]] = {name: set() for name in by_name}
    for name, package in by_name.items():
        for dependency in package.dependencies:
            dependents[dependency].add(name)

    pending = []
    for changed in changed_files:
        owner = _owner(_normalize_path(changed), owners)
        if owner is not None:
            pending.append(owner)
    affected: set[str] = set()
    while pending:
        name = pending.pop()
        if name not in affected:
            affected.add(name)
            pending.extend(dependents[name])
    return tuple(sorted(affected))


def topological_wave_order(packages: Iterable[WorkspacePackage]) -> tuple[tuple[str, ...], ...]:
    """Return waves of package names; each package follows all its dependencies."""
    by_name = _build_graph(packages)
    wave_of: dict[str, int] = {}
    remaining = sorted(by_name)
    while remaining:
        unplaced = []
        for name in remaining:
            dependencies = by_name[name].dependencies
            if all(dependency in wave_of for dependency in dependencies):
                wave_of[name] = 1 + max((wave_of[d] for d in dependencies), default=-1)
            else:
                unplaced.append(name)
        remaining = unplaced
    waves: list[list[str]] = [[] for _ in range(max(wave_of.values(), default=-1) + 1)]
    for name in sorted(wave_of):
        waves[wave_of[name]].append(name)
    return tuple(tuple(wave) for wave in waves)
