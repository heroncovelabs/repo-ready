"""Deterministic topological sorting of package dependency maps.

A dependency map is a ``Mapping`` from a package name to the collection of
package names it depends on.  Dependencies that are not keys of the map are
treated as leaf packages with no dependencies of their own.

``plan_build`` groups packages into build layers: every package in a layer
depends only on packages in earlier layers, so each layer can be built in
parallel.  Packages within a layer are sorted by name, so the result depends
only on the graph, never on input order.  Cycles (including a package that
depends on itself) raise ``DependencyCycleError``; ``find_cycle`` reports one
without raising.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

DependencyMap = Mapping[str, Collection[str]]

__all__ = [
    "BuildPlan",
    "DependencyCycleError",
    "DependencyMap",
    "build_layers",
    "find_cycle",
    "plan_build",
    "topological_order",
]


class DependencyCycleError(ValueError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` lists the cycle's members in dependency order (each member
    depends on the next, the last on the first), starting with the
    alphabetically smallest member.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__(f"dependency cycle: {' -> '.join(cycle + cycle[:1])}")


@dataclass(frozen=True)
class BuildPlan:
    """Build layers in dependency order; each layer is sorted by name."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """All packages in a valid build order (layers concatenated)."""
        return tuple(name for layer in self.layers for name in layer)


def plan_build(dependencies: DependencyMap) -> BuildPlan:
    """Return the deterministic ``BuildPlan`` for ``dependencies``.

    Raises ``TypeError`` for a malformed map or non-string names,
    ``ValueError`` for blank names or names with surrounding whitespace and
    ``DependencyCycleError`` if the graph contains a cycle.
    """
    graph = _normalize(dependencies)
    layers, remaining = _peel_layers(graph)
    if remaining:
        raise DependencyCycleError(_extract_cycle(graph, remaining))
    return BuildPlan(layers)


def build_layers(dependencies: DependencyMap) -> tuple[tuple[str, ...], ...]:
    """Return the build layers of ``dependencies``; see ``plan_build``."""
    return plan_build(dependencies).layers


def topological_order(dependencies: DependencyMap) -> tuple[str, ...]:
    """Return every package in a deterministic dependencies-first order."""
    return plan_build(dependencies).order


def find_cycle(dependencies: DependencyMap) -> tuple[str, ...] | None:
    """Return one dependency cycle in ``dependencies``, or ``None`` if acyclic.

    The cycle has the same shape as ``DependencyCycleError.cycle``.  Input
    validation is the same as for ``plan_build``.
    """
    graph = _normalize(dependencies)
    _, remaining = _peel_layers(graph)
    return _extract_cycle(graph, remaining) if remaining else None


def _normalize(dependencies: DependencyMap) -> dict[str, frozenset[str]]:
    """Validate ``dependencies`` and return a graph including leaf packages."""
    if not isinstance(dependencies, Mapping):
        raise TypeError(f"dependencies must be a mapping, not {type(dependencies).__name__}")
    graph: dict[str, frozenset[str]] = {}
    for package, deps in dependencies.items():
        _check_name(package, "package name")
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Collection):
            raise TypeError(f"dependencies of {package!r} must be a collection of names")
        for dep in deps:
            _check_name(dep, f"dependency of {package!r}")
        graph[package] = frozenset(deps)
    for deps in list(graph.values()):
        for dep in deps:
            graph.setdefault(dep, frozenset())
    return graph


def _check_name(name: object, where: str) -> None:
    """Reject non-string, blank or whitespace-padded package names."""
    if not isinstance(name, str):
        raise TypeError(f"{where} must be str, not {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{where} must not be blank")
    if name != name.strip():
        raise ValueError(f"{where} must not have surrounding whitespace: {name!r}")


def _peel_layers(graph: Mapping[str, frozenset[str]]) -> tuple[tuple[tuple[str, ...], ...], set[str]]:
    """Run Kahn's algorithm layer by layer.

    Returns the layers found and the set of packages left over, which is
    non-empty exactly when the graph has a cycle.
    """
    pending = {name: len(deps) for name, deps in graph.items()}
    dependents: dict[str, list[str]] = {name: [] for name in graph}
    for name, deps in graph.items():
        for dep in deps:
            dependents[dep].append(name)

    layers: list[tuple[str, ...]] = []
    ready = sorted(name for name, count in pending.items() if count == 0)
    while ready:
        layers.append(tuple(ready))
        next_ready: list[str] = []
        for name in ready:
            del pending[name]
            for dependent in dependents[name]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    next_ready.append(dependent)
        ready = sorted(next_ready)
    return tuple(layers), set(pending)


def _extract_cycle(graph: Mapping[str, frozenset[str]], remaining: set[str]) -> tuple[str, ...]:
    """Return a deterministic cycle among the ``remaining`` packages.

    Every leftover package still depends on another leftover package, so
    walking smallest-named leftover dependencies from the smallest leftover
    package must revisit a package; the revisited stretch is the cycle.
    """
    path: list[str] = []
    seen: dict[str, int] = {}
    node = min(remaining)
    while node not in seen:
        seen[node] = len(path)
        path.append(node)
        node = min(dep for dep in graph[node] if dep in remaining)
    cycle = path[seen[node] :]
    start = cycle.index(min(cycle))
    return tuple(cycle[start:] + cycle[:start])
