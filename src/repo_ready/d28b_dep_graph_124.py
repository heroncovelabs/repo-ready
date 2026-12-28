"""Topological ordering and build layers for package dependency maps.

A dependency map is a mapping from a package name to the names of the
packages it depends on, e.g. ``{"app": ["lib"], "lib": []}``.  Dependencies
that are not keys of the map are treated as leaf packages with no
dependencies of their own.

``build_layers`` groups packages into layers: layer 0 holds packages without
dependencies and every later layer holds packages whose dependencies all sit
in earlier layers, so each layer can be built in parallel.  ``find_cycles``
reports dependency cycles (strongly connected components with more than one
package, or a package depending on itself).  All results are sorted by name,
so the output depends only on the graph, never on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

DependencyMap = Mapping[str, Iterable[str]]


class DependencyGraphError(ValueError):
    """Raised when a dependency map is malformed."""


class DependencyCycleError(DependencyGraphError):
    """Raised when a dependency map contains at least one cycle."""

    def __init__(self, cycles: tuple[tuple[str, ...], ...]) -> None:
        self.cycles = cycles
        listed = "; ".join(", ".join(cycle) for cycle in cycles)
        super().__init__(f"dependency cycles detected: {listed}")


@dataclass(frozen=True)
class BuildPlan:
    """A deterministic build order and the parallel layers it is made of."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """Every package, dependencies before dependents."""
        return tuple(name for layer in self.layers for name in layer)


def normalize_dependencies(dependencies: DependencyMap) -> dict[str, frozenset[str]]:
    """Validate ``dependencies`` and return a complete adjacency map.

    Every package, including dependencies that are not keys, appears as a key
    of the result.  Raises ``DependencyGraphError`` when the map is not a
    mapping, a dependency list is a string or not iterable, or a package name
    is not a non-blank string without surrounding whitespace.
    """
    if not isinstance(dependencies, Mapping):
        raise DependencyGraphError(f"dependencies must be a mapping, got {type(dependencies).__name__}")
    graph: dict[str, frozenset[str]] = {}
    for package, requirements in dependencies.items():
        _check_name(package, "package name")
        if isinstance(requirements, (str, bytes)) or not isinstance(requirements, Iterable):
            raise DependencyGraphError(
                f"dependencies of {package!r} must be an iterable of names, got {type(requirements).__name__}"
            )
        names = tuple(requirements)
        for name in names:
            _check_name(name, f"dependency of {package!r}")
        graph[package] = frozenset(names)
    for requirements in tuple(graph.values()):
        for name in requirements:
            graph.setdefault(name, frozenset())
    return graph


def find_cycles(dependencies: DependencyMap) -> tuple[tuple[str, ...], ...]:
    """Return every dependency cycle as a sorted tuple of package names.

    Cycles are ordered by their first member; an acyclic map yields ``()``.
    """
    graph = normalize_dependencies(dependencies)
    cycles = [
        tuple(sorted(component))
        for component in _strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    ]
    return tuple(sorted(cycles))


def build_layers(dependencies: DependencyMap) -> tuple[tuple[str, ...], ...]:
    """Group packages into build layers, each sorted by name.

    Raises ``DependencyCycleError`` (listing every cycle) when no complete
    layering exists.
    """
    graph = normalize_dependencies(dependencies)
    remaining = {package: set(requirements) for package, requirements in graph.items()}
    layers: list[tuple[str, ...]] = []
    while remaining:
        ready = tuple(sorted(package for package, requirements in remaining.items() if not requirements))
        if not ready:
            raise DependencyCycleError(find_cycles(graph))
        layers.append(ready)
        for package in ready:
            del remaining[package]
        for requirements in remaining.values():
            requirements.difference_update(ready)
    return tuple(layers)


def topological_sort(dependencies: DependencyMap) -> tuple[str, ...]:
    """Return every package with dependencies ordered before dependents."""
    return plan_build(dependencies).order


def plan_build(dependencies: DependencyMap) -> BuildPlan:
    """Return the ``BuildPlan`` for ``dependencies``."""
    return BuildPlan(layers=build_layers(dependencies))


def _check_name(name: object, what: str) -> None:
    if not isinstance(name, str):
        raise DependencyGraphError(f"{what} must be a string, got {type(name).__name__}")
    if not name or name != name.strip():
        raise DependencyGraphError(f"{what} must be non-blank without surrounding whitespace: {name!r}")


def _strongly_connected_components(graph: Mapping[str, frozenset[str]]) -> list[list[str]]:
    """Iterative Tarjan's algorithm over ``graph`` visited in name order."""
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    for root in sorted(graph):
        if root in index:
            continue
        work = [(root, iter(sorted(graph[root])))]
        index[root] = lowlink[root] = len(index)
        stack.append(root)
        on_stack.add(root)
        while work:
            node, successors = work[-1]
            for successor in successors:
                if successor not in index:
                    index[successor] = lowlink[successor] = len(index)
                    stack.append(successor)
                    on_stack.add(successor)
                    work.append((successor, iter(sorted(graph[successor]))))
                    break
                if successor in on_stack:
                    lowlink[node] = min(lowlink[node], index[successor])
            else:
                work.pop()
                if work:
                    parent = work[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])
                if lowlink[node] == index[node]:
                    component: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        component.append(member)
                        if member == node:
                            break
                    components.append(component)
    return components
