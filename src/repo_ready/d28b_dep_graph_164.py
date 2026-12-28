"""Topological sorting and build layering for package dependency maps.

A dependency map is a mapping from package name to the names of the packages
it depends on, for example ``{"app": ["lib", "utils"], "lib": ["utils"]}``.
Dependencies that are not keys of the map are treated as packages with no
dependencies of their own.

``plan_build`` groups packages into build layers: every package's
dependencies live in strictly earlier layers, so the packages of one layer
can be built in parallel.  Layers and the members of each layer are sorted
by name, so results depend only on the graph, never on input order.  Cycles
(including self-dependencies) are reported by ``find_cycles`` and make
``plan_build`` raise ``DependencyCycleError``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

DependencyMap = Mapping[str, Iterable[str]]


class DependencyCycleError(ValueError):
    """Raised when a dependency map cannot be ordered because of cycles."""

    def __init__(self, cycles: tuple[tuple[str, ...], ...]) -> None:
        self.cycles = cycles
        listed = "; ".join(", ".join(cycle) for cycle in cycles)
        super().__init__(f"dependency cycle detected: {listed}")


@dataclass(frozen=True)
class BuildPlan:
    """Build layers and the flattened topological order they imply."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """Return every package, dependencies first, layer by layer."""
        return tuple(name for layer in self.layers for name in layer)

    def layer_of(self, package: str) -> int:
        """Return the zero-based layer index of ``package``.

        Raises ``KeyError`` when ``package`` is not part of the plan.
        """
        for index, layer in enumerate(self.layers):
            if package in layer:
                return index
        raise KeyError(package)


def normalize_dependencies(dependencies: DependencyMap) -> dict[str, frozenset[str]]:
    """Validate ``dependencies`` and return a complete, de-duplicated graph.

    Every package mentioned anywhere becomes a key; packages only seen as
    dependencies map to an empty set.  Names must be non-empty strings
    without surrounding whitespace.  Each value must be an iterable of names
    (a bare string is rejected, since it would be read character by
    character).

    Raises ``TypeError`` for malformed containers or non-string names and
    ``ValueError`` for blank or whitespace-padded names.
    """
    if not isinstance(dependencies, Mapping):
        raise TypeError(f"dependencies must be a mapping, not {type(dependencies).__name__}")
    graph: dict[str, frozenset[str]] = {}
    for package, requirements in dependencies.items():
        _check_name(package, "package name")
        if isinstance(requirements, (str, bytes)) or not isinstance(requirements, Iterable):
            raise TypeError(f"dependencies of {package!r} must be an iterable of names")
        names = frozenset(_check_name(name, f"dependency of {package!r}") for name in requirements)
        graph[package] = names
    for names in list(graph.values()):
        for name in names:
            graph.setdefault(name, frozenset())
    return graph


def find_cycles(dependencies: DependencyMap) -> tuple[tuple[str, ...], ...]:
    """Return the dependency cycles of ``dependencies``, sorted.

    A cycle is a strongly connected component with more than one package, or
    a package that depends on itself.  Each cycle lists its members sorted by
    name; cycles are ordered by their member tuples.  An acyclic map yields
    ``()``.  Validation is the same as for ``normalize_dependencies``.
    """
    return _find_cycles(normalize_dependencies(dependencies))


def plan_build(dependencies: DependencyMap) -> BuildPlan:
    """Group the packages of ``dependencies`` into deterministic build layers.

    Layer 0 holds packages without dependencies; each later layer holds the
    packages whose dependencies are all in earlier layers.  An empty map
    yields an empty plan.

    Raises ``DependencyCycleError`` when the graph has a cycle, plus the
    validation errors of ``normalize_dependencies``.
    """
    graph = normalize_dependencies(dependencies)
    remaining = {package: set(names) for package, names in graph.items()}
    dependents: dict[str, set[str]] = {package: set() for package in graph}
    for package, names in graph.items():
        for name in names:
            dependents[name].add(package)

    layers: list[tuple[str, ...]] = []
    ready = sorted(package for package, names in remaining.items() if not names)
    while ready:
        layers.append(tuple(ready))
        unlocked: set[str] = set()
        for package in ready:
            del remaining[package]
            for dependent in dependents[package]:
                remaining[dependent].discard(package)
                if not remaining[dependent]:
                    unlocked.add(dependent)
        ready = sorted(unlocked)

    if remaining:
        raise DependencyCycleError(_find_cycles(graph))
    return BuildPlan(layers=tuple(layers))


def topological_order(dependencies: DependencyMap) -> tuple[str, ...]:
    """Return all packages ordered so each comes after its dependencies.

    Equivalent to ``plan_build(dependencies).order``.
    """
    return plan_build(dependencies).order


def _check_name(name: object, where: str) -> str:
    """Return ``name`` if it is a non-blank string without surrounding whitespace."""
    if not isinstance(name, str):
        raise TypeError(f"{where} must be str, not {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{where} must not be blank")
    if name != name.strip():
        raise ValueError(f"{where} must not have surrounding whitespace: {name!r}")
    return name


def _find_cycles(graph: Mapping[str, frozenset[str]]) -> tuple[tuple[str, ...], ...]:
    """Return cycles of a normalized ``graph`` using an iterative Tarjan SCC pass."""
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[tuple[str, ...]] = []

    for root in sorted(graph):
        if root in index_of:
            continue
        work: list[tuple[str, list[str]]] = []

        def visit(node: str) -> None:
            index_of[node] = lowlink[node] = len(index_of)
            stack.append(node)
            on_stack.add(node)
            work.append((node, sorted(graph[node], reverse=True)))

        visit(root)
        while work:
            node, pending = work[-1]
            if pending:
                child = pending.pop()
                if child not in index_of:
                    visit(child)
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index_of[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in graph[node]:
                    cycles.append(tuple(sorted(component)))
    return tuple(sorted(cycles))
