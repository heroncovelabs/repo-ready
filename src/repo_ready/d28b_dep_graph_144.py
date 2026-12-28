"""Deterministic topological sorting of package dependency maps (variant d28b-144).

A dependency map is a mapping from a package name to the names it depends on,
for example ``{"app": ["lib", "util"], "lib": ["util"]}``.  Dependencies that
never appear as keys are treated as leaf packages with no dependencies.

``build_layers`` groups packages into build layers: every package in a layer
depends only on packages in earlier layers, so each layer can be built in
parallel.  Layers and the names inside them are sorted, so the output depends
only on the graph, never on input order.  ``find_cycle`` reports a dependency
cycle, and every sorting function raises ``DependencyCycleError`` instead of
returning a partial order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

DependencyMap = Mapping[str, Iterable[str]]


class DependencyGraphError(ValueError):
    """Raised when a dependency map has an invalid package name or a cycle."""


class DependencyCycleError(DependencyGraphError):
    """Raised when a dependency map cannot be ordered because of a cycle.

    ``cycle`` lists the packages along the cycle and repeats the first one at
    the end, e.g. ``("a", "b", "a")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("dependency cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True)
class BuildPlan:
    """A complete build order and the parallel layers it is derived from."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """Every package, dependencies first, flattened layer by layer."""
        return tuple(name for layer in self.layers for name in layer)

    @property
    def depth(self) -> int:
        """The number of sequential build layers."""
        return len(self.layers)


def normalize_dependencies(dependencies: DependencyMap) -> dict[str, frozenset[str]]:
    """Validate ``dependencies`` and return a complete adjacency map.

    The result has one entry per package, including implicit leaf packages,
    and duplicate dependencies are collapsed.  Raises ``TypeError`` when the
    map, a dependency collection or a name has the wrong type, and
    ``DependencyGraphError`` for an empty name or one with surrounding
    whitespace.
    """
    if not isinstance(dependencies, Mapping):
        raise TypeError("dependencies must be a mapping of package name to dependency names")
    graph: dict[str, frozenset[str]] = {}
    for package, requires in dependencies.items():
        _check_name(package, "package name")
        if isinstance(requires, (str, bytes)) or not isinstance(requires, Iterable):
            raise TypeError(f"dependencies of {package!r} must be an iterable of names, not a string")
        names = tuple(requires)
        for name in names:
            _check_name(name, f"dependency of {package!r}")
        graph[package] = frozenset(names)
    for names in list(graph.values()):
        for name in names:
            graph.setdefault(name, frozenset())
    return graph


def find_cycle(dependencies: DependencyMap) -> tuple[str, ...] | None:
    """Return one dependency cycle in ``dependencies``, or ``None`` if acyclic.

    The search visits packages and dependencies in sorted order, so the same
    graph always yields the same cycle.  The cycle starts and ends with the
    same package, e.g. ``("a", "b", "a")``; a self-dependency is ``("a", "a")``.
    """
    graph = normalize_dependencies(dependencies)
    done: set[str] = set()
    for root in sorted(graph):
        if root in done:
            continue
        path = [root]
        on_path = {root}
        stack = [iter(sorted(graph[root]))]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                stack.pop()
                done.add(path[-1])
                on_path.discard(path.pop())
            elif child in on_path:
                return tuple(path[path.index(child) :]) + (child,)
            elif child not in done:
                path.append(child)
                on_path.add(child)
                stack.append(iter(sorted(graph[child])))
    return None


def build_layers(dependencies: DependencyMap) -> tuple[tuple[str, ...], ...]:
    """Group packages into sorted build layers, dependencies first.

    Layer 0 holds packages without dependencies; each later layer holds the
    packages whose dependencies are all in earlier layers.  An empty map
    yields ``()``.  Raises ``DependencyCycleError`` if the graph has a cycle.
    """
    graph = normalize_dependencies(dependencies)
    remaining = {package: set(requires) for package, requires in graph.items()}
    dependents: dict[str, list[str]] = {package: [] for package in graph}
    for package, requires in graph.items():
        for name in requires:
            dependents[name].append(package)

    layers: list[tuple[str, ...]] = []
    ready = sorted(package for package, requires in remaining.items() if not requires)
    while ready:
        layers.append(tuple(ready))
        next_ready: list[str] = []
        for name in ready:
            for package in dependents[name]:
                remaining[package].discard(name)
                if not remaining[package]:
                    next_ready.append(package)
        ready = sorted(next_ready)

    if sum(len(layer) for layer in layers) != len(graph):
        cycle = find_cycle(graph)
        assert cycle is not None
        raise DependencyCycleError(cycle)
    return tuple(layers)


def topological_order(dependencies: DependencyMap) -> tuple[str, ...]:
    """Return every package in a deterministic order, dependencies first."""
    return plan_build(dependencies).order


def plan_build(dependencies: DependencyMap) -> BuildPlan:
    """Return the ``BuildPlan`` for ``dependencies``."""
    return BuildPlan(layers=build_layers(dependencies))


def _check_name(name: object, what: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a string, not {type(name).__name__}")
    if not name or name != name.strip():
        raise DependencyGraphError(f"{what} must be non-empty without surrounding whitespace")
