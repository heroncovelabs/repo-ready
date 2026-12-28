"""Deterministic topological ordering for package dependency maps (variant d28b-004).

A dependency map is a ``Mapping`` from a package name to the names it depends
on.  Packages that appear only as dependencies are treated as leaves with no
dependencies of their own.  ``build_layers`` groups packages into build layers:
layer 0 holds packages with no dependencies and every later layer holds
packages whose dependencies all sit in earlier layers.  Names within a layer
are sorted, so results depend only on the graph, never on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BuildPlan",
    "DependencyCycleError",
    "build_layers",
    "find_cycle",
    "normalize_dependencies",
    "plan_build",
    "topological_sort",
]


class DependencyCycleError(ValueError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` lists the members in dependency order, rotated so the smallest
    name comes first; each member depends on the next and the last depends on
    the first.  A self-dependency is a one-element cycle.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        path = " -> ".join((*cycle, cycle[0]))
        super().__init__(f"dependency cycle: {path}")


@dataclass(frozen=True)
class BuildPlan:
    """Build layers for a dependency map and their flattened build order."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """All packages in build order: layer by layer, sorted within a layer."""
        return tuple(name for layer in self.layers for name in layer)

    def layer_of(self, name: str) -> int:
        """Return the index of the layer containing ``name``."""
        for index, layer in enumerate(self.layers):
            if name in layer:
                return index
        raise KeyError(name)


def normalize_dependencies(dependencies: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """Validate ``dependencies`` and return a complete, sorted adjacency map.

    Every node, including dependency-only leaves, becomes a key; values are
    sorted tuples with duplicates removed.  Raises ``TypeError`` when the map,
    a dependency collection or a name has the wrong type, and ``ValueError``
    for a blank name or one with surrounding whitespace.
    """
    if not isinstance(dependencies, Mapping):
        raise TypeError("dependencies must be a mapping of package name to dependency names")
    graph: dict[str, set[str]] = {}
    for package, requires in dependencies.items():
        _check_name(package, "package name")
        if isinstance(requires, (str, bytes)) or not isinstance(requires, Iterable):
            raise TypeError(f"dependencies of {package!r} must be an iterable of names, not a string")
        names = set()
        for dependency in requires:
            _check_name(dependency, f"dependency of {package!r}")
            names.add(dependency)
        graph.setdefault(package, set()).update(names)
        for dependency in names:
            graph.setdefault(dependency, set())
    return {name: tuple(sorted(graph[name])) for name in sorted(graph)}


def find_cycle(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...] | None:
    """Return one dependency cycle in ``dependencies``, or ``None`` if acyclic.

    The search visits packages and dependencies in sorted order, so the same
    graph always yields the same cycle, in the form described on
    ``DependencyCycleError``.
    """
    graph = normalize_dependencies(dependencies)
    done: set[str] = set()
    for root in graph:
        if root in done:
            continue
        path = [root]
        on_path = {root}
        pending = [iter(graph[root])]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                pending.pop()
                done.add(path[-1])
                on_path.discard(path.pop())
            elif child in on_path:
                return _rotate(tuple(path[path.index(child):]))
            elif child not in done:
                path.append(child)
                on_path.add(child)
                pending.append(iter(graph[child]))
    return None


def build_layers(dependencies: Mapping[str, Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    """Group packages into build layers, each sorted by name.

    Returns ``()`` for an empty map.  Raises ``DependencyCycleError`` when the
    graph is cyclic, plus the validation errors of ``normalize_dependencies``.
    """
    graph = normalize_dependencies(dependencies)
    remaining = {name: set(requires) for name, requires in graph.items()}
    layers: list[tuple[str, ...]] = []
    while remaining:
        ready = tuple(sorted(name for name, requires in remaining.items() if not requires))
        if not ready:
            raise DependencyCycleError(find_cycle(graph))
        layers.append(ready)
        for name in ready:
            del remaining[name]
        for requires in remaining.values():
            requires.difference_update(ready)
    return tuple(layers)


def topological_sort(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return every package after all of its dependencies, deterministically."""
    return plan_build(dependencies).order


def plan_build(dependencies: Mapping[str, Iterable[str]]) -> BuildPlan:
    """Return the ``BuildPlan`` for ``dependencies``."""
    return BuildPlan(layers=build_layers(dependencies))


def _check_name(name: object, role: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"{role} must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{role} must not be blank")
    if name != name.strip():
        raise ValueError(f"{role} must not have surrounding whitespace: {name!r}")


def _rotate(cycle: tuple[str, ...]) -> tuple[str, ...]:
    start = cycle.index(min(cycle))
    return cycle[start:] + cycle[:start]
