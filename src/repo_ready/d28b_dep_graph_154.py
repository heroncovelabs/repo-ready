"""Deterministic topological sorting of package dependency maps (variant d28b-154).

A dependency map is a ``Mapping`` from a package name to the names of the
packages it depends on.  Dependencies that are not themselves keys are treated
as leaf packages with no dependencies of their own.

``plan_build`` groups packages into build layers: every package in a layer
depends only on packages in earlier layers, so each layer can be built in
parallel.  Packages inside a layer are sorted by name, so the result depends
only on the graph, never on mapping or iteration order.  Cycles (including
self-dependencies) are reported via ``find_cycle`` or raised as
``DependencyCycleError``.  Only the standard library is used.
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
    "topological_order",
]


class DependencyCycleError(ValueError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` lists the packages on the cycle in dependency order, starting
    with the smallest name; the last package depends on the first.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("dependency cycle: " + " -> ".join(cycle + cycle[:1]))


@dataclass(frozen=True)
class BuildPlan:
    """Build layers and the flattened build order derived from them."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        return tuple(name for layer in self.layers for name in layer)


def _check_name(name: object, where: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{where} must be a str, got {type(name).__name__}")
    if not name or name != name.strip():
        raise ValueError(f"{where} must be non-empty without surrounding whitespace")
    return name


def normalize_dependencies(dependencies: Mapping[str, Iterable[str]]) -> dict[str, frozenset[str]]:
    """Validate ``dependencies`` and return a complete adjacency map.

    The result has one entry per package (keys and undeclared dependencies),
    with duplicate dependencies collapsed.  Raises ``TypeError`` for a
    non-mapping, a non-iterable or string dependency list, or a non-string
    name, and ``ValueError`` for an empty or whitespace-padded name.
    """
    if not isinstance(dependencies, Mapping):
        raise TypeError(f"dependencies must be a mapping, got {type(dependencies).__name__}")
    graph: dict[str, frozenset[str]] = {}
    for package, requires in dependencies.items():
        _check_name(package, "package name")
        if isinstance(requires, (str, bytes)) or not isinstance(requires, Iterable):
            raise TypeError(
                f"dependencies of {package!r} must be an iterable of str, "
                f"got {type(requires).__name__}"
            )
        graph[package] = frozenset(
            _check_name(dep, f"dependency of {package!r}") for dep in requires
        )
    for requires in list(graph.values()):
        for dep in requires:
            graph.setdefault(dep, frozenset())
    return graph


def _find_cycle(graph: Mapping[str, frozenset[str]]) -> tuple[str, ...] | None:
    # Iterative DFS in sorted order; 0 = unvisited, 1 = on stack, 2 = done.
    state = dict.fromkeys(graph, 0)
    for root in sorted(graph):
        if state[root]:
            continue
        path = [root]
        stack = [iter(sorted(graph[root]))]
        state[root] = 1
        while stack:
            node = next(stack[-1], None)
            if node is None:
                state[path.pop()] = 2
                stack.pop()
            elif state[node] == 1:
                cycle = path[path.index(node):]
                start = cycle.index(min(cycle))
                return tuple(cycle[start:] + cycle[:start])
            elif state[node] == 0:
                state[node] = 1
                path.append(node)
                stack.append(iter(sorted(graph[node])))
    return None


def find_cycle(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...] | None:
    """Return one dependency cycle, or ``None`` if the graph is acyclic.

    The cycle is found deterministically and rotated to start with its
    smallest name; see ``DependencyCycleError.cycle`` for its format.
    """
    return _find_cycle(normalize_dependencies(dependencies))


def plan_build(dependencies: Mapping[str, Iterable[str]]) -> BuildPlan:
    """Return the deterministic build layers for ``dependencies``.

    Layer 0 holds packages with no dependencies; each later layer holds the
    packages whose dependencies are all in earlier layers.  An empty map
    yields an empty plan.  Raises ``DependencyCycleError`` on a cycle.
    """
    graph = normalize_dependencies(dependencies)
    cycle = _find_cycle(graph)
    if cycle is not None:
        raise DependencyCycleError(cycle)

    dependents: dict[str, list[str]] = {name: [] for name in graph}
    remaining = {name: len(requires) for name, requires in graph.items()}
    for name, requires in graph.items():
        for dep in requires:
            dependents[dep].append(name)

    layers: list[tuple[str, ...]] = []
    ready = sorted(name for name, count in remaining.items() if count == 0)
    while ready:
        layers.append(tuple(ready))
        unlocked = []
        for name in ready:
            for dependent in dependents[name]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    unlocked.append(dependent)
        ready = sorted(unlocked)
    return BuildPlan(tuple(layers))


def build_layers(dependencies: Mapping[str, Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    """Return ``plan_build(dependencies).layers``."""
    return plan_build(dependencies).layers


def topological_order(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return every package after all of its dependencies, layer by layer."""
    return plan_build(dependencies).order
