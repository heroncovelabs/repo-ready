"""Deterministic topological sorting for package dependency maps (variant d28b-064).

A dependency map is a ``Mapping`` from a package name to the collection of
package names it depends on.  Dependencies that are not themselves keys are
treated as leaf packages with no dependencies of their own.

``build_layers`` groups packages into build layers: every package in a layer
depends only on packages in earlier layers, and each layer is sorted by name.
``topological_order`` flattens those layers into one build order, and
``plan_build`` returns both as a ``BuildPlan``.  ``find_cycle`` reports the
first dependency cycle found by a name-ordered depth-first search; the other
functions raise ``DependencyCycleError`` carrying that cycle.  Results depend
only on the graph, never on mapping or collection iteration order.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

_DEPENDENCY_COLLECTIONS = (list, tuple, set, frozenset)


class DependencyCycleError(ValueError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` lists the packages along the cycle with the first package
    repeated at the end, e.g. ``("a", "b", "a")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("dependency cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True)
class BuildPlan:
    """A build order and the build layers it was flattened from."""

    order: tuple[str, ...]
    layers: tuple[tuple[str, ...], ...]


def normalize_dependencies(dependencies: Mapping[str, object]) -> dict[str, frozenset[str]]:
    """Validate ``dependencies`` and return a map covering every package.

    Each key must be a non-blank string and each value a ``list``, ``tuple``,
    ``set`` or ``frozenset`` of non-blank strings; duplicates are collapsed.
    Packages that only appear as dependencies are added with no dependencies.

    Raises ``TypeError`` for a non-mapping input, a non-string name or an
    unsupported dependency collection, and ``ValueError`` for a blank name.
    """
    if not isinstance(dependencies, Mapping):
        raise TypeError("dependencies must be a mapping of package names to dependency collections")
    graph: dict[str, frozenset[str]] = {}
    for package, requires in dependencies.items():
        _check_name(package, "package name")
        if not isinstance(requires, _DEPENDENCY_COLLECTIONS):
            raise TypeError(
                f"dependencies of {package!r} must be a list, tuple, set or frozenset, "
                f"got {type(requires).__name__}"
            )
        for dependency in requires:
            _check_name(dependency, f"dependency of {package!r}")
        graph[package] = frozenset(requires)
    for requires in list(graph.values()):
        for dependency in requires:
            graph.setdefault(dependency, frozenset())
    return graph


def find_cycle(dependencies: Mapping[str, object]) -> tuple[str, ...] | None:
    """Return the first dependency cycle in ``dependencies``, or ``None``.

    Packages and their dependencies are visited in name order, so the same
    graph always yields the same cycle.  The cycle starts and ends with the
    same package; a self-dependency yields ``(name, name)``.
    """
    graph = normalize_dependencies(dependencies)
    return _find_cycle(graph)


def build_layers(dependencies: Mapping[str, object]) -> tuple[tuple[str, ...], ...]:
    """Group packages into name-sorted layers that can be built in sequence.

    Layer 0 holds packages without dependencies; each later layer holds the
    packages whose dependencies all sit in earlier layers.  An empty map
    yields ``()``.  Raises ``DependencyCycleError`` if the graph has a cycle.
    """
    graph = normalize_dependencies(dependencies)
    cycle = _find_cycle(graph)
    if cycle is not None:
        raise DependencyCycleError(cycle)
    remaining = {package: set(requires) for package, requires in graph.items()}
    dependents: dict[str, list[str]] = {package: [] for package in graph}
    for package, requires in graph.items():
        for dependency in requires:
            dependents[dependency].append(package)
    layers: list[tuple[str, ...]] = []
    ready = sorted(package for package, requires in remaining.items() if not requires)
    while ready:
        layers.append(tuple(ready))
        unlocked: list[str] = []
        for package in ready:
            for dependent in dependents[package]:
                remaining[dependent].discard(package)
                if not remaining[dependent]:
                    unlocked.append(dependent)
        ready = sorted(unlocked)
    return tuple(layers)


def topological_order(dependencies: Mapping[str, object]) -> tuple[str, ...]:
    """Return a build order in which every package follows its dependencies.

    The order is the concatenation of ``build_layers``.  Raises
    ``DependencyCycleError`` if the graph has a cycle.
    """
    return plan_build(dependencies).order


def plan_build(dependencies: Mapping[str, object]) -> BuildPlan:
    """Return the ``BuildPlan`` (order and layers) for ``dependencies``."""
    layers = build_layers(dependencies)
    order = tuple(package for layer in layers for package in layer)
    return BuildPlan(order=order, layers=layers)


def _check_name(name: object, what: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{what} must not be blank")


def _find_cycle(graph: Mapping[str, frozenset[str]]) -> tuple[str, ...] | None:
    """Iterative depth-first search over a normalized graph, in name order."""
    done: set[str] = set()
    for root in sorted(graph):
        if root in done:
            continue
        path = [root]
        on_path = {root}
        stack = [iter(sorted(graph[root]))]
        while stack:
            dependency = next(stack[-1], None)
            if dependency is None:
                stack.pop()
                finished = path.pop()
                on_path.discard(finished)
                done.add(finished)
            elif dependency in on_path:
                start = path.index(dependency)
                return (*path[start:], dependency)
            elif dependency not in done:
                path.append(dependency)
                on_path.add(dependency)
                stack.append(iter(sorted(graph[dependency])))
    return None
