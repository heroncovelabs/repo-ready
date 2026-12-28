"""Deterministic topological sorting and build layering for dependency maps.

A dependency map is a mapping from a package name to the names of the
packages it depends on, for example ``{"app": ["lib"], "lib": []}``.
Dependencies that never appear as keys are treated as leaf packages with no
dependencies of their own.  ``plan_build`` groups packages into build layers:
layer 0 holds packages without dependencies and every later layer holds
packages whose dependencies all live in earlier layers.  Names inside a layer
are sorted, so results depend only on the graph, never on input order.
Cycles (including self-dependencies) raise ``DependencyCycleError``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


class DependencyCycleError(ValueError):
    """Raised when the dependency map contains a cycle.

    ``cycle`` lists the cycle members in dependency order, starting with the
    lexicographically smallest member; its last member depends on its first.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        path = " -> ".join((*cycle, cycle[0]))
        super().__init__(f"dependency cycle detected: {path}")


@dataclass(frozen=True)
class BuildPlan:
    """Build layers for a dependency map plus their flattened order."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """All packages in build order: dependencies before dependents."""
        return tuple(name for layer in self.layers for name in layer)


def plan_build(dependencies: Mapping[str, Iterable[str]]) -> BuildPlan:
    """Return the deterministic build layers for ``dependencies``.

    Raises ``TypeError`` for a non-mapping input, non-string names or a
    dependency list that is a bare string or not iterable, ``ValueError`` for
    blank names, and ``DependencyCycleError`` if the graph has a cycle.
    """
    graph = _normalize(dependencies)
    remaining = {name: set(deps) for name, deps in graph.items()}
    layers: list[tuple[str, ...]] = []
    while remaining:
        ready = sorted(name for name, deps in remaining.items() if not deps)
        if not ready:
            raise DependencyCycleError(_find_cycle(remaining))
        layers.append(tuple(ready))
        for name in ready:
            del remaining[name]
        for deps in remaining.values():
            deps.difference_update(ready)
    return BuildPlan(tuple(layers))


def topological_order(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return every package in build order (dependencies first)."""
    return plan_build(dependencies).order


def find_cycle(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...] | None:
    """Return one dependency cycle in ``dependencies``, or ``None`` if acyclic."""
    try:
        plan_build(dependencies)
    except DependencyCycleError as error:
        return error.cycle
    return None


def _normalize(dependencies: Mapping[str, Iterable[str]]) -> dict[str, frozenset[str]]:
    if not isinstance(dependencies, Mapping):
        raise TypeError("dependencies must be a mapping of package names to dependency lists")
    graph: dict[str, frozenset[str]] = {}
    for name, deps in dependencies.items():
        _check_name(name, "package name")
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Iterable):
            raise TypeError(
                f"dependencies of {name!r} must be a non-string iterable of names, "
                f"got {type(deps).__name__}"
            )
        dep_names = tuple(deps)
        for dep in dep_names:
            _check_name(dep, f"dependency of {name!r}")
        graph[name] = frozenset(dep_names)
    for deps in list(graph.values()):
        for dep in deps:
            graph.setdefault(dep, frozenset())
    return graph


def _check_name(name: object, label: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"{label} must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{label} must not be blank")


def _find_cycle(remaining: Mapping[str, set[str]]) -> tuple[str, ...]:
    # Every remaining package still has an unbuilt dependency, so following
    # the smallest one from any start must eventually revisit a package.
    path: list[str] = []
    seen: dict[str, int] = {}
    node = min(remaining)
    while node not in seen:
        seen[node] = len(path)
        path.append(node)
        node = min(remaining[node])
    cycle = path[seen[node] :]
    start = cycle.index(min(cycle))
    return tuple(cycle[start:] + cycle[:start])
