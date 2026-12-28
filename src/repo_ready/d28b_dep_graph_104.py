"""Stdlib-only topological sorting and build layering for package dependency maps.

A dependency map is a mapping from a package name to the names it depends on.
``plan_builds`` validates the map, detects dependency cycles and returns a
``BuildPlan`` with deterministic build layers: layer ``i`` holds every package
whose dependencies all sit in layers ``< i``.  Packages inside a layer are
sorted by name, so the same input always yields the same output regardless of
insertion order.  Dependencies that are not keys of the map are treated as
packages with no dependencies of their own and are included in the plan.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BuildPlan",
    "CycleError",
    "DependencyGraphError",
    "build_layers",
    "find_cycle",
    "plan_builds",
    "topological_sort",
]


class DependencyGraphError(ValueError):
    """Raised when a dependency map is malformed."""


class CycleError(DependencyGraphError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` is a deterministic closed path of package names: each package
    depends on the next one, and the last depends on the first.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle: tuple[str, ...] = cycle
        super().__init__("dependency cycle: " + " -> ".join(cycle + cycle[:1]))


@dataclass(frozen=True)
class BuildPlan:
    """Result of ``plan_builds``.

    ``layers`` are groups of packages that may be built in parallel; every
    package appears in exactly one layer.  ``order`` is the flattened
    topological order (layers concatenated in sequence).
    """

    layers: tuple[tuple[str, ...], ...]
    order: tuple[str, ...]


def _validate_name(name: Any, role: str) -> str:
    if type(name) is not str:
        raise DependencyGraphError(f"{role} must be a str, got {type(name).__name__}")
    if not name or name != name.strip():
        raise DependencyGraphError(f"{role} must be non-blank without surrounding whitespace: {name!r}")
    return name


def _normalize(deps: Any) -> dict[str, frozenset[str]]:
    """Validate a dependency map and return ``{package: frozenset(dependencies)}``.

    Every package and dependency is included as a key of the result.
    """
    if not isinstance(deps, Mapping):
        raise DependencyGraphError(f"dependency map must be a Mapping, got {type(deps).__name__}")
    graph: dict[str, set[str]] = {}
    for raw_name, raw_targets in deps.items():
        name = _validate_name(raw_name, "package name")
        if isinstance(raw_targets, (str, bytes)) or not isinstance(raw_targets, (list, tuple, set, frozenset)):
            raise DependencyGraphError(
                f"dependencies of {name!r} must be a list, tuple, set or frozenset, "
                f"got {type(raw_targets).__name__}"
            )
        targets = graph.setdefault(name, set())
        for raw_target in raw_targets:
            target = _validate_name(raw_target, f"dependency of {name!r}")
            targets.add(target)
            graph.setdefault(target, set())
    return {name: frozenset(targets) for name, targets in graph.items()}


def _find_cycle_in(graph: Mapping[str, frozenset[str]], leftover: set[str]) -> tuple[str, ...]:
    """Return a deterministic cycle among ``leftover`` nodes (all of which have a leftover dependency)."""
    current = min(leftover)
    path: list[str] = []
    index: dict[str, int] = {}
    while current not in index:
        index[current] = len(path)
        path.append(current)
        current = min(dep for dep in graph[current] if dep in leftover)
    return tuple(path[index[current]:])


def _layer(graph: Mapping[str, frozenset[str]]) -> tuple[tuple[str, ...], ...]:
    """Kahn-style layering; raises ``CycleError`` if the graph is cyclic."""
    remaining = set(graph)
    done: set[str] = set()
    layers: list[tuple[str, ...]] = []
    while remaining:
        ready = sorted(name for name in remaining if graph[name] <= done)
        if not ready:
            raise CycleError(_find_cycle_in(graph, remaining))
        layers.append(tuple(ready))
        done.update(ready)
        remaining.difference_update(ready)
    return tuple(layers)


def plan_builds(deps: Mapping[str, Any]) -> BuildPlan:
    """Validate ``deps`` and return its deterministic ``BuildPlan``.

    An empty map yields an empty plan.  Raises ``DependencyGraphError`` for
    malformed input and ``CycleError`` when the map contains a cycle
    (including a package that depends on itself).
    """
    return _plan(_normalize(deps))


def _plan(graph: Mapping[str, frozenset[str]]) -> BuildPlan:
    layers = _layer(graph)
    order = tuple(name for layer in layers for name in layer)
    return BuildPlan(layers=layers, order=order)


def topological_sort(deps: Mapping[str, Any]) -> tuple[str, ...]:
    """Return every package in dependency-first, name-sorted-within-layer order."""
    return plan_builds(deps).order


def build_layers(deps: Mapping[str, Any]) -> tuple[tuple[str, ...], ...]:
    """Return the deterministic build layers of ``deps``."""
    return plan_builds(deps).layers


def find_cycle(deps: Mapping[str, Any]) -> tuple[str, ...] | None:
    """Return a deterministic dependency cycle in ``deps``, or ``None`` if acyclic.

    The cycle is a closed path without repeated start node, starting at its
    smallest package name.  Malformed input raises ``DependencyGraphError``.
    """
    graph = _normalize(deps)
    try:
        _layer(graph)
    except CycleError as exc:
        return exc.cycle
    return None
