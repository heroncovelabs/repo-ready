"""Deterministic topological ordering of package dependency maps (variant d28b-014).

A dependency map sends each package name to the names it depends on, for
example ``{"app": ["lib"], "lib": []}``.  Dependencies that never appear as a
key are treated as packages without dependencies of their own, and duplicate
dependencies are ignored.

``build_layers`` groups packages into build layers: every package in a layer
depends only on packages in earlier layers, so a layer can be built in
parallel once the previous ones are done.  Packages inside a layer are sorted
by name, which makes every result depend only on the map's contents and not
on its iteration order.  ``topological_order`` flattens those layers and
``plan_build`` returns both at once.  ``find_cycle`` reports a dependency
cycle, if any; the other functions raise ``DependencyCycleError`` instead.

Malformed input raises ``DependencyGraphError`` (a ``ValueError``) naming the
offending package, never echoing arbitrary objects.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BuildPlan",
    "DependencyCycleError",
    "DependencyGraphError",
    "build_layers",
    "find_cycle",
    "normalize_dependencies",
    "plan_build",
    "topological_order",
]


class DependencyGraphError(ValueError):
    """Raised when a dependency map is malformed."""


class DependencyCycleError(DependencyGraphError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` lists the packages on the cycle starting from the
    lexicographically smallest one and repeats it at the end, e.g.
    ``("a", "b", "a")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("dependency cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True)
class BuildPlan:
    """A deterministic build schedule for a dependency map."""

    order: tuple[str, ...]
    layers: tuple[tuple[str, ...], ...]


def normalize_dependencies(dependencies: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """Validate ``dependencies`` and return it as a sorted, deduplicated map.

    Every package, including dependencies that are not keys, appears as a key
    of the result, mapped to the sorted tuple of its distinct dependencies.
    Package names must be non-empty strings without leading or trailing
    whitespace, and each value must be a non-string iterable of such names.
    """
    if not isinstance(dependencies, Mapping):
        raise DependencyGraphError("dependencies must be a mapping")
    graph: dict[str, set[str]] = {}
    for package, requires in dependencies.items():
        _check_name(package, "package name")
        if isinstance(requires, (str, bytes)) or not isinstance(requires, Iterable):
            raise DependencyGraphError(f"dependencies of {package!r} must be an iterable of names")
        names: set[str] = set()
        for name in requires:
            _check_name(name, f"dependency of {package!r}")
            names.add(name)
        graph.setdefault(package, set()).update(names)
        for name in names:
            graph.setdefault(name, set())
    return {package: tuple(sorted(graph[package])) for package in sorted(graph)}


def find_cycle(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...] | None:
    """Return a dependency cycle in ``dependencies``, or ``None`` if it is acyclic.

    The search visits packages and dependencies in sorted order, so the same
    cycle is reported for equal maps.  The cycle starts and ends with its
    smallest package; a self-dependency ``{"a": ["a"]}`` gives ``("a", "a")``.
    """
    return _find_cycle(normalize_dependencies(dependencies))


def build_layers(dependencies: Mapping[str, Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    """Return the build layers of ``dependencies``, each sorted by name.

    Layer 0 holds the packages without dependencies; each later layer holds
    the packages whose dependencies all lie in earlier layers.  An empty map
    yields no layers.  Raises ``DependencyCycleError`` if there is a cycle.
    """
    graph = normalize_dependencies(dependencies)
    remaining = {package: len(requires) for package, requires in graph.items()}
    dependents: dict[str, list[str]] = {package: [] for package in graph}
    for package, requires in graph.items():
        for name in requires:
            dependents[name].append(package)

    layers: list[tuple[str, ...]] = []
    ready = sorted(package for package, count in remaining.items() if count == 0)
    while ready:
        layers.append(tuple(ready))
        unlocked: list[str] = []
        for package in ready:
            for dependent in dependents[package]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    unlocked.append(dependent)
        ready = sorted(unlocked)

    if sum(len(layer) for layer in layers) != len(graph):
        cycle = _find_cycle(graph)
        assert cycle is not None
        raise DependencyCycleError(cycle)
    return tuple(layers)


def topological_order(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return every package after all of its dependencies, layer by layer."""
    return tuple(package for layer in build_layers(dependencies) for package in layer)


def plan_build(dependencies: Mapping[str, Iterable[str]]) -> BuildPlan:
    """Return the topological order and build layers of ``dependencies``."""
    layers = build_layers(dependencies)
    return BuildPlan(order=tuple(package for layer in layers for package in layer), layers=layers)


def _check_name(name: object, label: str) -> None:
    """Raise ``DependencyGraphError`` unless ``name`` is a valid package name."""
    if not isinstance(name, str):
        raise DependencyGraphError(f"{label} must be a string, got {type(name).__name__}")
    if not name or name != name.strip():
        raise DependencyGraphError(f"{label} must be non-empty without surrounding whitespace")


def _find_cycle(graph: dict[str, tuple[str, ...]]) -> tuple[str, ...] | None:
    """Return the first cycle found by an iterative depth-first search of ``graph``.

    ``graph`` must be normalized, so keys and dependency tuples are sorted.
    """
    done: set[str] = set()
    for start in graph:
        if start in done:
            continue
        path: list[str] = [start]
        on_path = {start}
        work = [iter(graph[start])]
        while work:
            child = next(work[-1], None)
            if child is None:
                work.pop()
                finished = path.pop()
                on_path.discard(finished)
                done.add(finished)
                continue
            if child in on_path:
                members = path[path.index(child):]
                pivot = members.index(min(members))
                rotated = members[pivot:] + members[:pivot]
                return (*rotated, rotated[0])
            if child not in done:
                path.append(child)
                on_path.add(child)
                work.append(iter(graph[child]))
    return None
