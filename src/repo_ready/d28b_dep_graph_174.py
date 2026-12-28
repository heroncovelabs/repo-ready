"""Deterministic topological sorting and build layering for dependency maps.

A dependency map is a mapping from a package name to the names it depends on,
for example ``{"app": ["lib"], "lib": []}``.  Dependencies that never appear
as keys are treated as packages with no dependencies of their own.

``build_layers`` groups packages into layers where every package depends only
on packages in earlier layers; ``topological_order`` flattens those layers and
``plan_build`` returns both.  Packages within a layer are sorted by name, so
results depend only on the graph, never on input order.  Cycles are reported
by ``find_cycle`` or raised as ``DependencyCycleError``.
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

    ``cycle`` lists the packages on the cycle, starting and ending with the
    same package, e.g. ``("a", "b", "a")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__(f"dependency cycle detected: {' -> '.join(cycle)}")
        self.cycle = cycle


@dataclass(frozen=True)
class BuildPlan:
    """Build layers (dependencies first) and the flattened build order."""

    layers: tuple[tuple[str, ...], ...]
    order: tuple[str, ...]


def normalize_dependencies(dependencies: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """Validate ``dependencies`` and return a sorted, de-duplicated copy.

    Every package, including dependencies not listed as keys, appears as a
    key in the result; each value is a sorted tuple of unique names.

    Raises ``TypeError`` if ``dependencies`` is not a mapping, a name is not a
    string, or a dependency list is a bare string or not iterable.  Raises
    ``ValueError`` for blank names or names with surrounding whitespace.
    """
    if not isinstance(dependencies, Mapping):
        raise TypeError("dependencies must be a mapping of package name to dependency names")
    graph: dict[str, set[str]] = {}
    for package, deps in dependencies.items():
        _validate_name(package, "package name")
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Iterable):
            raise TypeError(f"dependencies of {package!r} must be an iterable of names")
        targets = graph.setdefault(package, set())
        for dep in deps:
            _validate_name(dep, f"dependency of {package!r}")
            targets.add(dep)
            graph.setdefault(dep, set())
    return {name: tuple(sorted(graph[name])) for name in sorted(graph)}


def find_cycle(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...] | None:
    """Return the first dependency cycle found, or ``None`` if acyclic.

    Packages and their dependencies are visited in sorted order, so the same
    graph always yields the same cycle.  The cycle starts and ends with the
    same package; a self-dependency is reported as ``("a", "a")``.
    """
    graph = normalize_dependencies(dependencies)
    done: set[str] = set()
    for root in graph:
        if root in done:
            continue
        path: list[str] = [root]
        on_path: set[str] = {root}
        stack = [iter(graph[root])]
        while stack:
            dep = next(stack[-1], None)
            if dep is None:
                stack.pop()
                finished = path.pop()
                on_path.discard(finished)
                done.add(finished)
            elif dep in on_path:
                return (*path[path.index(dep) :], dep)
            elif dep not in done:
                path.append(dep)
                on_path.add(dep)
                stack.append(iter(graph[dep]))
    return None


def build_layers(dependencies: Mapping[str, Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    """Group packages into build layers, dependencies first.

    Each layer holds the packages whose dependencies all appear in earlier
    layers, sorted by name.  An empty map yields ``()``.

    Raises ``DependencyCycleError`` if the map contains a cycle.
    """
    graph = normalize_dependencies(dependencies)
    remaining = {name: len(deps) for name, deps in graph.items()}
    dependents: dict[str, list[str]] = {name: [] for name in graph}
    for name, deps in graph.items():
        for dep in deps:
            dependents[dep].append(name)

    layers: list[tuple[str, ...]] = []
    ready = sorted(name for name, count in remaining.items() if count == 0)
    while ready:
        layers.append(tuple(ready))
        next_ready: list[str] = []
        for name in ready:
            del remaining[name]
            for dependent in dependents[name]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    next_ready.append(dependent)
        ready = sorted(next_ready)

    if remaining:
        cycle = find_cycle({name: graph[name] for name in remaining})
        assert cycle is not None  # unresolved packages always contain a cycle
        raise DependencyCycleError(cycle)
    return tuple(layers)


def topological_order(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return every package once, each after all of its dependencies.

    Raises ``DependencyCycleError`` if the map contains a cycle.
    """
    return plan_build(dependencies).order


def plan_build(dependencies: Mapping[str, Iterable[str]]) -> BuildPlan:
    """Return the build layers and flattened build order for ``dependencies``.

    Raises ``DependencyCycleError`` if the map contains a cycle.
    """
    layers = build_layers(dependencies)
    return BuildPlan(layers=layers, order=tuple(name for layer in layers for name in layer))


def _validate_name(name: object, label: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"{label} must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{label} must not be blank")
    if name != name.strip():
        raise ValueError(f"{label} must not have surrounding whitespace: {name!r}")
