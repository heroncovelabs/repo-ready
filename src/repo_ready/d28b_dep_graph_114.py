"""Deterministic topological sorting and build layers for package dependencies.

A dependency map sends each package name to the names it depends on, for
example ``{"app": ["lib"], "lib": []}``.  Dependencies that never appear as
keys are treated as leaf packages with no dependencies of their own.

``plan_build`` returns a ``BuildPlan`` whose ``layers`` group packages that can
be built together: every package sits in the layer right after its deepest
dependency.  Packages inside a layer are sorted by name, so results depend only
on the graph, never on mapping or iteration order.  Cycles raise
``DependencyCycleError`` carrying one deterministic cycle; ``find_cycle``
returns that cycle without raising.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BuildPlan",
    "DependencyCycleError",
    "find_cycle",
    "plan_build",
    "topological_order",
]


class DependencyCycleError(ValueError):
    """Raised when the dependency map contains a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        path = " -> ".join((*cycle, cycle[0]))
        super().__init__(f"dependency cycle detected: {path}")


@dataclass(frozen=True)
class BuildPlan:
    """Build layers in dependency order; each layer is sorted by name."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """All packages flattened, dependencies before their dependents."""
        return tuple(name for layer in self.layers for name in layer)


def plan_build(dependencies: Mapping[str, Iterable[str]]) -> BuildPlan:
    """Return the build layers for ``dependencies``.

    Raises ``TypeError`` for a non-mapping input, non-string names or a
    dependency list that is a bare string or not iterable, ``ValueError`` for
    blank names or names with surrounding whitespace, and
    ``DependencyCycleError`` (a ``ValueError``) when a cycle exists, including
    a package depending on itself.
    """
    graph = _normalize(dependencies)
    layers, remaining = _layer(graph)
    if remaining:
        raise DependencyCycleError(_extract_cycle(graph, remaining))
    return BuildPlan(layers)


def topological_order(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return every package with dependencies listed before dependents."""
    return plan_build(dependencies).order


def find_cycle(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...] | None:
    """Return one dependency cycle, or ``None`` if the graph is acyclic.

    The cycle lists packages in dependency order, starting from its
    alphabetically smallest member; ``("a", "b")`` means ``a`` depends on
    ``b`` and ``b`` depends on ``a``.  Input validation matches ``plan_build``.
    """
    graph = _normalize(dependencies)
    _, remaining = _layer(graph)
    return _extract_cycle(graph, remaining) if remaining else None


def _normalize(dependencies: Mapping[str, Iterable[str]]) -> dict[str, frozenset[str]]:
    if not isinstance(dependencies, Mapping):
        raise TypeError("dependencies must be a mapping of package names to iterables")
    graph: dict[str, frozenset[str]] = {}
    for package, requirements in dependencies.items():
        _check_name(package, "package name")
        if isinstance(requirements, (str, bytes)) or not isinstance(requirements, Iterable):
            raise TypeError(f"dependencies of {package!r} must be an iterable of names")
        names = tuple(requirements)
        for name in names:
            _check_name(name, f"dependency of {package!r}")
        graph[package] = frozenset(names)
    for names in list(graph.values()):
        for name in names:
            graph.setdefault(name, frozenset())
    return graph


def _check_name(name: object, label: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"{label} must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{label} must not be blank")
    if name != name.strip():
        raise ValueError(f"{label} must not have surrounding whitespace")


def _layer(
    graph: Mapping[str, frozenset[str]],
) -> tuple[tuple[tuple[str, ...], ...], set[str]]:
    """Peel off layers of packages whose dependencies are all built (Kahn)."""
    pending = {package: len(names) for package, names in graph.items()}
    dependents: dict[str, list[str]] = {package: [] for package in graph}
    for package, names in graph.items():
        for name in names:
            dependents[name].append(package)

    layers: list[tuple[str, ...]] = []
    ready = sorted(package for package, count in pending.items() if count == 0)
    while ready:
        layers.append(tuple(ready))
        unlocked: list[str] = []
        for package in ready:
            del pending[package]
            for dependent in dependents[package]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    unlocked.append(dependent)
        ready = sorted(unlocked)
    return tuple(layers), set(pending)


def _extract_cycle(graph: Mapping[str, frozenset[str]], remaining: set[str]) -> tuple[str, ...]:
    """Walk smallest unresolved dependencies from the smallest stuck package.

    Every package left over by ``_layer`` has at least one unresolved
    dependency, so the walk must revisit a package and close a cycle.
    """
    path: list[str] = []
    seen: dict[str, int] = {}
    node = min(remaining)
    while node not in seen:
        seen[node] = len(path)
        path.append(node)
        node = min(name for name in graph[node] if name in remaining)
    cycle = path[seen[node] :]
    start = cycle.index(min(cycle))
    return tuple(cycle[start:] + cycle[:start])
