"""Deterministic topological sorting and build layers for package dependencies.

A dependency map is a ``Mapping[str, Iterable[str]]`` from a package name to
the names it depends on.  Names that only appear as dependencies are treated
as packages with no dependencies of their own.

``plan_build`` groups packages into layers: layer 0 holds packages with no
dependencies, and every later layer holds packages whose dependencies all sit
in earlier layers.  Each layer is sorted, so output depends only on the set of
edges, never on input order.  Cycles raise ``DependencyCycleError`` carrying a
concrete closed cycle path such as ``("a", "b", "a")``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BuildPlan",
    "DependencyCycleError",
    "find_cycle",
    "plan_build",
    "topological_sort",
]


class DependencyCycleError(ValueError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` is a closed path: the first and last names are equal, and each
    name depends on the next one.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle: tuple[str, ...] = cycle
        super().__init__("dependency cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class BuildPlan:
    """Ordered build layers; each layer is a sorted tuple of package names."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """All packages in build order, layer by layer."""
        return tuple(name for layer in self.layers for name in layer)


def _validate_name(name: object, role: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{role} must be str, got {type(name).__name__}")
    if not name or name != name.strip():
        raise ValueError(f"{role} must be non-blank and unpadded, got {name!r}")
    return name


def _normalize(graph: Mapping[str, Iterable[str]]) -> dict[str, frozenset[str]]:
    """Validate ``graph`` and return every package mapped to its dependency set."""
    if not isinstance(graph, Mapping):
        raise TypeError(f"graph must be a Mapping, got {type(graph).__name__}")
    deps: dict[str, set[str]] = {}
    for package, requirements in graph.items():
        _validate_name(package, "package name")
        if isinstance(requirements, (str, bytes)) or not isinstance(requirements, Iterable):
            raise TypeError(f"dependencies of {package!r} must be an iterable of str")
        bucket = deps.setdefault(package, set())
        for dependency in requirements:
            bucket.add(_validate_name(dependency, f"dependency of {package!r}"))
            deps.setdefault(dependency, set())
    return {name: frozenset(values) for name, values in deps.items()}


def _find_cycle_in(deps: Mapping[str, frozenset[str]], remaining: set[str]) -> tuple[str, ...]:
    """Return one closed cycle among ``remaining`` packages, picking smallest names first."""
    node = min(remaining)
    path: list[str] = []
    position: dict[str, int] = {}
    while node not in position:
        position[node] = len(path)
        path.append(node)
        # Every remaining package has at least one remaining dependency.
        node = min(dep for dep in deps[node] if dep in remaining)
    return tuple(path[position[node]:] + [node])


def find_cycle(graph: Mapping[str, Iterable[str]]) -> tuple[str, ...] | None:
    """Return a closed dependency cycle in ``graph``, or ``None`` if it is acyclic."""
    deps = _normalize(graph)
    try:
        plan_layers(deps)
    except DependencyCycleError as error:
        return error.cycle
    return None


def plan_layers(deps: Mapping[str, frozenset[str]]) -> tuple[tuple[str, ...], ...]:
    """Layer an already normalized dependency map; raises on cycles."""
    done: set[str] = set()
    layers: list[tuple[str, ...]] = []
    while len(done) < len(deps):
        ready = sorted(name for name in deps if name not in done and deps[name] <= done)
        if not ready:
            raise DependencyCycleError(_find_cycle_in(deps, set(deps) - done))
        layers.append(tuple(ready))
        done.update(ready)
    return tuple(layers)


def plan_build(graph: Mapping[str, Iterable[str]]) -> BuildPlan:
    """Group packages into deterministic build layers.

    Raises ``TypeError`` or ``ValueError`` for malformed input and
    ``DependencyCycleError`` if the graph contains a cycle (self-dependencies
    included).  An empty graph yields an empty plan.
    """
    return BuildPlan(layers=plan_layers(_normalize(graph)))


def topological_sort(graph: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return all packages with every package after its dependencies."""
    return plan_build(graph).order
