"""Deterministic topological sorting and build layering for dependency maps.

A dependency map is a mapping from a package name to the names it depends on.
Packages that appear only as dependencies are treated as leaf packages with no
dependencies of their own.  ``build_layers`` groups packages into layers where
every package depends only on packages from earlier layers; ``topological_order``
flattens those layers; ``find_cycle`` reports one dependency cycle, if any.
All results are sorted by name so they depend only on the graph, never on the
iteration order of the input.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BuildPlan",
    "CycleError",
    "DepGraphError",
    "build_layers",
    "find_cycle",
    "normalize_dependencies",
    "plan_build",
    "topological_order",
]


class DepGraphError(ValueError):
    """Raised when a dependency map holds invalid values."""


class CycleError(DepGraphError):
    """Raised when a dependency map cannot be ordered because of a cycle.

    ``cycle`` lists the packages along the cycle and repeats the first package
    at the end, e.g. ``("a", "b", "a")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__(f"dependency cycle: {' -> '.join(cycle)}")
        self.cycle = cycle


@dataclass(frozen=True)
class BuildPlan:
    """Build layers and the flattened build order derived from them."""

    layers: tuple[tuple[str, ...], ...]
    order: tuple[str, ...]


def normalize_dependencies(deps: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """Validate ``deps`` and return a complete, sorted dependency map.

    Every package name must be a non-empty string without surrounding
    whitespace.  Dependency collections must be lists, tuples, sets or
    frozensets of names; duplicates are collapsed.  Packages that appear only as
    dependencies are added with no dependencies.  Keys and dependency tuples of
    the result are sorted.

    Raises ``TypeError`` for values of the wrong type and ``DepGraphError`` for
    invalid names.
    """
    if not isinstance(deps, Mapping):
        raise TypeError("deps must be a mapping of package name to dependencies")
    graph: dict[str, tuple[str, ...]] = {}
    for package, requirements in deps.items():
        _check_name(package, "package name")
        if not isinstance(requirements, (list, tuple, set, frozenset)):
            raise TypeError(
                f"dependencies of {package!r} must be a list, tuple, set or frozenset"
            )
        for requirement in requirements:
            _check_name(requirement, f"dependency of {package!r}")
        graph[package] = tuple(sorted(set(requirements)))
    for requirements in list(graph.values()):
        for requirement in requirements:
            graph.setdefault(requirement, ())
    return {package: graph[package] for package in sorted(graph)}


def find_cycle(deps: Mapping[str, Iterable[str]]) -> tuple[str, ...] | None:
    """Return one dependency cycle in ``deps``, or ``None`` if it is acyclic.

    The search visits packages and dependencies in sorted order, so the same
    graph always yields the same cycle.  The returned tuple repeats its first
    package at the end; a self-dependency is reported as ``("a", "a")``.
    """
    graph = normalize_dependencies(deps)
    finished: set[str] = set()
    for root in graph:
        if root in finished:
            continue
        path = [root]
        on_path = {root}
        pending = [iter(graph[root])]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                pending.pop()
                done = path.pop()
                on_path.discard(done)
                finished.add(done)
            elif child in on_path:
                return (*path[path.index(child) :], child)
            elif child not in finished:
                path.append(child)
                on_path.add(child)
                pending.append(iter(graph[child]))
    return None


def build_layers(deps: Mapping[str, Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    """Group packages into build layers.

    Layer 0 holds packages without dependencies; each later layer holds the
    packages whose dependencies all lie in earlier layers.  Names within a layer
    are sorted.  An empty map yields no layers.

    Raises ``CycleError`` if the dependencies contain a cycle.
    """
    graph = normalize_dependencies(deps)
    remaining = {package: set(requirements) for package, requirements in graph.items()}
    layers: list[tuple[str, ...]] = []
    while remaining:
        layer = tuple(package for package, pending in remaining.items() if not pending)
        if not layer:
            cycle = find_cycle(graph)
            assert cycle is not None
            raise CycleError(cycle)
        for package in layer:
            del remaining[package]
        for pending in remaining.values():
            pending.difference_update(layer)
        layers.append(layer)
    return tuple(layers)


def topological_order(deps: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return packages ordered so each comes after all of its dependencies.

    The order is the concatenation of ``build_layers(deps)``.

    Raises ``CycleError`` if the dependencies contain a cycle.
    """
    return tuple(package for layer in build_layers(deps) for package in layer)


def plan_build(deps: Mapping[str, Iterable[str]]) -> BuildPlan:
    """Return the build layers and flattened build order for ``deps``.

    Raises ``CycleError`` if the dependencies contain a cycle.
    """
    layers = build_layers(deps)
    return BuildPlan(layers=layers, order=tuple(p for layer in layers for p in layer))


def _check_name(name: object, label: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"{label} must be a string, got {type(name).__name__}")
    if not name or name != name.strip():
        raise DepGraphError(f"{label} must be non-empty without surrounding whitespace")
