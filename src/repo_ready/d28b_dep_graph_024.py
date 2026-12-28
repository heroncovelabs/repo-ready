"""Deterministic build ordering for package dependency maps (variant d28b-024).

A dependency map is a mapping from package name to the names it depends on,
for example ``{"app": ["lib"], "lib": []}``.  Dependencies that are not keys
themselves are treated as packages with no dependencies.

``build_layers`` groups packages into layers that can be built in parallel:
every package appears in a later layer than all of its dependencies, and each
layer is sorted by name.  ``topological_order`` flattens those layers and
``find_cycle`` reports one dependency cycle, if any.  Results depend only on
the graph, never on mapping or sequence order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

DependencyMap = Mapping[str, Iterable[str]]


class DependencyCycleError(ValueError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` lists the packages on the cycle in dependency order, starting
    with the alphabetically smallest member; the last member depends on the
    first.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__(f"dependency cycle: {' -> '.join(cycle + cycle[:1])}")
        self.cycle = cycle


@dataclass(frozen=True)
class BuildPlan:
    """A validated build schedule: parallel ``layers`` and their flat ``order``."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """All packages, dependencies before dependents."""
        return tuple(name for layer in self.layers for name in layer)


def normalize_graph(dependencies: DependencyMap) -> dict[str, tuple[str, ...]]:
    """Validate ``dependencies`` and return every package mapped to its sorted dependencies.

    Duplicate dependencies are collapsed and undeclared dependencies are added
    as packages with no dependencies.  Raises ``TypeError`` when the map, a
    dependency collection or a name has the wrong type and ``ValueError`` when
    a name is empty or has surrounding whitespace.
    """
    if not isinstance(dependencies, Mapping):
        raise TypeError(f"dependencies must be a mapping, not {type(dependencies).__name__}")
    graph: dict[str, set[str]] = {}
    for package, requires in dependencies.items():
        _check_name(package, "package name")
        if isinstance(requires, (str, bytes)) or not isinstance(requires, Iterable):
            raise TypeError(f"dependencies of {package!r} must be an iterable of names")
        names = set()
        for name in requires:
            _check_name(name, f"dependency of {package!r}")
            names.add(name)
        graph[package] = names
    for names in list(graph.values()):
        for name in names:
            graph.setdefault(name, set())
    return {package: tuple(sorted(graph[package])) for package in sorted(graph)}


def find_cycle(dependencies: DependencyMap) -> tuple[str, ...] | None:
    """Return one dependency cycle in ``dependencies``, or ``None`` if it is acyclic.

    The search visits packages and dependencies in name order, so the same
    graph always yields the same cycle.  The cycle is rotated to start with
    its smallest member; a self-dependency yields a one-element tuple.
    """
    return _find_cycle(normalize_graph(dependencies))


def build_layers(dependencies: DependencyMap) -> tuple[tuple[str, ...], ...]:
    """Return packages grouped into sorted build layers.

    Layer 0 holds packages without dependencies; each later layer holds the
    packages whose dependencies are all in earlier layers.  An empty map gives
    no layers.  Raises ``DependencyCycleError`` if the graph has a cycle.
    """
    graph = normalize_graph(dependencies)
    remaining = {package: len(requires) for package, requires in graph.items()}
    dependents: dict[str, list[str]] = {package: [] for package in graph}
    for package, requires in graph.items():
        for name in requires:
            dependents[name].append(package)

    layers: list[tuple[str, ...]] = []
    ready = sorted(package for package, count in remaining.items() if count == 0)
    while ready:
        layers.append(tuple(ready))
        next_ready = []
        for package in ready:
            del remaining[package]
            for dependent in dependents[package]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    next_ready.append(dependent)
        ready = sorted(next_ready)

    if remaining:
        cycle = _find_cycle({package: graph[package] for package in sorted(remaining)})
        assert cycle is not None
        raise DependencyCycleError(cycle)
    return tuple(layers)


def topological_order(dependencies: DependencyMap) -> tuple[str, ...]:
    """Return all packages with every dependency before its dependents.

    Raises ``DependencyCycleError`` if the graph has a cycle.
    """
    return plan_build(dependencies).order


def plan_build(dependencies: DependencyMap) -> BuildPlan:
    """Return the ``BuildPlan`` for ``dependencies``.

    Raises ``DependencyCycleError`` if the graph has a cycle.
    """
    return BuildPlan(layers=build_layers(dependencies))


def _check_name(name: object, where: str) -> None:
    """Reject non-string, empty and whitespace-padded package names."""
    if not isinstance(name, str):
        raise TypeError(f"{where} must be str, not {type(name).__name__}")
    if not name or name != name.strip():
        raise ValueError(f"{where} must be non-empty without surrounding whitespace")


def _find_cycle(graph: Mapping[str, tuple[str, ...]]) -> tuple[str, ...] | None:
    """Iterative depth-first search for a cycle in a normalized graph.

    Dependencies outside ``graph`` are ignored, which lets callers search a
    subgraph.
    """
    done: set[str] = set()
    for root in graph:
        if root in done:
            continue
        path: list[str] = [root]
        on_path = {root: 0}
        pending: list[list[str]] = [list(reversed(graph[root]))]
        while pending:
            if not pending[-1]:
                node = path.pop()
                del on_path[node]
                done.add(node)
                pending.pop()
                continue
            child = pending[-1].pop()
            if child in on_path:
                cycle = path[on_path[child]:]
                start = cycle.index(min(cycle))
                return tuple(cycle[start:] + cycle[:start])
            if child in done or child not in graph:
                continue
            on_path[child] = len(path)
            path.append(child)
            pending.append(list(reversed(graph[child])))
    return None
