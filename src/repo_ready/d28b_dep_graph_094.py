"""Deterministic topological sorting of package dependency maps (variant d28b-094).

A dependency map is a ``Mapping`` from package name to the names it depends
on, e.g. ``{"app": ["lib"], "lib": []}``.  Dependencies are built before their
dependents.  Packages that only appear as dependencies are treated as leaves
with no dependencies of their own.

``build_layers`` groups packages into build layers with Kahn's algorithm:
layer 0 holds packages without dependencies and every later layer holds the
packages whose dependencies all sit in earlier layers.  Each layer is sorted
by name, so results depend only on the graph, never on input order.
``find_cycle`` reports one cycle (or ``None``) and ``build_layers`` raises
``DependencyCycleError`` carrying that cycle when the graph is not a DAG.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

DependencyMap = Mapping[str, Iterable[str]]

_VISITING = 1
_DONE = 2


class DependencyCycleError(ValueError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` lists the cycle members in dependency order, starting at the
    smallest name; a self-dependency is a one-element cycle.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        path = " -> ".join((*cycle, cycle[0]))
        super().__init__(f"dependency cycle detected: {path}")


@dataclass(frozen=True)
class BuildPlan:
    """Build layers for a dependency map; each layer is sorted by name."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """All packages in build order (layer by layer)."""
        return tuple(name for layer in self.layers for name in layer)

    @property
    def depth(self) -> int:
        """Number of build layers (0 for an empty map)."""
        return len(self.layers)


def normalize_dependencies(dependencies: DependencyMap) -> dict[str, tuple[str, ...]]:
    """Validate ``dependencies`` and return a name-sorted copy.

    Every package referenced as a dependency becomes a key; dependency tuples
    are sorted and de-duplicated.  Raises ``TypeError`` for a non-mapping,
    non-string names or a dependency list that is not a non-string iterable,
    and ``ValueError`` for blank names or names with surrounding whitespace.
    Error messages name positions and types only, never the offending values.
    """
    if not isinstance(dependencies, Mapping):
        raise TypeError(f"dependencies must be a mapping, not {type(dependencies).__name__}")
    graph: dict[str, set[str]] = {}
    for index, (package, deps) in enumerate(dependencies.items()):
        name = _check_name(package, f"package {index}")
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Iterable):
            raise TypeError(f"dependencies of package {index} must be an iterable of names")
        targets = {_check_name(dep, f"dependency {position} of package {index}") for position, dep in enumerate(deps)}
        graph.setdefault(name, set()).update(targets)
        for target in targets:
            graph.setdefault(target, set())
    return {name: tuple(sorted(graph[name])) for name in sorted(graph)}


def find_cycle(dependencies: DependencyMap) -> tuple[str, ...] | None:
    """Return one dependency cycle in ``dependencies``, or ``None`` for a DAG.

    The search visits packages and their dependencies in name order, so the
    same graph always yields the same cycle.  The cycle is rotated to start
    at its smallest member.
    """
    return _find_cycle(normalize_dependencies(dependencies))


def build_layers(dependencies: DependencyMap) -> tuple[tuple[str, ...], ...]:
    """Return the build layers of ``dependencies``.

    Raises ``DependencyCycleError`` if the graph contains a cycle.
    """
    graph = normalize_dependencies(dependencies)
    pending = {name: len(deps) for name, deps in graph.items()}
    dependents: dict[str, list[str]] = {name: [] for name in graph}
    for name, deps in graph.items():
        for dep in deps:
            dependents[dep].append(name)

    layers: list[tuple[str, ...]] = []
    layer = [name for name, count in pending.items() if count == 0]
    while layer:
        layers.append(tuple(layer))
        ready: list[str] = []
        for name in layer:
            for dependent in dependents[name]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    ready.append(dependent)
        layer = sorted(ready)

    if sum(len(built) for built in layers) != len(graph):
        cycle = _find_cycle(graph)
        assert cycle is not None
        raise DependencyCycleError(cycle)
    return tuple(layers)


def topological_sort(dependencies: DependencyMap) -> tuple[str, ...]:
    """Return every package in a deterministic build order (dependencies first)."""
    return plan_build(dependencies).order


def plan_build(dependencies: DependencyMap) -> BuildPlan:
    """Return a ``BuildPlan`` for ``dependencies``."""
    return BuildPlan(build_layers(dependencies))


def _check_name(name: object, where: str) -> str:
    """Return ``name`` if it is a non-blank string without surrounding whitespace."""
    if not isinstance(name, str):
        raise TypeError(f"{where} must be str, not {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{where} must not be blank")
    if name != name.strip():
        raise ValueError(f"{where} must not have surrounding whitespace")
    return name


def _find_cycle(graph: Mapping[str, tuple[str, ...]]) -> tuple[str, ...] | None:
    """Iterative depth-first search for a cycle in a normalized graph."""
    state: dict[str, int] = {}
    for root in graph:
        if root in state:
            continue
        state[root] = _VISITING
        path = [root]
        pending = [iter(graph[root])]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                state[path.pop()] = _DONE
                pending.pop()
            elif child not in state:
                state[child] = _VISITING
                path.append(child)
                pending.append(iter(graph[child]))
            elif state[child] == _VISITING:
                cycle = path[path.index(child) :]
                start = cycle.index(min(cycle))
                return tuple(cycle[start:] + cycle[:start])
    return None
