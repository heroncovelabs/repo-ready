"""Topological ordering and build layers for package dependency maps (d28b-084).

A dependency map is a mapping from package name to the names it depends on,
for example ``{"app": ["lib", "utils"], "lib": ["utils"]}``.  Dependencies
must be built before their dependents, so ``utils`` comes first here.
Packages that appear only as dependencies are treated as leaf packages.

All results are deterministic: they depend only on the set of edges, never on
the iteration order of the input mapping or its dependency lists.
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
    "topological_sort",
]

DependencyMap = Mapping[str, Iterable[str]]


class DependencyCycleError(ValueError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` lists the packages on the cycle in dependency order, starting
    with the smallest name; each package depends on the next one and the last
    depends on the first.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("dependency cycle: " + " -> ".join((*cycle, cycle[0])))


@dataclass(frozen=True)
class BuildPlan:
    """A full build schedule.

    ``layers`` groups packages that can be built in parallel; every package's
    dependencies sit in earlier layers.  ``order`` is the layers flattened.
    """

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        return tuple(name for layer in self.layers for name in layer)


def _check_name(name: object, where: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{where} must be a str, got {type(name).__name__}")
    if not name or name != name.strip():
        raise ValueError(f"{where} must be non-empty without surrounding whitespace")
    return name


def normalize_dependencies(dependencies: DependencyMap) -> dict[str, tuple[str, ...]]:
    """Validate ``dependencies`` and return a canonical copy.

    The result has one key per package (including dependency-only packages),
    keys in sorted order and each value a sorted tuple without duplicates.

    Raises ``TypeError`` if the map, a dependency list or a name has the wrong
    type (a bare ``str`` is rejected as a dependency list) and ``ValueError``
    for an empty name or one with surrounding whitespace.
    """
    if not isinstance(dependencies, Mapping):
        raise TypeError(f"dependencies must be a mapping, got {type(dependencies).__name__}")
    graph: dict[str, set[str]] = {}
    for package, deps in dependencies.items():
        _check_name(package, "package name")
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Iterable):
            raise TypeError(
                f"dependencies of {package!r} must be an iterable of str, got {type(deps).__name__}"
            )
        graph.setdefault(package, set()).update(
            _check_name(dep, f"dependency of {package!r}") for dep in deps
        )
    for deps in list(graph.values()):
        for dep in deps:
            graph.setdefault(dep, set())
    return {name: tuple(sorted(graph[name])) for name in sorted(graph)}


def _find_cycle(graph: Mapping[str, tuple[str, ...]]) -> tuple[str, ...] | None:
    visiting, done = 1, 2
    state: dict[str, int] = {}
    for root in graph:
        if root in state:
            continue
        path = [root]
        stack = [iter(graph[root])]
        state[root] = visiting
        while stack:
            dep = next(stack[-1], None)
            if dep is None:
                state[path.pop()] = done
                stack.pop()
            elif state.get(dep) == visiting:
                cycle = path[path.index(dep):]
                start = cycle.index(min(cycle))
                return tuple(cycle[start:] + cycle[:start])
            elif dep not in state:
                state[dep] = visiting
                path.append(dep)
                stack.append(iter(graph[dep]))
    return None


def find_cycle(dependencies: DependencyMap) -> tuple[str, ...] | None:
    """Return one dependency cycle in ``dependencies``, or ``None``.

    The cycle is reported as in :class:`DependencyCycleError`.  When several
    cycles exist the same one is always chosen for the same edges.
    """
    return _find_cycle(normalize_dependencies(dependencies))


def build_layers(dependencies: DependencyMap) -> tuple[tuple[str, ...], ...]:
    """Group packages into build layers, each sorted by name.

    Layer 0 holds packages with no dependencies; each later layer holds the
    packages whose dependencies are all in earlier layers.  An empty map gives
    ``()``.  Raises :class:`DependencyCycleError` if the map has a cycle.
    """
    graph = normalize_dependencies(dependencies)
    remaining = {name: set(deps) for name, deps in graph.items()}
    layers: list[tuple[str, ...]] = []
    while remaining:
        ready = tuple(sorted(name for name, deps in remaining.items() if not deps))
        if not ready:
            cycle = _find_cycle(graph)
            assert cycle is not None
            raise DependencyCycleError(cycle)
        layers.append(ready)
        for name in ready:
            del remaining[name]
        for deps in remaining.values():
            deps.difference_update(ready)
    return tuple(layers)


def topological_sort(dependencies: DependencyMap) -> tuple[str, ...]:
    """Return every package in a build order where dependencies come first.

    The order is the build layers flattened.  Raises
    :class:`DependencyCycleError` if the map has a cycle.
    """
    return plan_build(dependencies).order


def plan_build(dependencies: DependencyMap) -> BuildPlan:
    """Return the :class:`BuildPlan` for ``dependencies``."""
    return BuildPlan(layers=build_layers(dependencies))
