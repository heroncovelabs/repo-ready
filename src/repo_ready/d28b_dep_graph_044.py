"""Topological sorting, cycle detection and build layers for package dependency maps.

A dependency map is a mapping ``package name -> iterable of dependency names``.
Names must be non-empty ``str`` values without surrounding whitespace.  A
package that only appears as a dependency is still a node of the graph and
has no dependencies of its own.

Layers are deterministic: layer 0 holds every package without dependencies,
and each later layer holds the packages whose dependencies all sit in earlier
layers.  Names inside a layer are sorted, so the same input always produces
the same output.  Cycles raise :class:`DependencyCycleError`, which carries the
offending cycle as a tuple whose first and last names are equal.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BuildPlan",
    "DependencyCycleError",
    "build_layers",
    "find_cycle",
    "normalize_dependency_map",
    "plan_build",
    "topological_sort",
]


class DependencyCycleError(ValueError):
    """Raised when a dependency map contains a cycle.

    ``cycle`` lists the packages along the cycle; the first and last entries are
    equal, e.g. ``("a", "b", "a")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle: tuple[str, ...] = cycle
        super().__init__("dependency cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class BuildPlan:
    """Build layers of a dependency map; ``layers[0]`` must be built first."""

    layers: tuple[tuple[str, ...], ...]

    @property
    def order(self) -> tuple[str, ...]:
        """All packages in a valid build order, layer by layer."""
        return tuple(name for layer in self.layers for name in layer)


def _validate_name(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    if not value or value != value.strip():
        raise ValueError(f"{what} must be a non-empty name without surrounding whitespace: {value!r}")
    return value


def normalize_dependency_map(deps: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """Validate ``deps`` and return a new sorted mapping of every package to a tuple of its dependencies.

    Dependencies that are not keys of ``deps`` are added as packages with no
    dependencies.  Raises ``TypeError`` for wrong types and ``ValueError`` for
    empty or padded names and for duplicate dependencies of one package.
    """
    if not isinstance(deps, Mapping):
        raise TypeError(f"dependency map must be a Mapping, not {type(deps).__name__}")
    graph: dict[str, tuple[str, ...]] = {}
    for name, targets in deps.items():
        _validate_name(name, "package name")
        if isinstance(targets, (str, bytes)) or not isinstance(targets, Iterable):
            raise TypeError(f"dependencies of {name!r} must be an iterable of str")
        items = tuple(_validate_name(target, f"dependency of {name!r}") for target in targets)
        if len(set(items)) != len(items):
            raise ValueError(f"duplicate dependency for {name!r}")
        graph[name] = items
    for targets in list(graph.values()):
        for target in targets:
            graph.setdefault(target, ())
    return {name: graph[name] for name in sorted(graph)}


def find_cycle(deps: Mapping[str, Iterable[str]]) -> tuple[str, ...] | None:
    """Return one dependency cycle as ``(a, ..., a)``, or ``None`` when the map is acyclic.

    The search starts from the smallest package name and follows sorted
    dependencies, so the same cycle is reported on every run.
    """
    graph = normalize_dependency_map(deps)
    state: dict[str, int] = {}  # 1 = on the current path, 2 = fully explored
    for start in graph:
        if start in state:
            continue
        state[start] = 1
        path = [start]
        stack = [iter(sorted(graph[start]))]
        while stack:
            target = next(stack[-1], None)
            if target is None:
                state[path.pop()] = 2
                stack.pop()
                continue
            if state.get(target) == 1:
                return tuple(path[path.index(target):]) + (target,)
            if target not in state:
                state[target] = 1
                path.append(target)
                stack.append(iter(sorted(graph[target])))
    return None


def build_layers(deps: Mapping[str, Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    """Group packages into deterministic build layers.

    Every package sits in a layer strictly after all of its dependencies.
    Raises :class:`DependencyCycleError` if the map contains a cycle.
    """
    graph = normalize_dependency_map(deps)
    remaining = {name: set(targets) for name, targets in graph.items()}
    layers: list[tuple[str, ...]] = []
    while remaining:
        ready = sorted(name for name, targets in remaining.items() if not targets)
        if not ready:
            cycle = find_cycle(graph)
            assert cycle is not None  # unresolved packages always contain a cycle
            raise DependencyCycleError(cycle)
        layers.append(tuple(ready))
        for name in ready:
            del remaining[name]
        for targets in remaining.values():
            targets.difference_update(ready)
    return tuple(layers)


def plan_build(deps: Mapping[str, Iterable[str]]) -> BuildPlan:
    """Return the :class:`BuildPlan` for ``deps``; see :func:`build_layers`."""
    return BuildPlan(layers=build_layers(deps))


def topological_sort(deps: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return every package with its dependencies before it; raises :class:`DependencyCycleError` on cycles."""
    return plan_build(deps).order
