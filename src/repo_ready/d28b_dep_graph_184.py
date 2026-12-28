"""Topological sort, cycle detection and build layers for dependency maps (d28b-184).

A dependency map is ``{package: [dependency, ...]}``. Dependencies are built
before the packages that need them. Every dependency must itself be a key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

VARIANT = "d28b-184"


class DepGraphError(ValueError):
    """Raised for malformed dependency maps."""


class CycleError(DepGraphError):
    """Raised when the dependency map contains a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("dependency cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True)
class DepGraphResult:
    order: tuple[str, ...]
    layers: tuple[tuple[str, ...], ...]


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise DepGraphError(f"{what} must be a string, got {type(name).__name__}")
    if not name or name != name.strip() or any(c.isspace() for c in name):
        raise DepGraphError(f"{what} must be non-empty without whitespace: {name!r}")
    return name


def validate_graph(deps: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """Return a normalized copy (sorted dependency tuples) or raise DepGraphError."""
    if not isinstance(deps, Mapping):
        raise DepGraphError("dependency map must be a mapping")
    result: dict[str, tuple[str, ...]] = {}
    for pkg, items in deps.items():
        _check_name(pkg, "package name")
        if isinstance(items, (str, bytes)) or not isinstance(items, Iterable):
            raise DepGraphError(f"dependencies of {pkg!r} must be a list of names")
        seen: set[str] = set()
        for dep in items:
            _check_name(dep, f"dependency of {pkg!r}")
            if dep in seen:
                raise DepGraphError(f"duplicate dependency {dep!r} of {pkg!r}")
            seen.add(dep)
        result[pkg] = tuple(sorted(seen))
    for pkg, items in result.items():
        for dep in items:
            if dep not in result:
                raise DepGraphError(f"unknown dependency {dep!r} of {pkg!r}")
    return result


def find_cycle(deps: Mapping[str, Iterable[str]]) -> tuple[str, ...] | None:
    """Return a deterministic cycle (first node repeated at the end) or None."""
    graph = validate_graph(deps)
    state: dict[str, int] = {}  # 1 = in progress, 2 = done
    for root in sorted(graph):
        if root in state:
            continue
        path = [root]
        iters = [iter(graph[root])]
        state[root] = 1
        while path:
            nxt = next(iters[-1], None)
            if nxt is None:
                state[path.pop()] = 2
                iters.pop()
            elif state.get(nxt) == 1:
                return tuple(path[path.index(nxt):]) + (nxt,)
            elif nxt not in state:
                state[nxt] = 1
                path.append(nxt)
                iters.append(iter(graph[nxt]))
    return None


def build_layers(deps: Mapping[str, Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    """Group packages into layers; each layer only needs earlier layers. Sorted within layers."""
    graph = validate_graph(deps)
    cycle = find_cycle(graph)
    if cycle is not None:
        raise CycleError(cycle)
    remaining = {pkg: set(items) for pkg, items in graph.items()}
    layers: list[tuple[str, ...]] = []
    while remaining:
        layer = sorted(pkg for pkg, items in remaining.items() if not items)
        layers.append(tuple(layer))
        for pkg in layer:
            del remaining[pkg]
        for items in remaining.values():
            items.difference_update(layer)
    return tuple(layers)


def topological_sort(deps: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Dependency-first order, deterministic (layer by layer, alphabetical)."""
    return tuple(pkg for layer in build_layers(deps) for pkg in layer)


def analyze(deps: Mapping[str, Iterable[str]]) -> DepGraphResult:
    layers = build_layers(deps)
    return DepGraphResult(order=tuple(p for layer in layers for p in layer), layers=layers)
