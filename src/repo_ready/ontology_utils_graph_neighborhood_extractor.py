"""Extract bounded k-hop subgraphs around target code modules.

``extract_neighborhood(graph, targets, hops=...)`` takes an injected module
graph -- a mapping of module name to the modules it directly depends on, such
as an import graph of a public repo or a private repo -- and returns the
compact subgraph within ``hops`` edges of the target modules.  The result is
meant for packing task context: only the modules near the code under change,
plus the edges between them.  Nothing is read from disk, imported or
executed; the result depends only on the supplied arguments.

Graph shape
-----------
``graph`` maps a module name to an iterable of module names (never a bare
string).  A name that appears only as a dependency is a module with no
dependencies of its own.  Duplicate edges collapse to one and self-edges are
kept as edges but never change a distance.  Names must be non-blank strings.

Traversal
---------
``direction`` selects which edges a hop may follow: ``"out"`` follows
dependencies, ``"in"`` follows dependents and ``"both"`` (the default)
follows either.  The search is breadth-first from all targets at once, so
each module's distance is its fewest hops from any target.  Targets have
distance ``0`` and ``hops=0`` yields just the targets.

Bounding
--------
``max_nodes`` optionally caps the number of modules in the result.  Targets
are always kept, so the cap must be at least the number of distinct targets.
Modules are admitted level by level and, within a level, in name order, so a
cap keeps the nearest modules and the choice never depends on mapping or
iteration order.  ``truncated`` reports whether the cap dropped any module
that was otherwise within reach.

Result
------
:class:`Neighborhood` exposes ``targets``, ``nodes`` and ``edges`` (all
sorted), ``distances`` (module -> hop count, keyed in name order), ``hops``,
``direction`` and ``truncated``.  ``edges`` holds every ``(source, target)``
dependency edge of the graph whose ends are both in ``nodes``.
:meth:`Neighborhood.to_dict` renders a JSON-ready dictionary.

Errors
------
``TypeError`` when ``graph`` is not a mapping, a name is not a string, a
dependency list or ``targets`` is a bare string or not iterable, or ``hops``
or ``max_nodes`` is not an integer.  ``ValueError`` for a blank name, an
empty target list, a target that is not a module of the graph, a negative
``hops``, an unknown ``direction`` or a ``max_nodes`` below the number of
targets.  Error messages name the kind of value at fault, never the value.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["DIRECTIONS", "Neighborhood", "extract_neighborhood"]

DIRECTIONS: tuple[str, ...] = ("both", "in", "out")


@dataclass(frozen=True)
class Neighborhood:
    """A bounded k-hop subgraph around one or more target modules."""

    targets: tuple[str, ...]
    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    distances: dict[str, int]
    hops: int
    direction: str
    truncated: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary of the neighborhood."""
        return {
            "targets": list(self.targets),
            "nodes": list(self.nodes),
            "edges": [list(edge) for edge in self.edges],
            "distances": dict(self.distances),
            "hops": self.hops,
            "direction": self.direction,
            "truncated": self.truncated,
        }


def _check_name(value: object, kind: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{kind} must be a string")
    if not value.strip():
        raise ValueError(f"{kind} must not be blank")
    return value


def _iter_names(value: object, kind: str) -> Iterable[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{kind} must be an iterable of strings")
    return value


def _check_int(value: object, kind: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{kind} must be an integer")
    return value


def _build_adjacency(
    graph: Mapping[str, Iterable[str]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    if not isinstance(graph, Mapping):
        raise TypeError("graph must be a mapping")
    forward: dict[str, set[str]] = {}
    backward: dict[str, set[str]] = {}
    for raw_module, raw_deps in graph.items():
        module = _check_name(raw_module, "module name")
        forward.setdefault(module, set())
        backward.setdefault(module, set())
        for raw_dep in _iter_names(raw_deps, "dependency list"):
            dep = _check_name(raw_dep, "dependency name")
            forward.setdefault(dep, set())
            backward.setdefault(dep, set())
            forward[module].add(dep)
            backward[dep].add(module)
    return forward, backward


def extract_neighborhood(
    graph: Mapping[str, Iterable[str]],
    targets: Iterable[str],
    *,
    hops: int = 1,
    direction: str = "both",
    max_nodes: int | None = None,
) -> Neighborhood:
    """Return the subgraph within ``hops`` edges of ``targets``.

    See the module docstring for the graph shape, traversal, bounding and
    error rules.
    """
    forward, backward = _build_adjacency(graph)

    target_set = {
        _check_name(name, "target name")
        for name in _iter_names(targets, "targets")
    }
    if not target_set:
        raise ValueError("targets must not be empty")
    if any(name not in forward for name in target_set):
        raise ValueError("target name must be a module of the graph")

    hops = _check_int(hops, "hops")
    if hops < 0:
        raise ValueError("hops must not be negative")
    if direction not in DIRECTIONS:
        raise ValueError("direction must be one of: " + ", ".join(DIRECTIONS))
    if max_nodes is not None:
        max_nodes = _check_int(max_nodes, "max_nodes")
        if max_nodes < len(target_set):
            raise ValueError("max_nodes must be at least the number of targets")

    def neighbours(module: str) -> set[str]:
        found: set[str] = set()
        if direction in ("out", "both"):
            found |= forward[module]
        if direction in ("in", "both"):
            found |= backward[module]
        return found

    distances = {name: 0 for name in target_set}
    level = sorted(target_set)
    truncated = False
    for distance in range(1, hops + 1):
        candidates = sorted(
            {n for module in level for n in neighbours(module)} - distances.keys()
        )
        if not candidates:
            break
        if max_nodes is not None:
            room = max_nodes - len(distances)
            if len(candidates) > room:
                candidates = candidates[:room]
                truncated = True
        for name in candidates:
            distances[name] = distance
        level = candidates
        if truncated:
            break

    nodes = tuple(sorted(distances))
    edges = tuple(
        (source, dep)
        for source in nodes
        for dep in sorted(forward[source])
        if dep in distances
    )
    return Neighborhood(
        targets=tuple(sorted(target_set)),
        nodes=nodes,
        edges=edges,
        distances={name: distances[name] for name in nodes},
        hops=hops,
        direction=direction,
        truncated=truncated,
    )
