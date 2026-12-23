"""Deterministic Kahn topological sorting over named nodes.

:func:`topological_sort` orders ``nodes`` so that for every edge
``(before, after)`` the ``before`` node appears first.  Whenever several nodes
are ready at the same time the lexicographically smallest one is emitted, so
the result depends only on the graph, never on input order.

If the graph contains a cycle, :class:`CycleError` is raised.  It reports one
concrete cycle as a closed path that starts and ends at the cycle's smallest
node (for example ``("a", "b", "c", "a")``), together with every node that
could not be ordered.  Malformed input raises :class:`TopologicalSortError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable

Edge = tuple[str, str]


class TopologicalSortError(ValueError):
    """Raised for malformed nodes or edges."""


class CycleError(TopologicalSortError):
    """Raised when the graph contains at least one cycle."""

    def __init__(self, cycle: tuple[str, ...], unresolved: tuple[str, ...]) -> None:
        self.cycle = cycle
        self.unresolved = unresolved
        super().__init__(f"cycle detected: {' -> '.join(cycle)}")


def topological_sort(nodes: Iterable[str], edges: Iterable[Edge] = ()) -> tuple[str, ...]:
    """Return ``nodes`` in topological order with lexicographic tie-breaking.

    ``nodes`` must be unique non-empty strings.  Each edge is a
    ``(before, after)`` pair of declared nodes; repeated edges are ignored.
    """
    node_list = _validate_nodes(nodes)
    successors: dict[str, set[str]] = {node: set() for node in node_list}
    for before, after in _validate_edges(edges, successors):
        successors[before].add(after)

    indegree = {node: 0 for node in node_list}
    for targets in successors.values():
        for target in targets:
            indegree[target] += 1

    ready = [node for node, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for target in successors[node]:
            indegree[target] -= 1
            if indegree[target] == 0:
                heapq.heappush(ready, target)

    if len(order) < len(node_list):
        unresolved = tuple(sorted(node for node, degree in indegree.items() if degree > 0))
        raise CycleError(_find_cycle(unresolved, successors), unresolved)
    return tuple(order)


def _validate_nodes(nodes: Iterable[str]) -> list[str]:
    if isinstance(nodes, str):
        raise TopologicalSortError("nodes must be an iterable of strings, not a string")
    node_list = list(nodes)
    seen: set[str] = set()
    for node in node_list:
        if not isinstance(node, str) or not node:
            raise TopologicalSortError(f"node names must be non-empty strings: {node!r}")
        if node in seen:
            raise TopologicalSortError(f"duplicate node: {node!r}")
        seen.add(node)
    return node_list


def _validate_edges(edges: Iterable[Edge], known: dict[str, set[str]]) -> list[Edge]:
    if isinstance(edges, str):
        raise TopologicalSortError("edges must be an iterable of pairs, not a string")
    validated: list[Edge] = []
    for edge in edges:
        if not isinstance(edge, tuple) or len(edge) != 2:
            raise TopologicalSortError(f"edge must be a (before, after) tuple: {edge!r}")
        for endpoint in edge:
            if not isinstance(endpoint, str):
                raise TopologicalSortError(f"edge endpoints must be strings: {edge!r}")
            if endpoint not in known:
                raise TopologicalSortError(f"edge references unknown node {endpoint!r}")
        validated.append(edge)
    return validated


def _find_cycle(unresolved: tuple[str, ...], successors: dict[str, set[str]]) -> tuple[str, ...]:
    """Return one cycle among ``unresolved`` as a closed path.

    After Kahn's algorithm stalls, every unresolved node has an unresolved
    predecessor, so walking smallest predecessors must revisit a node.
    """
    remaining = set(unresolved)
    predecessors: dict[str, list[str]] = {node: [] for node in unresolved}
    for source in unresolved:
        for target in successors[source]:
            if target in remaining:
                predecessors[target].append(source)

    walk: list[str] = []
    position: dict[str, int] = {}
    node = unresolved[0]
    while node not in position:
        position[node] = len(walk)
        walk.append(node)
        node = min(predecessors[node])

    cycle = walk[position[node]:]
    cycle.reverse()
    start = cycle.index(min(cycle))
    cycle = cycle[start:] + cycle[:start]
    return (*cycle, cycle[0])
