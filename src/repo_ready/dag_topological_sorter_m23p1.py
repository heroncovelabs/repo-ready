"""Deterministic Kahn topological sorting over named nodes.

:func:`topological_sort` orders nodes so that for every edge ``(before,
after)`` the ``before`` node comes first.  Whenever several nodes are ready at
the same time the lexicographically smallest name is emitted first, so the
output depends only on the graph, never on input order.

If the graph contains a cycle, :class:`CycleError` is raised.  It carries the
nodes that could be ordered, the nodes that could not, and one concrete cycle
(chosen deterministically) such as ``("a", "b", "a")``.  Malformed input
raises :class:`TopologicalSortError`.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable


class TopologicalSortError(ValueError):
    """Raised for malformed nodes or edges."""


class CycleError(TopologicalSortError):
    """Raised when the graph is not acyclic.

    ``cycle`` starts and ends with the same node and follows edge direction,
    beginning at the smallest node name on the cycle.
    """

    def __init__(
        self,
        cycle: tuple[str, ...],
        ordered: tuple[str, ...],
        remaining: tuple[str, ...],
    ) -> None:
        self.cycle = cycle
        self.ordered = ordered
        self.remaining = remaining
        super().__init__(f"graph contains a cycle: {' -> '.join(cycle)}")


def topological_sort(
    edges: Iterable[tuple[str, str]], nodes: Iterable[str] = ()
) -> tuple[str, ...]:
    """Return all nodes in topological order with lexicographic tie-breaking.

    ``edges`` are ``(before, after)`` pairs; their endpoints are nodes
    implicitly.  ``nodes`` adds nodes that may have no edges.  Duplicate
    nodes and edges are ignored.
    """
    successors: dict[str, set[str]] = {}
    for node in nodes:
        successors.setdefault(_validate_name(node), set())
    for edge in edges:
        before, after = _validate_edge(edge)
        successors.setdefault(before, set()).add(after)
        successors.setdefault(after, set())

    in_degree = dict.fromkeys(successors, 0)
    for targets in successors.values():
        for target in targets:
            in_degree[target] += 1

    ready = [node for node, degree in in_degree.items() if degree == 0]
    heapq.heapify(ready)
    ordered: list[str] = []
    while ready:
        node = heapq.heappop(ready)
        ordered.append(node)
        for target in successors[node]:
            in_degree[target] -= 1
            if in_degree[target] == 0:
                heapq.heappush(ready, target)

    if len(ordered) < len(successors):
        remaining = sorted(node for node, degree in in_degree.items() if degree)
        raise CycleError(
            _find_cycle(successors, remaining), tuple(ordered), tuple(remaining)
        )
    return tuple(ordered)


def _validate_name(name: object) -> str:
    if not isinstance(name, str):
        raise TopologicalSortError(
            f"node names must be strings, got {type(name).__name__}"
        )
    if not name.strip():
        raise TopologicalSortError("node names must be non-empty")
    return name


def _validate_edge(edge: object) -> tuple[str, str]:
    if not isinstance(edge, tuple) or len(edge) != 2:
        raise TopologicalSortError(
            f"edges must be (before, after) tuples, got {edge!r}"
        )
    return _validate_name(edge[0]), _validate_name(edge[1])


def _find_cycle(
    successors: dict[str, set[str]], remaining: list[str]
) -> tuple[str, ...]:
    """Return one cycle among ``remaining`` nodes, chosen deterministically.

    Every remaining node has a predecessor that is also remaining, so walking
    backwards from the smallest one along the smallest remaining predecessor
    must revisit a node; the revisited loop is a cycle.
    """
    pending = set(remaining)
    predecessors: dict[str, list[str]] = {node: [] for node in remaining}
    for source in remaining:
        for target in successors[source]:
            if target in pending:
                predecessors[target].append(source)

    walk: list[str] = []
    position: dict[str, int] = {}
    node = remaining[0]
    while node not in position:
        position[node] = len(walk)
        walk.append(node)
        node = min(predecessors[node])

    loop = walk[position[node] :]
    loop.reverse()
    start = loop.index(min(loop))
    loop = loop[start:] + loop[:start]
    return (*loop, loop[0])
