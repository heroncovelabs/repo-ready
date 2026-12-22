"""Deterministic Kahn topological sorting over named nodes.

Edges are ``(before, after)`` pairs: ``before`` must come first.  Whenever
several nodes are ready, the lexicographically smallest name is emitted, so the
result depends only on the graph, never on input order.  A cyclic graph raises
:class:`CycleError` carrying an explicit cycle.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable


class DagError(ValueError):
    """Raised for malformed graph input."""


class CycleError(DagError):
    """Raised when the graph contains a cycle.

    ``cycle`` lists the nodes of one cycle with the first node repeated at the
    end (e.g. ``["a", "b", "a"]``).  ``remaining`` lists, sorted, every node
    that could not be ordered.
    """

    def __init__(self, cycle: list[str], remaining: list[str]) -> None:
        super().__init__("cycle detected: " + " -> ".join(cycle))
        self.cycle = cycle
        self.remaining = remaining


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str) or not name:
        raise DagError(f"{what} must be a non-empty string: {name!r}")
    return name


def _find_cycle(remaining: set[str], succ: dict[str, set[str]]) -> list[str]:
    """Return one cycle inside ``remaining`` (every node has a predecessor there)."""
    state: dict[str, int] = {}  # 1 = on stack, 2 = done
    for start in sorted(remaining):
        if start in state:
            continue
        path: list[str] = [start]
        iters = [iter(sorted(n for n in succ[start] if n in remaining))]
        state[start] = 1
        while path:
            nxt = next(iters[-1], None)
            if nxt is None:
                state[path.pop()] = 2
                iters.pop()
                continue
            if state.get(nxt) == 1:
                return path[path.index(nxt):] + [nxt]
            if nxt not in state:
                state[nxt] = 1
                path.append(nxt)
                iters.append(iter(sorted(n for n in succ[nxt] if n in remaining)))
    raise DagError("internal error: no cycle found")  # pragma: no cover


def topological_sort(
    nodes: Iterable[str], edges: Iterable[tuple[str, str]] = ()
) -> list[str]:
    """Return nodes in Kahn order with lexicographic tie-breaking.

    Nodes named only in ``edges`` are included.  Duplicate nodes and edges are
    ignored.  Raises :class:`DagError` for non-string/empty names or malformed
    edges, and :class:`CycleError` (including self-loops) for cycles.
    """
    succ: dict[str, set[str]] = {}
    for node in nodes:
        succ.setdefault(_check_name(node, "node"), set())
    for edge in edges:
        if not isinstance(edge, tuple) or len(edge) != 2:
            raise DagError(f"edge must be a (before, after) tuple: {edge!r}")
        before = _check_name(edge[0], "edge endpoint")
        after = _check_name(edge[1], "edge endpoint")
        succ.setdefault(before, set()).add(after)
        succ.setdefault(after, set())

    indegree = {n: 0 for n in succ}
    for targets in succ.values():
        for t in targets:
            indegree[t] += 1

    ready = [n for n, d in indegree.items() if d == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for t in succ[node]:
            indegree[t] -= 1
            if indegree[t] == 0:
                heapq.heappush(ready, t)

    if len(order) != len(succ):
        remaining = {n for n, d in indegree.items() if d > 0}
        raise CycleError(_find_cycle(remaining, succ), sorted(remaining))
    return order
