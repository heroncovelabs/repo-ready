"""Deterministic Kahn topological sorting over named nodes.

A graph is a mapping from a node name to the names of its successors: an
entry ``{"a": ["b"]}`` means ``a`` must come before ``b``.  Nodes that only
appear as successors are added implicitly, and duplicate edges are ignored.

:func:`topological_sort` runs Kahn's algorithm and, whenever several nodes are
ready at once, emits the lexicographically smallest name first, so the result
is identical for every insertion order of the input.  If the graph contains a
cycle, :class:`CycleError` is raised carrying one concrete cycle (rotated so
that its smallest node comes first) and the sorted set of unsortable nodes.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping


class TopologicalSortError(ValueError):
    """Base class for all errors raised by this module."""


class InvalidGraphError(TopologicalSortError):
    """Raised when the graph is not a mapping of names to successor names."""


class CycleError(TopologicalSortError):
    """Raised when the graph contains at least one cycle.

    ``cycle`` lists the nodes of one cycle in edge order and repeats the first
    node at the end, e.g. ``("a", "b", "a")``.  ``remaining`` holds every node
    that could not be sorted, in lexicographical order.
    """

    def __init__(self, cycle: tuple[str, ...], remaining: tuple[str, ...]) -> None:
        self.cycle = cycle
        self.remaining = remaining
        super().__init__(f"graph contains a cycle: {' -> '.join(cycle)}")


def _validate_name(name: object, context: str) -> str:
    if not isinstance(name, str):
        raise InvalidGraphError(
            f"{context} must be a string, got {type(name).__name__}"
        )
    if not name.strip():
        raise InvalidGraphError(f"{context} must be a non-empty string")
    return name


def _build_successors(graph: Mapping[str, Iterable[str]]) -> dict[str, set[str]]:
    """Validate ``graph`` and return a complete node -> successor-set map."""
    if not isinstance(graph, Mapping):
        raise InvalidGraphError(
            f"graph must be a mapping, got {type(graph).__name__}"
        )
    successors: dict[str, set[str]] = {}
    for node, targets in graph.items():
        _validate_name(node, "node name")
        if isinstance(targets, (str, bytes)) or not isinstance(targets, Iterable):
            raise InvalidGraphError(
                f"successors of {node!r} must be an iterable of names, "
                f"got {type(targets).__name__}"
            )
        successors.setdefault(node, set())
        for target in targets:
            _validate_name(target, f"successor of {node!r}")
            successors[node].add(target)
            successors.setdefault(target, set())
    return successors


def _find_cycle(
    successors: Mapping[str, set[str]], remaining: set[str]
) -> tuple[str, ...]:
    """Return one cycle among ``remaining`` nodes, smallest node first.

    Every node left over by Kahn's algorithm has a predecessor that is also
    left over, so walking predecessors from any of them must revisit a node.
    """
    predecessors: dict[str, list[str]] = {node: [] for node in remaining}
    for node in remaining:
        for target in successors[node]:
            if target in remaining:
                predecessors[target].append(node)

    path: list[str] = []
    position: dict[str, int] = {}
    node = min(remaining)
    while node not in position:
        position[node] = len(path)
        path.append(node)
        node = min(predecessors[node])
    loop = path[position[node]:]
    loop.reverse()
    start = loop.index(min(loop))
    ordered = loop[start:] + loop[:start]
    return (*ordered, ordered[0])


def topological_sort(graph: Mapping[str, Iterable[str]]) -> list[str]:
    """Return the nodes of ``graph`` in deterministic topological order.

    Ties between ready nodes are broken lexicographically.  Raises
    :class:`InvalidGraphError` for malformed input and :class:`CycleError`
    if no topological order exists.
    """
    successors = _build_successors(graph)
    in_degree = {node: 0 for node in successors}
    for targets in successors.values():
        for target in targets:
            in_degree[target] += 1

    ready = [node for node, degree in in_degree.items() if degree == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for target in successors[node]:
            in_degree[target] -= 1
            if in_degree[target] == 0:
                heapq.heappush(ready, target)

    if len(order) < len(successors):
        remaining = set(successors) - set(order)
        raise CycleError(_find_cycle(successors, remaining), tuple(sorted(remaining)))
    return order
