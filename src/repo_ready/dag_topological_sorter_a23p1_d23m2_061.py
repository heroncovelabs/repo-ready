"""Deterministic Kahn topological sort over named nodes with explicit cycle reporting.

``topological_sort`` takes a node -> dependencies mapping.  Every node named as
a key or as a dependency takes part, and dependencies are ordered before the
nodes that need them.  Among the nodes ready at any step, the lexicographically
smallest (by Unicode code point) is emitted first, so the result depends only on
the graph, never on mapping or iteration order.

Cycles do not raise: the ``SortResult`` lists what could be ordered, what could
not (``unsorted``), and one ``Cycle`` per strongly connected component that
contains a cycle, including a node that depends on itself.
``require_topological_order`` is the strict variant which raises ``CycleError``.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Cycle:
    """A group of mutually dependent nodes.

    ``members`` is the sorted strongly connected component.  ``path`` is a
    shortest cycle through its smallest member: it starts and ends with that
    node, and each node depends on the one after it.
    """

    members: tuple[str, ...]
    path: tuple[str, ...]


@dataclass(frozen=True)
class SortResult:
    """Outcome of a topological sort.

    ``order`` holds every node that could be scheduled.  ``unsorted`` holds, in
    sorted order, the nodes that are in a cycle or depend on one.
    """

    order: tuple[str, ...]
    unsorted: tuple[str, ...]
    cycles: tuple[Cycle, ...]

    @property
    def is_acyclic(self) -> bool:
        """True when every node was ordered."""
        return not self.unsorted


class CycleError(ValueError):
    """Raised when a complete order is required but the graph has cycles."""

    def __init__(self, cycles: tuple[Cycle, ...]) -> None:
        self.cycles = cycles
        paths = "; ".join(" -> ".join(map(repr, cycle.path)) for cycle in cycles)
        super().__init__(f"dependency cycle detected: {paths}")


def topological_sort(dependencies: Mapping[str, Iterable[str]]) -> SortResult:
    """Sort the nodes of ``dependencies`` (node -> nodes it depends on).

    Repeated dependencies count once.  Raises ``TypeError`` if a node name is
    not a string or a dependency list is a bare string or bytes, and
    ``ValueError`` if a node name is empty.
    """
    graph = _normalize(dependencies)
    dependents: dict[str, list[str]] = {node: [] for node in graph}
    for node, deps in graph.items():
        for dep in deps:
            dependents[dep].append(node)

    pending = {node: len(deps) for node, deps in graph.items()}
    ready = [node for node, count in pending.items() if not count]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for dependent in dependents[node]:
            pending[dependent] -= 1
            if not pending[dependent]:
                heapq.heappush(ready, dependent)

    unsorted = tuple(sorted(node for node, count in pending.items() if count))
    return SortResult(order=tuple(order), unsorted=unsorted, cycles=_find_cycles(graph))


def require_topological_order(dependencies: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return the complete order of ``dependencies`` or raise ``CycleError``.

    Input errors are those of :func:`topological_sort`.
    """
    result = topological_sort(dependencies)
    if result.cycles:
        raise CycleError(result.cycles)
    return result.order


def _normalize(dependencies: Mapping[str, Iterable[str]]) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for node, deps in dependencies.items():
        _check_name(node)
        if isinstance(deps, (str, bytes)):
            raise TypeError("dependencies must be an iterable of node names, not a string or bytes")
        edges = graph.setdefault(node, set())
        for dep in deps:
            _check_name(dep)
            graph.setdefault(dep, set())
            edges.add(dep)
    return graph


def _check_name(name: object) -> None:
    if not isinstance(name, str):
        raise TypeError("node names must be strings")
    if not name:
        raise ValueError("node names must be non-empty")


def _find_cycles(graph: dict[str, set[str]]) -> tuple[Cycle, ...]:
    """Return the cyclic strongly connected components (iterative Tarjan)."""
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[Cycle] = []

    for start in graph:
        if start in index:
            continue
        work = [(start, iter(graph[start]))]
        index[start] = lowlink[start] = len(index)
        stack.append(start)
        on_stack.add(start)
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                if child not in index:
                    index[child] = lowlink[child] = len(index)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(graph[child])))
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                component: set[str] = set()
                while node not in component:
                    member = stack.pop()
                    on_stack.remove(member)
                    component.add(member)
                if len(component) > 1 or node in graph[node]:
                    members = tuple(sorted(component))
                    cycles.append(Cycle(members, _cycle_path(graph, component, members[0])))
    return tuple(sorted(cycles))


def _cycle_path(graph: dict[str, set[str]], component: set[str], start: str) -> tuple[str, ...]:
    """Breadth-first search for a shortest cycle from ``start`` inside its component."""
    parent: dict[str, str] = {}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for dep in sorted(graph[node] & component):
            if dep == start:
                path = [node]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                return (*reversed(path), start)
            if dep not in parent:
                parent[dep] = node
                queue.append(dep)
    raise AssertionError("a cyclic component always leads back to its start")
