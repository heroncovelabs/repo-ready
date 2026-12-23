"""Deterministic Kahn topological sorting over named nodes.

``topological_sort`` takes a mapping from each node name to the names it
depends on (its prerequisites) and returns every node ordered so that each
node appears after all of its prerequisites.  Whenever several nodes are ready
at the same time, the lexicographically smallest one is emitted first, so the
result depends only on the graph's contents and never on dictionary insertion
order.

Node names must be non-empty strings.  Nodes that only appear as prerequisites
are included in the result.  When the graph contains a dependency cycle,
``CycleError`` is raised; it carries one explicit cycle as a closed path, such
as ``("a", "b", "a")`` meaning ``a`` depends on ``b`` and ``b`` depends on
``a``.  Invalid input raises ``TypeError`` or ``ValueError`` before any sorting
happens.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping

__all__ = ["CycleError", "topological_sort"]


class CycleError(ValueError):
    """Raised when the dependency graph contains a cycle.

    ``cycle`` is a closed path of node names: each name depends on the next one
    and the last name repeats the first.  A self-dependency is reported as
    ``(name, name)``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle: tuple[str, ...] = cycle
        super().__init__("dependency cycle detected: " + " -> ".join(cycle))


def _validate_name(name: object) -> str:
    if not isinstance(name, str):
        raise TypeError(f"node names must be str, got {type(name).__name__}")
    if not name:
        raise ValueError("node names must be non-empty strings")
    return name


def _find_cycle(deps: Mapping[str, set[str]], remaining: set[str]) -> tuple[str, ...]:
    """Return one explicit cycle among ``remaining`` nodes, chosen deterministically.

    Every node left over by Kahn's algorithm has at least one unprocessed
    prerequisite, so following the smallest such prerequisite must eventually
    revisit a node.  The walk starts from the smallest remaining node.
    """
    start = min(remaining)
    path: list[str] = [start]
    position: dict[str, int] = {start: 0}
    current = start
    while True:
        nxt = min(dep for dep in deps[current] if dep in remaining)
        if nxt in position:
            return tuple(path[position[nxt]:] + [nxt])
        position[nxt] = len(path)
        path.append(nxt)
        current = nxt


def topological_sort(graph: Mapping[str, Iterable[str]]) -> list[str]:
    """Return the nodes of ``graph`` in dependency order using Kahn's algorithm.

    ``graph`` maps each node to an iterable of the node names it depends on.
    Every prerequisite must be a non-empty string, and it is included in the
    result even when it has no entry of its own.  Among ready nodes, the
    lexicographically smallest is always emitted first.

    Raises:
        TypeError: ``graph`` is not a mapping, a node name is not a ``str``, or
            a dependency collection is a ``str``/``bytes`` value or not iterable.
        ValueError: a node name is empty.
        CycleError: the graph contains a dependency cycle (including a
            self-dependency).
    """
    if not isinstance(graph, Mapping):
        raise TypeError(f"graph must be a mapping, got {type(graph).__name__}")

    deps: dict[str, set[str]] = {}
    for node, prerequisites in graph.items():
        name = _validate_name(node)
        if isinstance(prerequisites, (str, bytes)) or not isinstance(prerequisites, Iterable):
            raise TypeError(
                f"dependencies of {name!r} must be an iterable of node names, "
                f"got {type(prerequisites).__name__}"
            )
        deps.setdefault(name, set()).update(_validate_name(dep) for dep in prerequisites)
        for dep in deps[name]:
            deps.setdefault(dep, set())

    dependents: dict[str, set[str]] = {name: set() for name in deps}
    indegree: dict[str, int] = {}
    for name, prerequisites in deps.items():
        indegree[name] = len(prerequisites)
        for dep in prerequisites:
            dependents[dep].add(name)

    ready = [name for name, count in indegree.items() if count == 0]
    heapq.heapify(ready)

    order: list[str] = []
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        for dependent in dependents[name]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, dependent)

    if len(order) != len(deps):
        emitted = set(order)
        remaining = set(deps) - emitted
        raise CycleError(_find_cycle(deps, remaining))
    return order
