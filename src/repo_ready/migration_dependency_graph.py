"""Order modernization tasks so every module is migrated after its dependencies.

``plan_migration`` takes a module -> imported modules mapping (for example the
``imports`` entry of :func:`repo_ready.dependency_graph.build_internal_import_graph`)
and treats each module as one migration task that depends on the modules it
imports.  Every module named as a key or as an import becomes a task; a module
importing itself is ignored.

The resulting ``MigrationPlan`` reports:

- ``order``: a topological order of every schedulable task, dependencies first;
- ``waves``: the same tasks grouped by depth, so each wave only depends on
  earlier waves and its tasks can be migrated in parallel;
- ``cycles``: circular migration blockers, each a strongly connected
  component of more than one module;
- ``blocked``: modules that cannot be scheduled because they sit in a cycle
  or depend, directly or transitively, on one;
- ``blocked_by``: each blocked module mapped to the cycles it is waiting on,
  so a blocker can be traced back to the circular imports to break first.

Ties are broken by module name and every tuple is sorted, so the plan depends
only on the graph, never on mapping or iteration order.
``plan_migration_for_tree`` builds the import graph of a source tree and plans
it in one call.
"""

from __future__ import annotations

import heapq
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from .dependency_graph import build_internal_import_graph


@dataclass(frozen=True)
class MigrationPlan:
    """Topological migration schedule plus the circular blockers preventing a full one."""

    order: tuple[str, ...]
    waves: tuple[tuple[str, ...], ...]
    cycles: tuple[tuple[str, ...], ...]
    blocked: tuple[str, ...]
    blocked_by: dict[str, tuple[tuple[str, ...], ...]] = field(hash=False)

    @property
    def is_acyclic(self) -> bool:
        """True when every task could be scheduled."""
        return not self.blocked


def plan_migration(imports: Mapping[str, Iterable[str]]) -> MigrationPlan:
    """Return the migration plan for ``imports`` (module -> modules it imports).

    Raises ``TypeError`` if a module name is not a string or a dependency list
    is a bare string, and ``ValueError`` if a module name is empty.
    """
    graph = _normalize(imports)
    dependents: dict[str, set[str]] = {module: set() for module in graph}
    for module, deps in graph.items():
        for dep in deps:
            dependents[dep].add(module)

    pending = {module: len(deps) for module, deps in graph.items()}
    depth: dict[str, int] = {}
    ready = [module for module, count in pending.items() if count == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        module = heapq.heappop(ready)
        order.append(module)
        depth[module] = max((depth[dep] + 1 for dep in graph[module]), default=0)
        for dependent in dependents[module]:
            pending[dependent] -= 1
            if pending[dependent] == 0:
                heapq.heappush(ready, dependent)

    waves: list[list[str]] = [[] for _ in range(max(depth.values(), default=-1) + 1)]
    for module in order:
        waves[depth[module]].append(module)

    cycles = _find_cycles(graph)
    return MigrationPlan(
        order=tuple(order),
        waves=tuple(tuple(sorted(wave)) for wave in waves),
        cycles=cycles,
        blocked=tuple(sorted(set(graph) - depth.keys())),
        blocked_by=_blockers(cycles, dependents),
    )


def plan_migration_for_tree(root: str | os.PathLike[str], *, package_dir: str = "src") -> MigrationPlan:
    """Plan the migration of the internal Python modules under ``root / package_dir``.

    Errors are those of :func:`repo_ready.dependency_graph.build_internal_import_graph`.
    """
    return plan_migration(build_internal_import_graph(root, package_dir=package_dir)["imports"])


def _normalize(imports: Mapping[str, Iterable[str]]) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for module, deps in imports.items():
        _check_name(module)
        if isinstance(deps, str):
            raise TypeError("dependencies must be an iterable of module names, not a string")
        graph.setdefault(module, set())
        for dep in deps:
            _check_name(dep)
            graph.setdefault(dep, set())
            if dep != module:
                graph[module].add(dep)
    return graph


def _check_name(name: object) -> None:
    if not isinstance(name, str):
        raise TypeError("module names must be strings")
    if not name:
        raise ValueError("module names must be non-empty")


def _blockers(
    cycles: tuple[tuple[str, ...], ...], dependents: dict[str, set[str]]
) -> dict[str, tuple[tuple[str, ...], ...]]:
    """Map every module in or downstream of a cycle to the sorted cycles blocking it."""
    found: dict[str, list[tuple[str, ...]]] = {}
    for cycle in cycles:
        reached = set(cycle)
        frontier = list(cycle)
        while frontier:
            for dependent in dependents[frontier.pop()]:
                if dependent not in reached:
                    reached.add(dependent)
                    frontier.append(dependent)
        for module in reached:
            found.setdefault(module, []).append(cycle)
    return {module: tuple(found[module]) for module in sorted(found)}


def _find_cycles(graph: dict[str, set[str]]) -> tuple[tuple[str, ...], ...]:
    """Return the strongly connected components with more than one module (iterative Tarjan)."""
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[tuple[str, ...]] = []

    for start in sorted(graph):
        if start in index:
            continue
        index[start] = lowlink[start] = len(index)
        stack.append(start)
        on_stack.add(start)
        work = [(start, iter(sorted(graph[start])))]
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                if child not in index:
                    index[child] = lowlink[child] = len(index)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(graph[child]))))
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1:
                    cycles.append(tuple(sorted(component)))
    return tuple(sorted(cycles))
