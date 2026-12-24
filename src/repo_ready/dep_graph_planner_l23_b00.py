"""Cycle detection, execution waves and change impact for module graphs.

Graphs are adjacency mappings from a module to the modules it depends on, as
produced by ``dep_graph_ast_l23_b00.build_dependency_graph``.

* ``find_cycles`` returns the strongly connected components that form import
  cycles (iterative Tarjan), each sorted, in sorted order.
* ``plan_waves`` partitions modules into Kahn topological waves: every module
  appears in a later wave than all of its dependencies.  Members of a cycle
  cannot be ordered among themselves, so each cycle is scheduled as a unit in
  a single wave.  Modules inside a wave are sorted lexicographically.
* ``impacted_modules`` returns the minimal set of modules affected by a list
  of changed files: the changed modules plus everything that transitively
  imports them.
* ``summarize`` and ``summary_to_json`` combine the above into a structured,
  deterministic report.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from repo_ready.dep_graph_ast_l23_b00 import DependencyGraph

Adjacency = Mapping[str, Iterable[str]]


def find_cycles(edges: Adjacency) -> list[list[str]]:
    """Return import cycles as sorted member lists, sorted canonically.

    A cycle is a strongly connected component with more than one module or a
    module that imports itself.
    """
    adjacency = _normalize(edges)
    return sorted(
        sorted(component)
        for component in _strongly_connected_components(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    )


def plan_waves(edges: Adjacency) -> list[list[str]]:
    """Partition all modules into dependency-ordered waves (dependencies first)."""
    adjacency = _normalize(edges)
    components = _strongly_connected_components(adjacency)
    component_of = {node: index for index, members in enumerate(components) for node in members}

    dependents: dict[int, set[int]] = {index: set() for index in range(len(components))}
    pending: dict[int, int] = {}
    for index, members in enumerate(components):
        dependencies = {component_of[target] for node in members for target in adjacency[node]} - {index}
        pending[index] = len(dependencies)
        for dependency in dependencies:
            dependents[dependency].add(index)

    ready = [index for index, count in pending.items() if count == 0]
    waves: list[list[str]] = []
    while ready:
        waves.append(sorted(node for index in ready for node in components[index]))
        next_ready = []
        for index in ready:
            for dependent in dependents[index]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def impacted_modules(graph: DependencyGraph, changed_paths: Sequence[str]) -> list[str]:
    """Return the sorted modules affected by ``changed_paths``.

    A module is impacted when its own file changed or when it transitively
    imports a changed module.  Paths that do not belong to the graph are
    ignored.
    """
    importers: dict[str, set[str]] = {module: set() for module in graph.edges}
    for module, dependencies in graph.edges.items():
        for dependency in dependencies:
            importers.setdefault(dependency, set()).add(module)

    seeds = {module for module in map(graph.module_for_path, changed_paths) if module is not None}
    impacted = set(seeds)
    queue = deque(sorted(seeds))
    while queue:
        for importer in sorted(importers.get(queue.popleft(), ())):
            if importer not in impacted:
                impacted.add(importer)
                queue.append(importer)
    return sorted(impacted)


def summarize(graph: DependencyGraph, changed_paths: Sequence[str] = ()) -> dict[str, Any]:
    """Return a deterministic summary of ``graph`` and the impact of ``changed_paths``.

    ``impacted_waves`` restricts the wave plan to the impacted modules, which
    is the minimal ordered re-execution plan for the change.
    """
    impacted = impacted_modules(graph, changed_paths)
    impacted_set = set(impacted)
    return {
        "node_count": len(graph.edges),
        "edge_count": sum(len(dependencies) for dependencies in graph.edges.values()),
        "cycles": find_cycles(graph.edges),
        "waves": plan_waves(graph.edges),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(
            {module: [d for d in graph.edges[module] if d in impacted_set] for module in impacted}
        ),
        "parse_errors": dict(sorted(graph.parse_errors.items())),
    }


def summary_to_json(summary: Mapping[str, Any]) -> str:
    """Serialize ``summary`` as stable, sorted-key JSON with a trailing newline."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _normalize(edges: Adjacency) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = {}
    for source, targets in edges.items():
        adjacency.setdefault(source, set())
        for target in targets:
            adjacency[source].add(target)
            adjacency.setdefault(target, set())
    return adjacency


def _strongly_connected_components(adjacency: Mapping[str, set[str]]) -> list[list[str]]:
    """Iterative Tarjan over nodes and neighbours in sorted order."""
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    for root in sorted(adjacency):
        if root in index_of:
            continue
        work = [(root, iter(sorted(adjacency[root])))]
        index_of[root] = lowlink[root] = len(index_of)
        stack.append(root)
        on_stack.add(root)
        while work:
            node, neighbours = work[-1]
            advanced = False
            for neighbour in neighbours:
                if neighbour not in index_of:
                    index_of[neighbour] = lowlink[neighbour] = len(index_of)
                    stack.append(neighbour)
                    on_stack.add(neighbour)
                    work.append((neighbour, iter(sorted(adjacency[neighbour]))))
                    advanced = True
                    break
                if neighbour in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[neighbour])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index_of[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
    return components
