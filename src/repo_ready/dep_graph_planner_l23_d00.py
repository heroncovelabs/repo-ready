"""Cycle detection, execution waves and change impact for import graphs.

All functions take an adjacency mapping ``{module: dependencies}`` (or a
:class:`DependencyGraph`) and return results that depend only on the set of
edges, never on input order:

* ``find_cycles`` lists strongly connected components that form cycles,
  each sorted, the list sorted.
* ``plan_waves`` partitions modules with Kahn's algorithm so every module
  comes after its dependencies; a cycle is scheduled as one unit.
* ``impacted_modules`` returns changed modules plus all transitive
  dependents - exactly the modules that must be re-checked.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from repo_ready.dep_graph_ast_l23_d00 import DependencyGraph, normalize_path

Adjacency = Mapping[str, Iterable[str]]


def find_cycles(adjacency: Adjacency) -> list[list[str]]:
    """Return canonical cycles: SCCs with several modules or a self-loop."""
    graph = _normalize(adjacency)
    return sorted(
        component
        for component in _strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    )


def plan_waves(adjacency: Adjacency) -> list[list[str]]:
    """Partition modules into waves; each wave depends only on earlier ones.

    Uses Kahn's algorithm on the graph of strongly connected components, so
    members of a cycle land together in one wave instead of being dropped.
    Modules within a wave are sorted lexicographically.
    """
    graph = _normalize(adjacency)
    components = _strongly_connected_components(graph)
    component_of = {module: index for index, members in enumerate(components) for module in members}

    pending = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for module, dependencies in graph.items():
        source = component_of[module]
        for dependency in dependencies:
            target = component_of[dependency]
            if target != source and source not in dependents[target]:
                dependents[target].add(source)
                pending[source] += 1

    waves: list[list[str]] = []
    ready = [index for index, count in enumerate(pending) if count == 0]
    while ready:
        waves.append(sorted(module for index in ready for module in components[index]))
        next_ready = []
        for index in ready:
            for dependent in dependents[index]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def impacted_modules(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return changed modules and their transitive dependents, sorted.

    Paths that do not map to a module in ``graph`` are ignored.
    """
    path_to_module = {path: module for module, path in graph.modules.items()}
    reverse: dict[str, set[str]] = {module: set() for module in graph.modules}
    for module, dependencies in graph.edges.items():
        for dependency in dependencies:
            reverse.setdefault(dependency, set()).add(module)

    frontier = [path_to_module[p] for p in map(normalize_path, changed_paths) if p in path_to_module]
    impacted = set(frontier)
    while frontier:
        module = frontier.pop()
        for dependent in reverse.get(module, ()):
            if dependent not in impacted:
                impacted.add(dependent)
                frontier.append(dependent)
    return sorted(impacted)


def summarize(graph: DependencyGraph, changed_paths: Iterable[str] = ()) -> dict[str, Any]:
    """Return a JSON-ready summary of ``graph`` and the impact of a change.

    ``impacted_waves`` is the wave plan restricted to ``impacted_modules``.
    """
    adjacency = _normalize({**{module: () for module in graph.modules}, **graph.edges})
    impacted = impacted_modules(graph, changed_paths)
    impacted_set = set(impacted)
    impacted_graph = {module: adjacency[module] & impacted_set for module in impacted}
    return {
        "node_count": len(adjacency),
        "edge_count": sum(len(dependencies) for dependencies in adjacency.values()),
        "cycles": find_cycles(adjacency),
        "waves": plan_waves(adjacency),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(impacted_graph),
        "errors": dict(sorted(graph.errors.items())),
    }


def summary_to_json(summary: Mapping[str, Any]) -> str:
    """Serialize ``summary`` as stable, indented JSON ending in a newline."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _normalize(adjacency: Adjacency) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for module, dependencies in adjacency.items():
        graph.setdefault(module, set()).update(dependencies)
        for dependency in dependencies:
            graph.setdefault(dependency, set())
    return graph


def _strongly_connected_components(graph: Mapping[str, set[str]]) -> list[list[str]]:
    """Iterative Tarjan; each component is returned sorted."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    def visit(module: str) -> None:
        index[module] = low[module] = len(index)
        stack.append(module)
        on_stack.add(module)

    for root in sorted(graph):
        if root in index:
            continue
        visit(root)
        work = [(root, iter(sorted(graph[root])))]
        while work:
            module, neighbours = work[-1]
            descended = False
            for neighbour in neighbours:
                if neighbour not in index:
                    visit(neighbour)
                    work.append((neighbour, iter(sorted(graph[neighbour]))))
                    descended = True
                    break
                if neighbour in on_stack:
                    low[module] = min(low[module], index[neighbour])
            if descended:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[module])
            if low[module] == index[module]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == module:
                        break
                components.append(sorted(component))
    return components
