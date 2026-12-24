"""Cycle detection, execution wave planning and impact queries for import graphs.

Graphs are mappings of module name to the modules it depends on, such as
``DependencyGraph.edges`` from :mod:`repo_ready.dep_graph_ast_l23_b00`.  Every
module named as a key or as a dependency is a node.

``find_cycles`` returns the strongly connected components that form import
cycles.  ``plan_waves`` partitions the graph with Kahn's algorithm into waves
where each module only depends on modules of earlier waves; the members of a
cycle cannot be ordered and therefore share one wave.  ``impacted_modules``
returns the changed modules plus everything that transitively depends on
them.  All lists are sorted lexicographically, so results are deterministic.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_b00 import DependencyGraph, normalize_path

Graph = Mapping[str, Iterable[str]]


def _normalize(graph: Graph) -> dict[str, set[str]]:
    nodes: dict[str, set[str]] = {}
    for module, dependencies in graph.items():
        nodes.setdefault(module, set()).update(dependencies)
        for dependency in nodes[module]:
            nodes.setdefault(dependency, set())
    return nodes


def _strongly_connected_components(nodes: Mapping[str, set[str]]) -> list[list[str]]:
    """Iterative Tarjan's algorithm; each component is returned sorted."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    def visit(node: str) -> None:
        index[node] = low[node] = len(index)
        stack.append(node)
        on_stack.add(node)

    for root in sorted(nodes):
        if root in index:
            continue
        visit(root)
        work = [(root, iter(sorted(nodes[root])))]
        while work:
            node, children = work[-1]
            for child in children:
                if child not in index:
                    visit(child)
                    work.append((child, iter(sorted(nodes[child]))))
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            else:
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index[node]:
                    component = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        component.append(member)
                        if member == node:
                            break
                    components.append(sorted(component))
    return components


def find_cycles(graph: Graph) -> list[list[str]]:
    """Return the import cycles of ``graph`` as sorted lists, in sorted order.

    A cycle is a strongly connected component of several modules or a single
    module that depends on itself.
    """
    nodes = _normalize(graph)
    cycles = [
        component
        for component in _strongly_connected_components(nodes)
        if len(component) > 1 or component[0] in nodes[component[0]]
    ]
    return sorted(cycles)


def plan_waves(graph: Graph) -> list[list[str]]:
    """Partition ``graph`` into waves so dependencies always run in an earlier wave.

    Strongly connected components are condensed first and then layered with
    Kahn's algorithm, so the members of a cycle share one wave.  Each wave is
    sorted lexicographically.
    """
    nodes = _normalize(graph)
    components = _strongly_connected_components(nodes)
    component_of = {member: i for i, component in enumerate(components) for member in component}

    remaining = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for module, dependencies in nodes.items():
        source = component_of[module]
        for target in {component_of[dependency] for dependency in dependencies} - {source}:
            if source not in dependents[target]:
                dependents[target].add(source)
                remaining[source] += 1

    waves: list[list[str]] = []
    ready = [i for i, count in enumerate(remaining) if count == 0]
    while ready:
        waves.append(sorted(member for i in ready for member in components[i]))
        next_ready = []
        for i in ready:
            for dependent in dependents[i]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def modules_for_paths(modules: Mapping[str, str], changed_paths: Iterable[str]) -> list[str]:
    """Return the sorted modules whose file path is in ``changed_paths``; others are ignored."""
    by_path = {normalize_path(path): module for module, path in modules.items()}
    changed = {normalize_path(path) for path in changed_paths}
    return sorted(by_path[path] for path in changed if path in by_path)


def impacted_modules(graph: Graph, changed_modules: Iterable[str]) -> list[str]:
    """Return the changed modules and every module transitively depending on them, sorted."""
    nodes = _normalize(graph)
    dependents: dict[str, set[str]] = {module: set() for module in nodes}
    for module, dependencies in nodes.items():
        for dependency in dependencies:
            dependents[dependency].add(module)

    impacted = {module for module in changed_modules if module in nodes}
    pending = sorted(impacted)
    while pending:
        for dependent in dependents[pending.pop()]:
            if dependent not in impacted:
                impacted.add(dependent)
                pending.append(dependent)
    return sorted(impacted)


def build_summary(graph: DependencyGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``.

    ``impacted_waves`` restricts the wave plan to ``impacted_modules``.
    """
    edges = graph.edges
    changed = modules_for_paths(graph.modules, changed_paths)
    impacted = impacted_modules(edges, changed)
    impacted_set = set(impacted)
    impacted_graph = {
        module: [dependency for dependency in edges.get(module, ()) if dependency in impacted_set]
        for module in impacted
    }
    return {
        "node_count": len(_normalize(edges)),
        "edge_count": sum(len(set(dependencies)) for dependencies in edges.values()),
        "cycles": find_cycles(edges),
        "waves": plan_waves(edges),
        "changed_modules": changed,
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(impacted_graph),
        "parse_errors": list(graph.parse_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a summary deterministically (sorted keys, two-space indent)."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"
