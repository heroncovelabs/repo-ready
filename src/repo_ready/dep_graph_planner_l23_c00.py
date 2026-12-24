"""Cycle detection, execution waves and change-impact queries for import graphs.

Graphs are mappings of module -> modules it depends on; any module that only
appears as a dependency is still a node.  ``find_cycles`` reports strongly
connected components that form cycles, each sorted, in sorted order.
``plan_waves`` runs Kahn's algorithm over the component condensation so that
every module lands in a wave strictly after all of its dependencies; members
of one cycle share a wave.  ``impacted_modules`` returns the changed modules
plus everything that transitively depends on them, and ``summarize`` /
``summary_to_json`` combine all of this into a deterministic report.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath

from repo_ready.dep_graph_ast_l23_c00 import DependencyGraph, module_name_for_path

Edges = Mapping[str, Iterable[str]]


def strongly_connected_components(edges: Edges) -> list[list[str]]:
    """Return every strongly connected component, each sorted, in sorted order."""
    graph = _normalize(edges)
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    for root in graph:
        if root in index:
            continue
        index[root] = lowlink[root] = len(index)
        stack.append(root)
        on_stack.add(root)
        work = [(root, iter(graph[root]))]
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
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
    return sorted(components)


def find_cycles(edges: Edges) -> list[list[str]]:
    """Return the import cycles: components with several modules or a self-loop."""
    graph = _normalize(edges)
    return [
        component
        for component in strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    ]


def plan_waves(edges: Edges) -> list[list[str]]:
    """Partition modules into waves where each wave only depends on earlier waves.

    Uses Kahn's algorithm on the condensation of the graph, so a cycle's
    members are placed together; modules within a wave are sorted.
    """
    graph = _normalize(edges)
    component_of: dict[str, int] = {}
    components = strongly_connected_components(graph)
    for position, component in enumerate(components):
        for member in component:
            component_of[member] = position

    dependents: dict[int, set[int]] = {position: set() for position in range(len(components))}
    pending: dict[int, int] = dict.fromkeys(dependents, 0)
    for node, targets in graph.items():
        for target in targets:
            source, sink = component_of[node], component_of[target]
            if source != sink and source not in dependents[sink]:
                dependents[sink].add(source)
                pending[source] += 1

    waves: list[list[str]] = []
    ready = [position for position, count in pending.items() if count == 0]
    while ready:
        waves.append(sorted(member for position in ready for member in components[position]))
        next_ready: list[int] = []
        for position in ready:
            for dependent in dependents[position]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def modules_for_paths(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Map changed file paths (relative to the graph root) to known module names."""
    by_path = {path: module for module, path in graph.modules.items()}
    found: set[str] = set()
    for raw in changed_paths:
        path = PurePosixPath(raw.replace("\\", "/")).as_posix()
        module = by_path.get(path) or module_name_for_path(path)
        if module in graph.modules:
            found.add(module)
    return sorted(found)


def impacted_modules(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the changed modules and every module that transitively imports them."""
    importers: dict[str, set[str]] = {module: set() for module in graph.edges}
    for module, targets in graph.edges.items():
        for target in targets:
            importers.setdefault(target, set()).add(module)
    impacted = set(modules_for_paths(graph, changed_paths))
    frontier = list(impacted)
    while frontier:
        for importer in importers.get(frontier.pop(), ()):
            if importer not in impacted:
                impacted.add(importer)
                frontier.append(importer)
    return sorted(impacted)


def impacted_waves(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[list[str]]:
    """Return execution waves restricted to the modules impacted by ``changed_paths``."""
    impacted = set(impacted_modules(graph, changed_paths))
    subgraph = {
        module: [target for target in graph.edges[module] if target in impacted]
        for module in impacted
    }
    return plan_waves(subgraph)


def summarize(graph: DependencyGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a deterministic summary of ``graph`` and the impact of ``changed_paths``."""
    changed = list(changed_paths)
    return {
        "node_count": len(graph.edges),
        "edge_count": graph.edge_count,
        "cycles": find_cycles(graph.edges),
        "waves": plan_waves(graph.edges),
        "impacted_modules": impacted_modules(graph, changed),
        "impacted_waves": impacted_waves(graph, changed),
        "parse_errors": list(graph.parse_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a summary as stable, indented JSON with a trailing newline."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _normalize(edges: Edges) -> dict[str, list[str]]:
    graph: dict[str, set[str]] = {}
    for node, targets in edges.items():
        graph.setdefault(node, set())
        for target in targets:
            graph[node].add(target)
            graph.setdefault(target, set())
    return {node: sorted(graph[node]) for node in sorted(graph)}
