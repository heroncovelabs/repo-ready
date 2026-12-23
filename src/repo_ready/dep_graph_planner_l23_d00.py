"""Cycle detection, execution waves and change impact for module dependency graphs.

Graphs are mappings of module -> modules it depends on.  ``find_cycles``
returns the strongly connected components with more than one module, each
sorted, in sorted order.  ``topological_waves`` partitions modules with
Kahn's algorithm so every module comes after all of its dependencies; the
members of an import cycle cannot be ordered against each other and are
placed together in a single wave.  Every wave is sorted lexicographically, so
results depend only on the graph, never on mapping or iteration order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_d00 import DependencyGraph, normalize_path

Edges = Mapping[str, Iterable[str]]


def _normalize(edges: Edges) -> dict[str, list[str]]:
    graph: dict[str, set[str]] = {}
    for node, deps in edges.items():
        graph.setdefault(node, set())
        for dep in deps:
            graph.setdefault(dep, set())
            if dep != node:
                graph[node].add(dep)
    return {node: sorted(graph[node]) for node in sorted(graph)}


def strongly_connected_components(edges: Edges) -> list[list[str]]:
    """Return all strongly connected components (Tarjan), each sorted, in sorted order."""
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
    """Return the canonical import cycles: sorted SCCs with more than one module."""
    return [component for component in strongly_connected_components(edges) if len(component) > 1]


def topological_waves(edges: Edges) -> list[list[str]]:
    """Partition modules into waves where each wave only depends on earlier ones."""
    graph = _normalize(edges)
    component_of: dict[str, int] = {}
    components = strongly_connected_components(graph)
    for position, component in enumerate(components):
        for member in component:
            component_of[member] = position

    dependencies: list[set[int]] = [set() for _ in components]
    dependents: list[set[int]] = [set() for _ in components]
    for node, deps in graph.items():
        for dep in deps:
            source, target = component_of[node], component_of[dep]
            if source != target:
                dependencies[source].add(target)
                dependents[target].add(source)

    remaining = [len(deps) for deps in dependencies]
    ready = [position for position, count in enumerate(remaining) if count == 0]
    waves: list[list[str]] = []
    while ready:
        waves.append(sorted(member for position in ready for member in components[position]))
        next_ready: list[int] = []
        for position in ready:
            for dependent in dependents[position]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def impacted_modules(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the sorted modules affected by ``changed_paths``.

    These are the changed modules themselves plus every module that imports
    one of them, directly or transitively.  Paths outside the graph are ignored.
    """
    module_by_path = {path: module for module, path in graph.modules.items()}
    importers: dict[str, set[str]] = {module: set() for module in graph.edges}
    for module, deps in graph.edges.items():
        for dep in deps:
            importers.setdefault(dep, set()).add(module)

    pending = sorted(
        {module_by_path[path] for path in map(normalize_path, changed_paths) if path in module_by_path}
    )
    impacted = set(pending)
    while pending:
        module = pending.pop()
        for importer in importers.get(module, ()):
            if importer not in impacted:
                impacted.add(importer)
                pending.append(importer)
    return sorted(impacted)


def impacted_waves(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[list[str]]:
    """Return the execution waves restricted to the modules impacted by ``changed_paths``."""
    impacted = set(impacted_modules(graph, changed_paths))
    subgraph = {
        module: [dep for dep in graph.edges.get(module, ()) if dep in impacted] for module in impacted
    }
    return topological_waves(subgraph)


def summarize(graph: DependencyGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``."""
    return {
        "node_count": len(graph.edges),
        "edge_count": sum(len(deps) for deps in graph.edges.values()),
        "cycles": find_cycles(graph.edges),
        "waves": topological_waves(graph.edges),
        "impacted_modules": impacted_modules(graph, changed_paths),
        "syntax_errors": list(graph.syntax_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a summary as deterministic, indented JSON."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"
