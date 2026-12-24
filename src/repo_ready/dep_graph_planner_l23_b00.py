"""Cycle detection, execution waves and change impact for an internal import graph.

Edges point from a module to the modules it imports, so a module's
dependencies always land in an earlier wave than the module itself.
``find_cycles`` returns the strongly connected components that form import
cycles; ``plan_waves`` runs Kahn's algorithm over the graph condensed by those
components, so every member of a cycle shares one wave.  ``impacted_modules``
maps changed file paths to modules and returns them together with everything
that transitively imports them.  Every list is sorted, so results depend only
on the graph.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_b00 import ImportGraph

Edges = Mapping[str, Iterable[str]]


def find_cycles(edges: Edges) -> list[list[str]]:
    """Return import cycles as sorted lists of modules, ordered lexicographically.

    A cycle is a strongly connected component of two or more modules, or a
    single module that imports itself.
    """
    graph = _normalize(edges)
    return sorted(
        component
        for component in _strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    )


def plan_waves(edges: Edges, only: Iterable[str] | None = None) -> list[list[str]]:
    """Partition modules into waves where each wave depends only on earlier ones.

    With ``only``, the plan is restricted to those modules (dependencies on
    modules outside the subset are ignored).  Modules within a wave are sorted.
    """
    graph = _normalize(edges)
    if only is not None:
        keep = set(only) & graph.keys()
        graph = {node: {dep for dep in deps if dep in keep} for node, deps in graph.items() if node in keep}

    components = _strongly_connected_components(graph)
    component_of = {node: index for index, members in enumerate(components) for node in members}
    pending = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for node, deps in graph.items():
        for dep in deps:
            source, target = component_of[dep], component_of[node]
            if source != target and target not in dependents[source]:
                dependents[source].add(target)
                pending[target] += 1

    waves: list[list[str]] = []
    ready = [index for index, count in enumerate(pending) if count == 0]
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


def impacted_modules(graph: ImportGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the sorted modules affected by ``changed_paths``.

    Paths are relative to the graph's source root; unknown paths are ignored.
    The result is the changed modules plus every module that transitively
    imports one of them, and nothing else.
    """
    module_for_path = {path: name for name, path in graph.modules.items()}
    importers: dict[str, set[str]] = {name: set() for name in graph.modules}
    for name, deps in graph.edges.items():
        for dep in deps:
            importers.setdefault(dep, set()).add(name)

    stack = [
        module_for_path[normalized]
        for normalized in (_normalize_path(path) for path in changed_paths)
        if normalized in module_for_path
    ]
    impacted = set(stack)
    while stack:
        for importer in importers.get(stack.pop(), ()):
            if importer not in impacted:
                impacted.add(importer)
                stack.append(importer)
    return sorted(impacted)


def build_summary(graph: ImportGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``."""
    impacted = impacted_modules(graph, changed_paths)
    nodes = _normalize(graph.edges)
    return {
        "node_count": len(nodes),
        "edge_count": sum(len(deps) for deps in nodes.values()),
        "cycles": find_cycles(graph.edges),
        "waves": plan_waves(graph.edges),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(graph.edges, only=impacted),
        "syntax_errors": list(graph.syntax_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a summary deterministically (sorted keys, two-space indent)."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _normalize(edges: Edges) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {node: set(deps) for node, deps in edges.items()}
    for deps in list(graph.values()):
        for dep in deps:
            graph.setdefault(dep, set())
    return graph


def _normalize_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _strongly_connected_components(graph: Mapping[str, set[str]]) -> list[list[str]]:
    """Iterative Tarjan's algorithm; each component is returned sorted."""
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []

    for root in sorted(graph):
        if root in index_of:
            continue
        index_of[root] = lowlink[root] = len(index_of)
        stack.append(root)
        on_stack.add(root)
        work = [(root, iter(sorted(graph[root])))]
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                if child not in index_of:
                    index_of[child] = lowlink[child] = len(index_of)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(graph[child]))))
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index_of[node]:
                members = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    members.append(member)
                    if member == node:
                        break
                components.append(sorted(members))
    return components
