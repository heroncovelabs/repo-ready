"""Cycle detection, execution waves and change impact for import graphs.

Graphs are mappings from each module to the modules it depends on.
``find_cycles`` returns the strongly connected components that form import
cycles, ``plan_waves`` partitions modules into Kahn topological waves
(dependencies before dependents, members of a cycle sharing one wave) and
``impacted_modules`` lists the modules affected by a set of changed files.
Every result is sorted, so output depends only on the graph, never on input
order.  ``summarize`` and ``summary_to_json`` bundle it all for reporting.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from repo_ready.dep_graph_ast_l23_a00 import ImportGraph, normalize_path


def find_cycles(edges: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return import cycles as sorted member lists, ordered by first member.

    A cycle is a strongly connected component with more than one module, or
    a single module that depends on itself.
    """
    adjacency = _adjacency(edges)
    return sorted(
        component
        for component in _strongly_connected_components(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    )


def plan_waves(edges: Mapping[str, Iterable[str]], only: Iterable[str] | None = None) -> list[list[str]]:
    """Partition modules into topological waves using Kahn's algorithm.

    Wave 0 holds modules with no dependencies; every later wave holds the
    modules whose dependencies all sit in earlier waves.  Each cycle is
    collapsed so its members land together in one wave.  ``only`` restricts
    planning to the subgraph induced by those modules.  Modules within a
    wave are sorted lexicographically.
    """
    adjacency = _adjacency(edges)
    if only is not None:
        keep = set(only) & adjacency.keys()
        adjacency = {node: adjacency[node] & keep for node in keep}

    component_of: dict[str, int] = {}
    components = _strongly_connected_components(adjacency)
    for index, members in enumerate(components):
        for member in members:
            component_of[member] = index

    pending: list[set[int]] = [set() for _ in components]
    dependents: list[set[int]] = [set() for _ in components]
    for node, deps in adjacency.items():
        for dep in deps:
            source, target = component_of[node], component_of[dep]
            if source != target:
                pending[source].add(target)
                dependents[target].add(source)

    waves: list[list[str]] = []
    ready = [index for index, deps in enumerate(pending) if not deps]
    while ready:
        waves.append(sorted(member for index in ready for member in components[index]))
        next_ready: list[int] = []
        for index in ready:
            for dependent in dependents[index]:
                pending[dependent].discard(index)
                if not pending[dependent]:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def impacted_modules(graph: ImportGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the sorted modules affected by ``changed_paths``.

    The result is the changed modules plus every module that transitively
    imports one of them.  Paths that are not modules of ``graph`` are ignored.
    """
    module_by_path = {path: name for name, path in graph.modules.items()}
    changed = {module_by_path[path] for path in map(normalize_path, changed_paths) if path in module_by_path}

    importers: dict[str, set[str]] = {}
    for node, deps in graph.edges.items():
        for dep in deps:
            importers.setdefault(dep, set()).add(node)

    impacted = set(changed)
    frontier = list(changed)
    while frontier:
        for importer in importers.get(frontier.pop(), ()):
            if importer not in impacted:
                impacted.add(importer)
                frontier.append(importer)
    return sorted(impacted)


def summarize(graph: ImportGraph, changed_paths: Iterable[str] = ()) -> dict[str, Any]:
    """Return a JSON-ready summary of ``graph``.

    ``waves`` plans the whole graph; ``impacted_waves`` plans only the
    modules impacted by ``changed_paths``.
    """
    impacted = impacted_modules(graph, changed_paths)
    return {
        "node_count": len(graph.modules),
        "edge_count": sum(len(deps) for deps in graph.edges.values()),
        "cycles": find_cycles(graph.edges),
        "waves": plan_waves(graph.edges),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(graph.edges, only=impacted),
        "syntax_errors": dict(sorted(graph.errors.items())),
    }


def summary_to_json(summary: Mapping[str, Any]) -> str:
    """Serialize ``summary`` as stable, indented JSON with a trailing newline."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _adjacency(edges: Mapping[str, Iterable[str]]) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = {}
    for node, deps in edges.items():
        targets = set(deps)
        adjacency.setdefault(node, set()).update(targets)
        for dep in targets:
            adjacency.setdefault(dep, set())
    return adjacency


def _strongly_connected_components(adjacency: Mapping[str, set[str]]) -> list[list[str]]:
    """Iterative Tarjan over sorted nodes; each component is sorted."""
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []

    for root in sorted(adjacency):
        if root in index_of:
            continue
        work = [(root, iter(sorted(adjacency[root])))]
        index_of[root] = lowlink[root] = len(index_of)
        stack.append(root)
        on_stack.add(root)
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                if child not in index_of:
                    index_of[child] = lowlink[child] = len(index_of)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(adjacency[child]))))
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index_of[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.remove(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
    return components
