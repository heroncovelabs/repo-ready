"""Cycle detection, wave planning and impact analysis over a module dependency graph.

``edges`` maps each module to the modules it imports, as produced by
:mod:`repo_ready.dep_graph_ast_l23_c00`.  A wave contains modules whose
dependencies all sit in earlier waves, so waves can run in order with every
wave internally parallel.  Modules in an import cycle are scheduled together
in one wave.  Every list returned here is sorted, so results depend only on
the graph.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_c00 import DependencyGraph, normalize_path

Edges = Mapping[str, Iterable[str]]


def _adjacency(edges: Edges) -> dict[str, list[str]]:
    nodes = set(edges)
    for deps in edges.values():
        nodes.update(deps)
    return {node: sorted(set(edges.get(node, ()))) for node in sorted(nodes)}


def strongly_connected_components(edges: Edges) -> list[list[str]]:
    """Return every strongly connected component (Tarjan), each sorted, in sorted order."""
    graph = _adjacency(edges)
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []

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
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
    return sorted(components)


def find_cycles(edges: Edges) -> list[list[str]]:
    """Return the import cycles: components with several modules or a self-import."""
    graph = _adjacency(edges)
    return [
        component
        for component in strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    ]


def plan_waves(edges: Edges, only: Iterable[str] | None = None) -> list[list[str]]:
    """Partition modules into dependency-ordered waves with Kahn's algorithm.

    Each cycle is collapsed into one unit, so every module is scheduled.  When
    ``only`` is given, waves are restricted to those modules while keeping the
    ordering induced by the full graph.
    """
    graph = _adjacency(edges)
    component_of: dict[str, int] = {}
    components = strongly_connected_components(graph)
    for position, component in enumerate(components):
        for member in component:
            component_of[member] = position

    depends_on: dict[int, set[int]] = {position: set() for position in range(len(components))}
    dependents: dict[int, set[int]] = {position: set() for position in range(len(components))}
    for node, deps in graph.items():
        for dep in deps:
            source, target = component_of[node], component_of[dep]
            if source != target:
                depends_on[source].add(target)
                dependents[target].add(source)

    remaining = {position: len(deps) for position, deps in depends_on.items()}
    ready = [position for position, count in remaining.items() if count == 0]
    selected = None if only is None else set(only)
    waves: list[list[str]] = []
    while ready:
        wave = sorted(member for position in ready for member in components[position])
        if selected is not None:
            wave = [member for member in wave if member in selected]
        if wave:
            waves.append(wave)
        next_ready = []
        for position in ready:
            for dependent in dependents[position]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def impacted_modules(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the changed modules plus every module that transitively imports one.

    Paths that do not belong to a module of ``graph`` are ignored.
    """
    module_by_path = {path: module for module, path in graph.modules.items()}
    dependents: dict[str, set[str]] = {}
    for module, deps in graph.edges.items():
        for dep in deps:
            dependents.setdefault(dep, set()).add(module)

    pending = sorted({module_by_path[p] for p in map(normalize_path, changed_paths) if p in module_by_path})
    impacted = set(pending)
    while pending:
        module = pending.pop()
        for dependent in dependents.get(module, ()):
            if dependent not in impacted:
                impacted.add(dependent)
                pending.append(dependent)
    return sorted(impacted)


def build_summary(graph: DependencyGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``.

    ``impacted_waves`` holds the wave plan restricted to the impacted modules.
    """
    impacted = impacted_modules(graph, changed_paths)
    return {
        "node_count": len(graph.edges),
        "edge_count": sum(len(deps) for deps in graph.edges.values()),
        "cycles": find_cycles(graph.edges),
        "waves": plan_waves(graph.edges),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(graph.edges, only=impacted),
        "syntax_errors": list(graph.syntax_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a summary deterministically (sorted keys, two-space indent)."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"
