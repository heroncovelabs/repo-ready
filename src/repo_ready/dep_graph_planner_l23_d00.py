"""Cycle detection, execution wave planning and change impact for module graphs.

Graphs map each module to the modules it depends on (imports).  Waves are
produced with Kahn's algorithm so that every module appears in a later wave
than all of its dependencies; members of an import cycle (a strongly
connected component) cannot be ordered among themselves and therefore share
a single wave.  Every list returned here is sorted lexicographically, so
results depend only on the graph contents, never on insertion order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_d00 import DependencyGraph

Graph = Mapping[str, Iterable[str]]


def _normalize(graph: Graph) -> dict[str, list[str]]:
    nodes: dict[str, set[str]] = {}
    for module, deps in graph.items():
        nodes.setdefault(module, set()).update(deps)
        for dep in nodes[module]:
            nodes.setdefault(dep, set())
    return {module: sorted(deps) for module, deps in sorted(nodes.items())}


def strongly_connected_components(graph: Graph) -> list[list[str]]:
    """Return every strongly connected component (singletons included), canonically sorted."""
    adjacency = _normalize(graph)
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    for start in adjacency:
        if start in index:
            continue
        index[start] = lowlink[start] = len(index)
        stack.append(start)
        on_stack.add(start)
        work = [(start, iter(adjacency[start]))]
        while work:
            node, neighbours = work[-1]
            advanced = False
            for nxt in neighbours:
                if nxt not in index:
                    index[nxt] = lowlink[nxt] = len(index)
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(adjacency[nxt])))
                    advanced = True
                    break
                if nxt in on_stack:
                    lowlink[node] = min(lowlink[node], index[nxt])
            if advanced:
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


def find_cycles(graph: Graph) -> list[list[str]]:
    """Return the import cycles: components of several modules or a module importing itself."""
    adjacency = _normalize(graph)
    return [
        component
        for component in strongly_connected_components(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    ]


def plan_waves(graph: Graph) -> list[list[str]]:
    """Partition the modules into dependency-ordered waves using Kahn's algorithm.

    Wave 0 holds modules without internal dependencies; each later wave only
    depends on earlier ones.  Cycle members are scheduled together in one wave.
    """
    adjacency = _normalize(graph)
    component_of: dict[str, int] = {}
    components = strongly_connected_components(adjacency)
    for position, component in enumerate(components):
        for module in component:
            component_of[module] = position

    pending = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for module, deps in adjacency.items():
        for dep in deps:
            source, target = component_of[dep], component_of[module]
            if source != target and target not in dependents[source]:
                dependents[source].add(target)
                pending[target] += 1

    ready = [position for position, count in enumerate(pending) if count == 0]
    waves: list[list[str]] = []
    while ready:
        waves.append(sorted(module for position in ready for module in components[position]))
        next_ready: list[int] = []
        for position in ready:
            for dependent in dependents[position]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def impacted_modules(graph: Graph, changed_modules: Iterable[str]) -> list[str]:
    """Return the changed modules plus every module that transitively depends on them."""
    adjacency = _normalize(graph)
    dependents: dict[str, set[str]] = {module: set() for module in adjacency}
    for module, deps in adjacency.items():
        for dep in deps:
            dependents[dep].add(module)

    impacted: set[str] = set()
    frontier = [module for module in changed_modules if module in adjacency]
    while frontier:
        module = frontier.pop()
        if module in impacted:
            continue
        impacted.add(module)
        frontier.extend(dependents[module] - impacted)
    return sorted(impacted)


def changed_paths_to_modules(dep_graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Map changed file paths (relative to the source root) to known modules; others are ignored."""
    modules = {dep_graph.module_for_path(path) for path in changed_paths}
    return sorted(module for module in modules if module is not None)


def impacted_waves(graph: Graph, impacted: Iterable[str]) -> list[list[str]]:
    """Return the execution waves restricted to the ``impacted`` modules."""
    keep = set(impacted)
    subgraph = {
        module: [dep for dep in deps if dep in keep]
        for module, deps in _normalize(graph).items()
        if module in keep
    }
    return plan_waves(subgraph)


def summarize(dep_graph: DependencyGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a JSON-ready summary of the graph and the impact of ``changed_paths``."""
    edges = dep_graph.edges
    impacted = impacted_modules(edges, changed_paths_to_modules(dep_graph, changed_paths))
    return {
        "node_count": len(_normalize(edges)),
        "edge_count": sum(len(set(deps)) for deps in edges.values()),
        "cycles": find_cycles(edges),
        "waves": plan_waves(edges),
        "impacted_modules": impacted,
        "impacted_waves": impacted_waves(edges, impacted),
        "parse_errors": list(dep_graph.parse_errors),
    }


def to_json(summary: Mapping[str, object]) -> str:
    """Serialize ``summary`` deterministically (sorted keys, two-space indent)."""
    return json.dumps(summary, indent=2, sort_keys=True)
