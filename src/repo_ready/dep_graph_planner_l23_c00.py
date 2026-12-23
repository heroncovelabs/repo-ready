"""Cycle detection, execution waves and impact queries over a module dependency graph.

The planner works on a mapping of module -> modules it depends on (see
:class:`repo_ready.dep_graph_ast_l23_c00.DependencyGraph`).  Dependency
targets missing from the mapping are treated as nodes without dependencies.

- :func:`find_cycles` returns the strongly connected components that form
  import cycles, each sorted, in sorted order.
- :func:`plan_waves` runs Kahn's algorithm on the graph with every cycle
  collapsed into one unit: wave ``n`` holds the modules whose dependencies
  all appear in earlier waves, and members of a cycle share a wave.
- :func:`impacted_modules` returns the changed modules plus everything that
  transitively depends on them, i.e. the minimal set that must be rechecked.

Every list produced is sorted lexicographically, so output depends only on
the graph.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_c00 import DependencyGraph, normalize_path

Edges = Mapping[str, Iterable[str]]


def _adjacency(edges: Edges) -> dict[str, list[str]]:
    adjacency: dict[str, set[str]] = {node: set() for node in edges}
    for node, targets in edges.items():
        for target in targets:
            adjacency[node].add(target)
            adjacency.setdefault(target, set())
    return {node: sorted(adjacency[node]) for node in sorted(adjacency)}


def strongly_connected_components(edges: Edges) -> list[list[str]]:
    """Return every strongly connected component (singletons included), canonically sorted."""
    adjacency = _adjacency(edges)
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
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                if child not in index:
                    index[child] = lowlink[child] = len(index)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(adjacency[child])))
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
    """Return the import cycles: components of two or more modules, or self-loops."""
    adjacency = _adjacency(edges)
    return [
        component
        for component in strongly_connected_components(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    ]


def plan_waves(edges: Edges) -> list[list[str]]:
    """Partition modules into dependency-ordered waves using Kahn's algorithm.

    Dependencies come first: a module appears in a wave strictly after every
    module it depends on, except that members of one cycle share a wave.
    """
    adjacency = _adjacency(edges)
    components = strongly_connected_components(adjacency)
    owner = {member: i for i, component in enumerate(components) for member in component}
    pending = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for node, targets in adjacency.items():
        for target in targets:
            source_unit, target_unit = owner[node], owner[target]
            if source_unit != target_unit and source_unit not in dependents[target_unit]:
                dependents[target_unit].add(source_unit)
                pending[source_unit] += 1

    waves: list[list[str]] = []
    ready = [unit for unit, count in enumerate(pending) if count == 0]
    while ready:
        waves.append(sorted(member for unit in ready for member in components[unit]))
        next_ready: list[int] = []
        for unit in ready:
            for dependent in dependents[unit]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def modules_for_paths(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Map changed file paths (relative to the scanned root) to known modules."""
    by_path = {path: module for module, path in graph.modules.items()}
    found = {by_path[path] for path in map(normalize_path, changed_paths) if path in by_path}
    return sorted(found)


def impacted_modules(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the changed modules and every module that transitively imports one of them.

    Paths that do not correspond to a scanned module are ignored.
    """
    importers: dict[str, set[str]] = {module: set() for module in graph.edges}
    for module, targets in graph.edges.items():
        for target in targets:
            importers.setdefault(target, set()).add(module)
    seen = set(modules_for_paths(graph, changed_paths))
    frontier = list(seen)
    while frontier:
        module = frontier.pop()
        for importer in importers.get(module, ()):
            if importer not in seen:
                seen.add(importer)
                frontier.append(importer)
    return sorted(seen)


def plan_impacted_waves(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[list[str]]:
    """Return execution waves restricted to the modules impacted by ``changed_paths``."""
    impacted = set(impacted_modules(graph, changed_paths))
    subgraph = {
        module: [target for target in graph.edges[module] if target in impacted]
        for module in impacted
    }
    return plan_waves(subgraph)


def build_summary(graph: DependencyGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a JSON-ready summary of the graph and of the impact of ``changed_paths``."""
    changed = list(changed_paths)
    return {
        "node_count": len(graph.modules),
        "edge_count": sum(len(targets) for targets in graph.edges.values()),
        "cycles": find_cycles(graph.edges),
        "waves": plan_waves(graph.edges),
        "impacted_modules": impacted_modules(graph, changed),
        "impacted_waves": plan_impacted_waves(graph, changed),
        "syntax_errors": list(graph.syntax_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a summary deterministically (sorted keys, two-space indent)."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"
