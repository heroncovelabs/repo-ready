"""Cycle detection, execution waves and change impact for module dependency graphs.

Graphs are adjacency mappings from a module to the modules it depends on
(imports).  Waves are ordered dependencies first: every module appears in a
wave after all modules it depends on, except that the members of an import
cycle share one wave.  Every list returned here is sorted lexicographically,
so the results depend only on the graph.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath

from repo_ready.dep_graph_ast_l23_d00 import ModuleGraph


def _normalize(graph: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    adjacency: dict[str, set[str]] = {}
    for node, targets in graph.items():
        adjacency.setdefault(node, set()).update(targets)
        for target in adjacency[node]:
            adjacency.setdefault(target, set())
    return {node: sorted(adjacency[node]) for node in sorted(adjacency)}


def strongly_connected_components(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return every strongly connected component, each sorted, in sorted order."""
    adjacency = _normalize(graph)
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    def visit(node: str) -> None:
        index[node] = lowlink[node] = len(index)
        stack.append(node)
        on_stack.add(node)

    for start in adjacency:
        if start in index:
            continue
        visit(start)
        work = [(start, iter(adjacency[start]))]
        while work:
            node, children = work[-1]
            for child in children:
                if child not in index:
                    visit(child)
                    work.append((child, iter(adjacency[child])))
                    break
                if child in on_stack:
                    lowlink[node] = min(lowlink[node], index[child])
            else:
                work.pop()
                if work:
                    parent = work[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])
                if lowlink[node] == index[node]:
                    component: list[str] = []
                    while not component or component[-1] != node:
                        member = stack.pop()
                        on_stack.discard(member)
                        component.append(member)
                    components.append(sorted(component))
    return sorted(components)


def find_cycles(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return the canonical import cycles: components of several modules or self-loops."""
    adjacency = _normalize(graph)
    return [
        component
        for component in strongly_connected_components(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    ]


def plan_waves(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Partition the graph into dependency-ordered waves with Kahn's algorithm.

    Cycles are condensed so that each cycle's members land in the same wave
    and every module of the graph appears in exactly one wave.
    """
    adjacency = _normalize(graph)
    components = strongly_connected_components(adjacency)
    owner = {member: position for position, component in enumerate(components) for member in component}
    pending = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for node, targets in adjacency.items():
        for target in targets:
            source, dependency = owner[node], owner[target]
            if source != dependency and source not in dependents[dependency]:
                dependents[dependency].add(source)
                pending[source] += 1

    ready = [position for position, count in enumerate(pending) if count == 0]
    waves: list[list[str]] = []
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


def modules_for_paths(module_graph: ModuleGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the sorted modules whose files are among ``changed_paths``.

    Paths are relative to the analyzed root; unknown paths are ignored.
    """
    by_path = {path: module for module, path in module_graph.modules.items()}
    wanted = {PurePosixPath(path.replace("\\", "/")).as_posix() for path in changed_paths}
    return sorted(by_path[path] for path in wanted if path in by_path)


def impacted_modules(module_graph: ModuleGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the changed modules plus every module that transitively depends on them."""
    dependents: dict[str, set[str]] = {module: set() for module in module_graph.modules}
    for module, targets in module_graph.edges.items():
        for target in targets:
            dependents[target].add(module)
    impacted = set(modules_for_paths(module_graph, changed_paths))
    frontier = sorted(impacted)
    while frontier:
        module = frontier.pop()
        for dependent in dependents[module] - impacted:
            impacted.add(dependent)
            frontier.append(dependent)
    return sorted(impacted)


def build_summary(module_graph: ModuleGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a JSON-ready summary of the graph and the impact of ``changed_paths``.

    ``impacted_waves`` restricts the waves to the impacted modules, giving the
    minimal ordered plan to re-run after the change.
    """
    edges = {module: list(targets) for module, targets in module_graph.edges.items()}
    impacted = impacted_modules(module_graph, changed_paths)
    impacted_set = set(impacted)
    impacted_edges = {module: [t for t in edges[module] if t in impacted_set] for module in impacted}
    return {
        "node_count": len(module_graph.modules),
        "edge_count": sum(len(targets) for targets in edges.values()),
        "cycles": find_cycles(edges),
        "waves": plan_waves(edges),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(impacted_edges),
        "syntax_errors": list(module_graph.syntax_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a summary as stable, key-sorted JSON."""
    return json.dumps(summary, indent=2, sort_keys=True)
