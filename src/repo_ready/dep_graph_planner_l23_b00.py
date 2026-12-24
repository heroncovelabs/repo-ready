"""Cycle detection, topological wave planning and change-impact queries for import graphs.

The functions take a mapping of module -> imported modules (as produced by
:func:`repo_ready.dep_graph_ast_l23_b00.build_dependency_graph`); modules that
only appear as import targets are treated as nodes too.

- ``find_cycles`` returns the strongly connected components that form import
  cycles, each sorted, in sorted order.
- ``plan_waves`` runs Kahn's algorithm over the component graph so every
  module lands in a wave after all of its dependencies; the members of a
  cycle share one wave.  Each wave is sorted lexicographically.
- ``impacted_modules`` returns the changed modules plus everything that
  transitively imports them, and nothing else.
- ``build_summary`` / ``summary_to_json`` bundle these into a stable report.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath

from repo_ready.dep_graph_ast_l23_b00 import DependencyGraph

Edges = Mapping[str, Iterable[str]]


def _normalize(edges: Edges) -> dict[str, list[str]]:
    graph: dict[str, set[str]] = {}
    for source, targets in edges.items():
        graph.setdefault(source, set())
        for target in targets:
            graph[source].add(target)
            graph.setdefault(target, set())
    return {node: sorted(graph[node]) for node in sorted(graph)}


def _strongly_connected_components(graph: dict[str, list[str]]) -> list[list[str]]:
    """Iterative Tarjan; returns every component (singletons included), each sorted."""
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0

    for start in graph:
        if start in index:
            continue
        work: list[tuple[str, int]] = [(start, 0)]
        while work:
            node, child = work.pop()
            if child == 0:
                index[node] = lowlink[node] = counter
                counter += 1
                stack.append(node)
                on_stack.add(node)
            neighbours = graph[node]
            if child < len(neighbours):
                work.append((node, child + 1))
                target = neighbours[child]
                if target not in index:
                    work.append((target, 0))
                elif target in on_stack:
                    lowlink[node] = min(lowlink[node], index[target])
                continue
            if lowlink[node] == index[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
    return components


def find_cycles(edges: Edges) -> list[list[str]]:
    """Return import cycles as sorted lists of modules, ordered lexicographically.

    A cycle is a strongly connected component of two or more modules, or a
    single module importing itself.
    """
    graph = _normalize(edges)
    cycles = [
        component
        for component in _strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    ]
    return sorted(cycles)


def plan_waves(edges: Edges, *, only: Iterable[str] | None = None) -> list[list[str]]:
    """Partition modules into waves where each wave depends only on earlier waves.

    Modules of one import cycle are placed in the same wave.  When ``only`` is
    given, the waves are computed for the full graph and then restricted to
    those modules, dropping waves that become empty.
    """
    graph = _normalize(edges)
    components = _strongly_connected_components(graph)
    owner = {member: i for i, component in enumerate(components) for member in component}

    pending = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for node, targets in graph.items():
        for target in targets:
            src, dst = owner[node], owner[target]
            if src != dst and src not in dependents[dst]:
                dependents[dst].add(src)
                pending[src] += 1

    keep = None if only is None else set(only)
    waves: list[list[str]] = []
    ready = [i for i, count in enumerate(pending) if count == 0]
    while ready:
        members = sorted(m for i in ready for m in components[i])
        if keep is not None:
            members = [m for m in members if m in keep]
        if members:
            waves.append(members)
        next_ready: list[int] = []
        for i in ready:
            for dependent in dependents[i]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def modules_for_paths(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Map changed file paths (relative to ``graph.root`` or absolute) to known modules."""
    by_path = {path: module for module, path in graph.modules.items()}
    found: set[str] = set()
    for raw in changed_paths:
        path = Path(raw)
        if path.is_absolute():
            try:
                rel = path.resolve().relative_to(graph.root).as_posix()
            except ValueError:
                continue
        else:
            rel = PurePosixPath(str(raw).replace("\\", "/")).as_posix()
        if rel in by_path:
            found.add(by_path[rel])
    return sorted(found)


def impacted_modules(edges: Edges, changed_modules: Iterable[str]) -> list[str]:
    """Return ``changed_modules`` plus every module that transitively imports one, sorted."""
    graph = _normalize(edges)
    importers: dict[str, set[str]] = {node: set() for node in graph}
    for node, targets in graph.items():
        for target in targets:
            importers[target].add(node)

    seen = {module for module in changed_modules if module in graph}
    frontier = sorted(seen)
    while frontier:
        module = frontier.pop()
        for importer in importers[module]:
            if importer not in seen:
                seen.add(importer)
                frontier.append(importer)
    return sorted(seen)


def build_summary(graph: DependencyGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``."""
    edges = graph.edges
    impacted = impacted_modules(edges, modules_for_paths(graph, changed_paths))
    return {
        "node_count": len(_normalize(edges)),
        "edge_count": sum(len(set(targets)) for targets in edges.values()),
        "cycles": find_cycles(edges),
        "waves": plan_waves(edges),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(edges, only=impacted),
        "parse_errors": list(graph.parse_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a summary deterministically (sorted keys, two-space indent)."""
    return json.dumps(summary, indent=2, sort_keys=True)
