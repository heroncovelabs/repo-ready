"""Cycle detection, execution wave planning and impact queries for an import graph.

The planner works on an adjacency mapping ``edges[a] -> modules a imports``
(as produced by :mod:`repo_ready.dep_graph_ast_l23_d00`).  Every function is
deterministic: cycles, waves and impacted modules are sorted lexicographically.

Waves follow Kahn's algorithm over the condensation of the graph: a module is
placed in the first wave after all of its dependencies, and every module of an
import cycle shares one wave, so the plan always covers every node.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath

from repo_ready.dep_graph_ast_l23_d00 import DependencyGraph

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
    """Iterative Tarjan; each component is returned sorted."""
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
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
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
    return components


def find_cycles(edges: Edges) -> list[list[str]]:
    """Return import cycles as sorted lists of modules, in sorted order.

    A cycle is a strongly connected component with more than one module, or a
    single module that imports itself.
    """
    graph = _normalize(edges)
    cycles = [
        component
        for component in _strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    ]
    return sorted(cycles)


def plan_waves(edges: Edges) -> list[list[str]]:
    """Partition modules into waves where each wave only depends on earlier ones.

    Modules within a wave are sorted; members of a cycle share a wave.
    """
    graph = _normalize(edges)
    components = _strongly_connected_components(graph)
    component_of = {node: i for i, component in enumerate(components) for node in component}

    pending: dict[int, int] = {i: 0 for i in range(len(components))}
    dependents: dict[int, set[int]] = {i: set() for i in range(len(components))}
    for source, targets in graph.items():
        for target in targets:
            src, dst = component_of[source], component_of[target]
            if src != dst and src not in dependents[dst]:
                dependents[dst].add(src)
                pending[src] += 1

    waves: list[list[str]] = []
    ready = [i for i, count in pending.items() if count == 0]
    while ready:
        waves.append(sorted(node for i in ready for node in components[i]))
        next_ready: list[int] = []
        for i in ready:
            for dependent in dependents[i]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def _relative_path(path: str, root: str | os.PathLike[str] | None) -> str | None:
    candidate = Path(path)
    if root is not None and candidate.is_absolute():
        try:
            candidate = candidate.resolve().relative_to(Path(root).resolve())
        except ValueError:
            return None
    return str(PurePosixPath(candidate.as_posix().replace("\\", "/")))


def impacted_modules(
    graph: DependencyGraph,
    changed_paths: Iterable[str],
    *,
    root: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Return the changed modules plus every module that transitively imports one.

    ``changed_paths`` are relative to the graph root (absolute paths are
    accepted when ``root`` is given); paths that are not modules of the graph
    are ignored.  The result is sorted.
    """
    importers: dict[str, set[str]] = {module: set() for module in graph.modules}
    for source, targets in graph.edges.items():
        for target in targets:
            importers.setdefault(target, set()).add(source)

    by_path = {rel: module for module, rel in graph.modules.items()}
    relative = (_relative_path(path, root) for path in changed_paths)
    frontier = [by_path[rel] for rel in relative if rel in by_path]
    impacted: set[str] = set()
    while frontier:
        module = frontier.pop()
        if module in impacted:
            continue
        impacted.add(module)
        frontier.extend(importers.get(module, ()))
    return sorted(impacted)


def summarize(
    graph: DependencyGraph,
    changed_paths: Iterable[str] = (),
    *,
    root: str | os.PathLike[str] | None = None,
) -> dict:
    """Return a structured, deterministic summary of ``graph``.

    ``impacted_waves`` restricts the wave plan to the impacted modules, giving
    the order in which they must be re-checked.
    """
    impacted = impacted_modules(graph, changed_paths, root=root)
    impacted_set = set(impacted)
    waves = plan_waves(graph.edges)
    impacted_waves = [wave for wave in ([m for m in w if m in impacted_set] for w in waves) if wave]
    return {
        "node_count": len(graph.modules),
        "edge_count": sum(len(targets) for targets in graph.edges.values()),
        "cycles": find_cycles(graph.edges),
        "waves": waves,
        "impacted_modules": impacted,
        "impacted_waves": impacted_waves,
        "parse_errors": list(graph.parse_errors),
    }


def summary_to_json(summary: Mapping) -> str:
    """Serialize a summary as stable, indented JSON with sorted keys."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"
