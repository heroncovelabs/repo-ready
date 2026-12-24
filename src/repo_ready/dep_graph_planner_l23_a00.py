"""Cycle detection, execution waves and change impact for a module import graph.

Graphs are mappings ``module -> modules it imports``.  A module must run (be
built, tested, ...) after everything it imports, so wave 0 holds modules
without internal dependencies and each later wave only depends on earlier
ones.  Import cycles are strongly connected components; ``plan_waves``
schedules every cycle as a unit, placing all of its members in the same wave.

Every result is sorted lexicographically (modules within a cycle or wave,
cycles by their first member), so output depends only on the graph.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath

from repo_ready.dep_graph_ast_l23_a00 import DependencyGraph


def _normalize(edges: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    graph: dict[str, set[str]] = {node: set() for node in edges}
    for node, targets in edges.items():
        for target in targets:
            graph[node].add(target)
            graph.setdefault(target, set())
    return {node: sorted(graph[node]) for node in sorted(graph)}


def strongly_connected_components(edges: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return every strongly connected component, each sorted, sorted by first member."""
    graph = _normalize(edges)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    for start in graph:
        if start in index:
            continue
        work = [(start, iter(graph[start]))]
        index[start] = low[start] = len(index)
        stack.append(start)
        on_stack.add(start)
        while work:
            node, targets = work[-1]
            advanced = False
            for target in targets:
                if target not in index:
                    index[target] = low[target] = len(index)
                    stack.append(target)
                    on_stack.add(target)
                    work.append((target, iter(graph[target])))
                    advanced = True
                    break
                if target in on_stack:
                    low[node] = min(low[node], index[target])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
    return sorted(components)


def find_cycles(edges: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return the import cycles: components of several modules or a self-import."""
    graph = _normalize(edges)
    return [
        component
        for component in strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    ]


def plan_waves(edges: Mapping[str, Iterable[str]], *, only: Iterable[str] | None = None) -> list[list[str]]:
    """Partition modules into dependency-ordered waves with Kahn's algorithm.

    Each wave is sorted and depends only on earlier waves; members of a cycle
    share a wave.  With ``only``, the waves are restricted to those modules
    while keeping the order implied by the full graph.
    """
    graph = _normalize(edges)
    components = strongly_connected_components(graph)
    owner = {member: i for i, component in enumerate(components) for member in component}

    dependents: dict[int, set[int]] = {i: set() for i in range(len(components))}
    pending = [0] * len(components)
    for node, targets in graph.items():
        for target in targets:
            src, dst = owner[target], owner[node]
            if src != dst and dst not in dependents[src]:
                dependents[src].add(dst)
                pending[dst] += 1

    keep = None if only is None else set(only)
    waves: list[list[str]] = []
    ready = sorted(i for i, count in enumerate(pending) if count == 0)
    while ready:
        wave = sorted(m for i in ready for m in components[i] if keep is None or m in keep)
        if wave:
            waves.append(wave)
        following: set[int] = set()
        for i in ready:
            for dst in dependents[i]:
                pending[dst] -= 1
                if pending[dst] == 0:
                    following.add(dst)
        ready = sorted(following)
    return waves


def impacted_modules(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the changed modules plus every module that transitively imports one.

    ``changed_paths`` are paths relative to the source root; paths that do not
    name a module in ``graph`` are ignored.
    """
    path_to_module = {rel: module for module, rel in graph.modules.items()}
    importers: dict[str, set[str]] = {module: set() for module in graph.modules}
    for module, targets in graph.edges.items():
        for target in targets:
            importers.setdefault(target, set()).add(module)

    todo = []
    for raw in changed_paths:
        module = path_to_module.get(PurePosixPath(raw.replace("\\", "/")).as_posix())
        if module is not None:
            todo.append(module)

    seen: set[str] = set()
    while todo:
        module = todo.pop()
        if module not in seen:
            seen.add(module)
            todo.extend(importers.get(module, ()))
    return sorted(seen)


def build_summary(graph: DependencyGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``.

    ``waves`` covers the whole graph; ``impacted_waves`` orders only the
    impacted modules.
    """
    impacted = impacted_modules(graph, changed_paths)
    return {
        "node_count": len(graph.modules),
        "edge_count": sum(len(targets) for targets in graph.edges.values()),
        "cycles": find_cycles(graph.edges),
        "waves": plan_waves(graph.edges),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(graph.edges, only=impacted),
        "syntax_errors": list(graph.syntax_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a summary to stable, indented JSON with sorted keys."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"
