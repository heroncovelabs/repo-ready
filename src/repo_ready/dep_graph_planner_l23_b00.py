"""Cycle detection, execution wave planning and impact queries for import graphs.

The functions accept a mapping of module -> imported modules (such as
``DependencyGraph.edges``); modules that only appear as import targets are
nodes too.  An edge ``a -> b`` means ``a`` depends on ``b``, so ``b`` is
scheduled in an earlier wave than ``a``.  Every result is sorted, so the
output depends only on the graph, never on mapping or set iteration order.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping
from pathlib import PurePosixPath

from repo_ready.dep_graph_ast_l23_b00 import DependencyGraph


def _normalize(edges: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    graph: dict[str, set[str]] = {}
    for source, targets in edges.items():
        graph.setdefault(source, set())
        for target in targets:
            graph[source].add(target)
            graph.setdefault(target, set())
    return {node: sorted(targets) for node, targets in sorted(graph.items())}


def _strongly_connected_components(graph: dict[str, list[str]]) -> list[list[str]]:
    """Return the SCCs of ``graph`` (iterative Tarjan), each sorted."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    def visit(node: str) -> None:
        index[node] = low[node] = len(index)
        stack.append(node)
        on_stack.add(node)

    for start in graph:
        if start in index:
            continue
        visit(start)
        work = [(start, iter(graph[start]))]
        while work:
            node, targets = work[-1]
            for target in targets:
                if target not in index:
                    visit(target)
                    work.append((target, iter(graph[target])))
                    break
                if target in on_stack:
                    low[node] = min(low[node], index[target])
            else:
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
    return components


def find_cycles(edges: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return the import cycles as canonical, sorted strongly connected components.

    A cycle is an SCC of more than one module or a module importing itself.
    Each cycle is sorted and the list of cycles is sorted.
    """
    graph = _normalize(edges)
    return sorted(
        component
        for component in _strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    )


def plan_waves(edges: Mapping[str, Iterable[str]], only: Collection[str] | None = None) -> list[list[str]]:
    """Partition the modules into execution waves with Kahn's algorithm.

    Every module appears in exactly one wave, after all of its dependencies.
    Modules of a cycle cannot be ordered among themselves, so each cycle is
    scheduled as a unit in a single wave.  When ``only`` is given, the plan
    covers just the subgraph induced by those modules.  Modules within a wave
    are sorted lexicographically.
    """
    graph = _normalize(edges)
    if only is not None:
        keep = set(only)
        graph = {node: [t for t in targets if t in keep] for node, targets in graph.items() if node in keep}

    component_of: dict[str, int] = {}
    components = _strongly_connected_components(graph)
    for number, component in enumerate(components):
        for member in component:
            component_of[member] = number

    dependents: dict[int, set[int]] = {number: set() for number in range(len(components))}
    pending: dict[int, set[int]] = {number: set() for number in range(len(components))}
    for node, targets in graph.items():
        for target in targets:
            if component_of[node] != component_of[target]:
                pending[component_of[node]].add(component_of[target])
                dependents[component_of[target]].add(component_of[node])

    waves: list[list[str]] = []
    ready = [number for number, deps in pending.items() if not deps]
    while ready:
        waves.append(sorted(member for number in ready for member in components[number]))
        next_ready = []
        for number in ready:
            for dependent in dependents[number]:
                pending[dependent].discard(number)
                if not pending[dependent]:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def impacted_modules(graph: DependencyGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the sorted minimal set of modules affected by ``changed_paths``.

    Paths are relative to the scanned root; paths naming no module of the
    graph are ignored.  The result holds the changed modules and every module
    importing one of them, directly or transitively, and nothing else.
    """
    module_of = {path: name for name, path in graph.modules.items()}
    importers: dict[str, set[str]] = {}
    for source, targets in graph.edges.items():
        for target in targets:
            importers.setdefault(target, set()).add(source)

    impacted: set[str] = set()
    frontier = []
    for path in changed_paths:
        name = module_of.get(PurePosixPath(path.replace("\\", "/")).as_posix())
        if name is not None and name not in impacted:
            impacted.add(name)
            frontier.append(name)
    while frontier:
        for importer in importers.get(frontier.pop(), ()):
            if importer not in impacted:
                impacted.add(importer)
                frontier.append(importer)
    return sorted(impacted)


def summarize(graph: DependencyGraph, changed_paths: Iterable[str] = ()) -> dict:
    """Return a structured, JSON-compatible summary of ``graph``.

    Keys: ``node_count``, ``edge_count``, ``cycles``, ``waves`` (plan for the
    whole graph), ``impacted_modules`` and ``impacted_waves`` (plan for the
    modules affected by ``changed_paths``) and ``syntax_errors``.
    """
    normalized = _normalize(graph.edges)
    impacted = impacted_modules(graph, changed_paths)
    return {
        "node_count": len(normalized),
        "edge_count": sum(len(targets) for targets in normalized.values()),
        "cycles": find_cycles(normalized),
        "waves": plan_waves(normalized),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(normalized, only=impacted),
        "syntax_errors": list(graph.syntax_errors),
    }


def to_json(summary: Mapping) -> str:
    """Serialize a summary deterministically (sorted keys, two-space indent)."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"
