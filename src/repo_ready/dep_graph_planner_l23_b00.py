"""Cycle detection, execution waves and change impact for import graphs.

Edges are ``(dependent, dependency)`` pairs as produced by
:mod:`repo_ready.dep_graph_ast_l23_b00`.  ``find_cycles`` returns canonical
strongly connected components, ``plan_waves`` partitions modules into Kahn
topological waves (dependencies first; each cycle is scheduled as one unit),
and ``impacted_modules`` lists every module a set of changed files can
affect.  All results are sorted, so they depend only on the graph itself.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from typing import Any

from repo_ready.dep_graph_ast_l23_b00 import ImportGraph


def find_cycles(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Return dependency cycles as sorted member lists, ordered by first member.

    A strongly connected component is a cycle when it has several members or
    a self-loop.
    """
    adjacency = _adjacency(nodes, edges)
    return sorted(
        component
        for component in _strongly_connected_components(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    )


def plan_waves(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Partition modules into execution waves, dependencies before dependents.

    Wave 0 holds modules without dependencies; every later wave holds modules
    whose dependencies all sit in earlier waves.  Members of a cycle cannot be
    ordered among themselves, so each strongly connected component is
    scheduled as a single unit and its members share a wave.  Modules within
    a wave are sorted lexicographically.
    """
    adjacency = _adjacency(nodes, edges)
    components = _strongly_connected_components(adjacency)
    unit_of = {member: index for index, component in enumerate(components) for member in component}

    pending = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for source, targets in adjacency.items():
        for target in targets:
            source_unit, target_unit = unit_of[source], unit_of[target]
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


def impacted_modules(graph: ImportGraph, changed_paths: Sequence[str]) -> list[str]:
    """Return the sorted modules affected by changes to ``changed_paths``.

    The result is the minimal closed set: every changed module plus every
    module that depends on one of them, directly or transitively.  Paths that
    do not name a module of ``graph`` are ignored.
    """
    dependents: dict[str, set[str]] = {}
    for source, target in graph.edges:
        dependents.setdefault(target, set()).add(source)

    impacted: set[str] = set()
    stack = sorted(
        module for module in (graph.module_for_path(path) for path in changed_paths) if module is not None
    )
    while stack:
        module = stack.pop()
        if module in impacted:
            continue
        impacted.add(module)
        stack.extend(dependents.get(module, ()))
    return sorted(impacted)


def build_summary(graph: ImportGraph, changed_paths: Sequence[str] = ()) -> dict[str, Any]:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``.

    Keys: ``node_count``, ``edge_count``, ``cycles``, ``waves``,
    ``impacted_modules`` and ``syntax_errors`` (``{"path", "message"}``
    entries sorted by path).
    """
    nodes = graph.nodes
    return {
        "node_count": len(nodes),
        "edge_count": len(graph.edges),
        "cycles": find_cycles(nodes, graph.edges),
        "waves": plan_waves(nodes, graph.edges),
        "impacted_modules": impacted_modules(graph, changed_paths),
        "syntax_errors": [{"path": path, "message": message} for path, message in sorted(graph.errors.items())],
    }


def summary_to_json(summary: dict[str, Any]) -> str:
    """Serialize ``summary`` as stable, indented JSON with a trailing newline."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _adjacency(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> dict[str, set[str]]:
    """Return ``{node: dependencies}`` covering ``nodes`` and every edge endpoint."""
    adjacency: dict[str, set[str]] = {node: set() for node in nodes}
    for source, target in edges:
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set())
    return adjacency


def _strongly_connected_components(adjacency: dict[str, set[str]]) -> list[list[str]]:
    """Return every strongly connected component as a sorted member list.

    Uses an iterative Tarjan traversal over sorted nodes, so deep graphs do
    not hit the recursion limit and the output order is deterministic.
    """
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    for root in sorted(adjacency):
        if root in index_of:
            continue
        work: list[tuple[str, list[str]]] = []

        def visit(node: str) -> None:
            index_of[node] = lowlink[node] = len(index_of)
            stack.append(node)
            on_stack.add(node)
            work.append((node, sorted(adjacency[node], reverse=True)))

        visit(root)
        while work:
            node, pending = work[-1]
            if pending:
                child = pending.pop()
                if child not in index_of:
                    visit(child)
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
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
    return components
