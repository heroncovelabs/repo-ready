"""Cycle detection, execution waves and impact queries for import graphs.

Graphs are ``{module: dependencies}`` mappings such as
``DependencyGraph.edges``.  ``find_cycles`` returns the canonical cyclic
strongly connected components, ``plan_waves`` partitions modules into Kahn
topological waves (dependencies first, each strongly connected component
kept together in one wave), and ``impacted_modules`` returns the minimal set
of modules that transitively depend on a list of changed files.  Every
result is sorted so output depends only on the graph, never on input order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from repo_ready.dep_graph_ast_l23_d00 import DependencyGraph, normalize_path


def find_cycles(edges: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return import cycles as sorted member lists, ordered lexicographically.

    A strongly connected component is a cycle when it has several members or
    a self-loop.
    """
    adjacency = _normalize(edges)
    return sorted(
        component
        for component in _strongly_connected_components(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    )


def plan_waves(edges: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Partition modules into execution waves with Kahn's algorithm.

    Wave ``0`` holds modules without dependencies; every later wave holds
    modules whose dependencies all sit in earlier waves.  Members of a cycle
    cannot be ordered, so each strongly connected component is placed in a
    single wave.  Modules within a wave are sorted lexicographically.
    """
    adjacency = _normalize(edges)
    components = _strongly_connected_components(adjacency)
    owner = {module: index for index, component in enumerate(components) for module in component}

    pending = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for module, dependencies in adjacency.items():
        for dependency in dependencies:
            source, target = owner[module], owner[dependency]
            if source != target and source not in dependents[target]:
                dependents[target].add(source)
                pending[source] += 1

    waves: list[list[str]] = []
    ready = [index for index, count in enumerate(pending) if count == 0]
    while ready:
        waves.append(sorted(module for index in ready for module in components[index]))
        unlocked: list[int] = []
        for index in ready:
            for dependent in dependents[index]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    unlocked.append(dependent)
        ready = unlocked
    return waves


def impacted_modules(graph: DependencyGraph, changed_paths: Sequence[str]) -> list[str]:
    """Return the sorted modules affected by changes to ``changed_paths``.

    The result is the changed modules plus every module that transitively
    imports one of them, and nothing else.  Paths that are not modules of
    ``graph`` are ignored.
    """
    module_for_path = {path: module for module, path in graph.modules.items()}
    seeds = {module_for_path[path] for path in map(normalize_path, changed_paths) if path in module_for_path}

    dependents: dict[str, set[str]] = {module: set() for module in graph.modules}
    for module, dependencies in graph.edges.items():
        for dependency in dependencies:
            dependents.setdefault(dependency, set()).add(module)

    impacted = set(seeds)
    frontier = sorted(seeds)
    while frontier:
        module = frontier.pop()
        for dependent in dependents.get(module, ()):
            if dependent not in impacted:
                impacted.add(dependent)
                frontier.append(dependent)
    return sorted(impacted)


def plan_impacted_waves(graph: DependencyGraph, changed_paths: Sequence[str]) -> list[list[str]]:
    """Return execution waves restricted to the modules impacted by a change."""
    impacted = set(impacted_modules(graph, changed_paths))
    return plan_waves({module: set(graph.edges.get(module, ())) & impacted for module in impacted})


def summarize(graph: DependencyGraph, changed_paths: Sequence[str] = ()) -> dict[str, Any]:
    """Return a JSON-ready summary of ``graph`` and an optional change set.

    ``waves`` covers the whole graph; ``impacted_modules`` and
    ``impacted_waves`` cover only the modules affected by ``changed_paths``.
    """
    adjacency = _normalize(graph.edges)
    return {
        "node_count": len(adjacency),
        "edge_count": sum(len(dependencies) for dependencies in adjacency.values()),
        "cycles": find_cycles(graph.edges),
        "waves": plan_waves(graph.edges),
        "impacted_modules": impacted_modules(graph, changed_paths),
        "impacted_waves": plan_impacted_waves(graph, changed_paths),
        "errors": dict(sorted(graph.errors.items())),
    }


def summary_to_json(summary: Mapping[str, Any]) -> str:
    """Serialize ``summary`` as stable, indented JSON ending with a newline."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _normalize(edges: Mapping[str, Iterable[str]]) -> dict[str, set[str]]:
    """Return ``edges`` as an adjacency dict that also lists dependency-only nodes."""
    adjacency: dict[str, set[str]] = {}
    for module, dependencies in edges.items():
        targets = set(dependencies)
        adjacency.setdefault(module, set()).update(targets)
        for dependency in targets:
            adjacency.setdefault(dependency, set())
    return adjacency


def _strongly_connected_components(adjacency: Mapping[str, set[str]]) -> list[list[str]]:
    """Return every strongly connected component as a sorted member list.

    Uses an iterative Tarjan traversal in name order, so deep graphs do not
    hit the recursion limit and the result is deterministic.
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
