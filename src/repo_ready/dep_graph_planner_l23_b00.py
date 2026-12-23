"""Cycle detection, execution wave planning and impact analysis for import graphs.

Graphs are mappings of module -> modules it depends on (imports), as produced
by :mod:`repo_ready.dep_graph_ast_l23_b00`.  Waves are computed with Kahn's
algorithm: a module is placed in the first wave after all of its
dependencies, so wave 0 holds the modules without internal dependencies.
Modules that are part of, or depend on, an import cycle can never be
scheduled and are reported as ``blocked``.  Every list is sorted
lexicographically, so results depend only on the graph.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from repo_ready.dep_graph_ast_l23_b00 import ModuleGraph, normalize_path


@dataclass(frozen=True)
class WavePlan:
    """Topological waves of a graph plus the modules no wave can hold."""

    waves: list[list[str]]
    blocked: list[str]


def find_cycles(edges: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return the strongly connected components that form import cycles.

    A component is a cycle when it has more than one module or a module
    depends on itself.  Each component is sorted and the list of components
    is sorted, which makes the result canonical.
    """
    graph = _normalize(edges)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def visit(node: str) -> None:
        index[node] = low[node] = len(index)
        stack.append(node)
        on_stack.add(node)

    # Iterative Tarjan's algorithm, so deep graphs cannot exhaust the recursion limit.
    for root in graph:
        if root in index:
            continue
        visit(root)
        work = [(root, iter(graph[root]))]
        while work:
            node, children = work[-1]
            for child in children:
                if child not in index:
                    visit(child)
                    work.append((child, iter(graph[child])))
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            else:
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index[node]:
                    component: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        component.append(member)
                        if member == node:
                            break
                    if len(component) > 1 or node in graph[node]:
                        cycles.append(sorted(component))
    return sorted(cycles)


def plan_waves(edges: Mapping[str, Iterable[str]]) -> WavePlan:
    """Partition the graph into dependency-ordered waves with Kahn's algorithm."""
    graph = _normalize(edges)
    pending = {node: len(deps) for node, deps in graph.items()}
    dependents = _reverse(graph)
    waves: list[list[str]] = []
    ready = sorted(node for node, count in pending.items() if count == 0)
    while ready:
        waves.append(ready)
        unlocked: list[str] = []
        for node in ready:
            for dependent in dependents[node]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    unlocked.append(dependent)
        ready = sorted(unlocked)
    scheduled = {node for wave in waves for node in wave}
    return WavePlan(waves=waves, blocked=sorted(node for node in graph if node not in scheduled))


def impacted_modules(graph: ModuleGraph, changed_paths: Iterable[str | os.PathLike[str]]) -> list[str]:
    """Return the sorted modules affected by changes to ``changed_paths``.

    The result is the minimal set that must be re-checked: the modules of the
    changed files plus every module importing them, directly or transitively.
    Paths are relative to the graph root; paths of unknown files are ignored.
    """
    by_path = {path: module for module, path in graph.modules.items()}
    impacted = {by_path[path] for path in map(normalize_path, changed_paths) if path in by_path}
    dependents = _reverse(_normalize(graph.edges))
    queue = sorted(impacted)
    while queue:
        for dependent in dependents[queue.pop()]:
            if dependent not in impacted:
                impacted.add(dependent)
                queue.append(dependent)
    return sorted(impacted)


def summarize(graph: ModuleGraph, changed_paths: Iterable[str | os.PathLike[str]] = ()) -> dict:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``.

    ``impacted_waves`` restricts ``waves`` to the impacted modules, dropping
    waves that become empty.
    """
    plan = plan_waves(graph.edges)
    impacted = impacted_modules(graph, changed_paths)
    impacted_set = set(impacted)
    impacted_waves = [[node for node in wave if node in impacted_set] for wave in plan.waves]
    return {
        "node_count": len(graph.modules),
        "edge_count": sum(len(deps) for deps in graph.edges.values()),
        "cycles": find_cycles(graph.edges),
        "waves": plan.waves,
        "blocked": plan.blocked,
        "impacted_modules": impacted,
        "impacted_waves": [wave for wave in impacted_waves if wave],
        "syntax_errors": list(graph.syntax_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a :func:`summarize` result as stable, indented JSON."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _normalize(edges: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """Return ``edges`` with every referenced node present and sorted, deduplicated deps."""
    graph: dict[str, set[str]] = {}
    for node, deps in edges.items():
        graph.setdefault(node, set()).update(deps)
        for dep in graph[node]:
            graph.setdefault(dep, set())
    return {node: sorted(graph[node]) for node in sorted(graph)}


def _reverse(graph: Mapping[str, list[str]]) -> dict[str, list[str]]:
    dependents: dict[str, list[str]] = {node: [] for node in graph}
    for node, deps in graph.items():
        for dep in deps:
            dependents[dep].append(node)
    return dependents
