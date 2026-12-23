"""Cycle detection, execution waves and change impact for a module import graph.

The planner works on a plain adjacency mapping ``module -> iterable of modules
it imports`` (``ModuleGraph.edges`` from :mod:`repo_ready.dep_graph_ast_l23_d00`
fits directly).  Targets that are not themselves keys are added as leaf nodes.

- ``find_cycles`` returns the strongly connected components with more than
  one module (or a self-loop), each sorted, the list sorted.
- ``plan_waves`` runs Kahn's algorithm over the condensation of the graph:
  wave 0 holds modules importing nothing internal, and each later wave holds
  modules whose dependencies all sit in earlier waves.  The members of an
  import cycle are placed together in one wave.  Every wave is sorted.
- ``impacted_modules`` returns the changed modules plus every module that
  transitively imports one of them: the minimal set to re-verify.
- ``build_summary`` / ``summary_to_json`` give a stable structured report.
"""

from __future__ import annotations

import json
from typing import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_d00 import ModuleGraph, normalize_path

Adjacency = Mapping[str, Iterable[str]]


def normalize_edges(edges: Adjacency) -> dict[str, tuple[str, ...]]:
    """Return a sorted adjacency with every referenced node present as a key."""
    result: dict[str, set[str]] = {}
    for source, targets in edges.items():
        bucket = result.setdefault(source, set())
        for target in targets:
            bucket.add(target)
            result.setdefault(target, set())
    return {node: tuple(sorted(result[node])) for node in sorted(result)}


def strongly_connected_components(edges: Adjacency) -> list[list[str]]:
    """Return every strongly connected component (sorted members, sorted list)."""
    graph = normalize_edges(edges)
    index_of: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0

    for start in graph:
        if start in index_of:
            continue
        work: list[tuple[str, int]] = [(start, 0)]
        index_of[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, position = work[-1]
            targets = graph[node]
            if position < len(targets):
                work[-1] = (node, position + 1)
                target = targets[position]
                if target not in index_of:
                    index_of[target] = low[target] = counter
                    counter += 1
                    stack.append(target)
                    on_stack.add(target)
                    work.append((target, 0))
                elif target in on_stack:
                    low[node] = min(low[node], index_of[target])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index_of[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
    return sorted(components)


def find_cycles(edges: Adjacency) -> list[list[str]]:
    """Return the canonical import cycles: sorted SCCs of size > 1 or self-loops."""
    graph = normalize_edges(edges)
    return [
        component
        for component in strongly_connected_components(graph)
        if len(component) > 1 or component[0] in graph[component[0]]
    ]


def plan_waves(edges: Adjacency) -> list[list[str]]:
    """Partition modules into dependency-ordered waves with Kahn's algorithm."""
    graph = normalize_edges(edges)
    components = strongly_connected_components(graph)
    component_of = {member: i for i, comp in enumerate(components) for member in comp}
    depends_on: dict[int, set[int]] = {i: set() for i in range(len(components))}
    dependents: dict[int, set[int]] = {i: set() for i in range(len(components))}
    for source, targets in graph.items():
        for target in targets:
            a, b = component_of[source], component_of[target]
            if a != b:
                depends_on[a].add(b)
                dependents[b].add(a)

    remaining = {i: len(deps) for i, deps in depends_on.items()}
    ready = sorted(i for i, count in remaining.items() if count == 0)
    waves: list[list[str]] = []
    while ready:
        waves.append(sorted(member for i in ready for member in components[i]))
        following: set[int] = set()
        for i in ready:
            for dependent in dependents[i]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    following.add(dependent)
        ready = sorted(following)
    return waves


def reverse_edges(edges: Adjacency) -> dict[str, tuple[str, ...]]:
    """Return ``module -> sorted modules importing it``."""
    graph = normalize_edges(edges)
    reverse: dict[str, set[str]] = {node: set() for node in graph}
    for source, targets in graph.items():
        for target in targets:
            reverse[target].add(source)
    return {node: tuple(sorted(reverse[node])) for node in sorted(reverse)}


def impacted_modules(edges: Adjacency, changed_modules: Iterable[str]) -> list[str]:
    """Return the changed modules and all their transitive importers, sorted.

    Names that are not nodes of the graph are ignored.
    """
    reverse = reverse_edges(edges)
    seen: set[str] = set()
    pending = sorted({name for name in changed_modules if name in reverse})
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        pending.extend(dep for dep in reverse[node] if dep not in seen)
    return sorted(seen)


def changed_paths_to_modules(graph: ModuleGraph, changed_paths: Iterable[str]) -> tuple[list[str], list[str]]:
    """Map changed relative paths to modules; return ``(modules, unmatched_paths)``."""
    by_path = {path: name for name, path in graph.modules.items()}
    modules: set[str] = set()
    unmatched: set[str] = set()
    for raw in changed_paths:
        path = normalize_path(raw)
        name = by_path.get(path)
        if name is None:
            unmatched.add(path)
        else:
            modules.add(name)
    return sorted(modules), sorted(unmatched)


def impacted_modules_for_paths(graph: ModuleGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the minimal impacted-module set for the changed file paths."""
    modules, _ = changed_paths_to_modules(graph, changed_paths)
    return impacted_modules(graph.edges, modules)


def impacted_waves(edges: Adjacency, impacted: Iterable[str]) -> list[list[str]]:
    """Restrict ``plan_waves`` to ``impacted``, dropping empty waves."""
    wanted = set(impacted)
    restricted = [[m for m in wave if m in wanted] for wave in plan_waves(edges)]
    return [wave for wave in restricted if wave]


def build_summary(graph: ModuleGraph, changed_paths: Iterable[str] | None = None) -> dict:
    """Return a JSON-ready summary of the graph and, optionally, a change impact.

    Keys: ``node_count``, ``edge_count``, ``cycles``, ``waves``,
    ``changed_modules``, ``unmatched_paths``, ``impacted_modules``,
    ``impacted_waves`` and ``parse_errors``.  Without ``changed_paths`` the
    change-related lists are empty.
    """
    edges = normalize_edges({**{name: () for name in graph.modules}, **graph.edges})
    changed, unmatched = changed_paths_to_modules(graph, changed_paths or ())
    impacted = impacted_modules(edges, changed)
    return {
        "node_count": len(edges),
        "edge_count": sum(len(targets) for targets in edges.values()),
        "cycles": find_cycles(edges),
        "waves": plan_waves(edges),
        "changed_modules": changed,
        "unmatched_paths": unmatched,
        "impacted_modules": impacted,
        "impacted_waves": impacted_waves(edges, impacted),
        "parse_errors": list(graph.parse_errors),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialize a summary deterministically (sorted keys, two-space indent)."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"
