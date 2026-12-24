"""Cycle detection, topological wave planning and impact queries for import graphs.

The planner works on a plain ``{module: iterable of dependencies}`` mapping
(or a :class:`~repo_ready.dep_graph_ast_l23_d00.DependencyGraph`).  Targets
that are not keys are added as nodes without dependencies.

- ``find_cycles`` returns canonical strongly connected components: every
  component of more than one module, or a module depending on itself, with
  members sorted and components sorted lexicographically.
- ``plan_waves`` partitions the graph with Kahn's algorithm so that every
  module appears in a later wave than all of its dependencies.  Each cycle is
  condensed to a single unit and its members share a wave.  Modules inside a
  wave are sorted.
- ``impacted_modules`` maps changed file paths to modules and returns them
  together with every module that transitively depends on them, sorted.
- ``summarize`` / ``summary_to_json`` expose ``node_count``, ``edge_count``,
  ``cycles``, ``waves`` and ``impacted_modules`` as a deterministic dict/JSON.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_d00 import DependencyGraph, module_name_for_path

Edges = Mapping[str, Iterable[str]]


def normalize_edges(graph: DependencyGraph | Edges) -> dict[str, list[str]]:
    """Return ``{node: sorted unique dependencies}`` including bare targets."""
    raw = graph.edges if isinstance(graph, DependencyGraph) else graph
    result: dict[str, set[str]] = {}
    for source, targets in raw.items():
        bucket = result.setdefault(str(source), set())
        for target in targets:
            bucket.add(str(target))
            result.setdefault(str(target), set())
    if isinstance(graph, DependencyGraph):
        for module in graph.modules:
            result.setdefault(module, set())
    return {node: sorted(result[node]) for node in sorted(result)}


def strongly_connected_components(graph: DependencyGraph | Edges) -> list[list[str]]:
    """Return every SCC (sorted members), sorted, via iterative Tarjan."""
    edges = normalize_edges(graph)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0
    for start in edges:
        if start in index:
            continue
        work: list[tuple[str, int]] = [(start, 0)]
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, pos = work[-1]
            targets = edges[node]
            if pos < len(targets):
                work[-1] = (node, pos + 1)
                target = targets[pos]
                if target not in index:
                    index[target] = low[target] = counter
                    counter += 1
                    stack.append(target)
                    on_stack.add(target)
                    work.append((target, 0))
                elif target in on_stack:
                    low[node] = min(low[node], index[target])
                continue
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
                components.append(sorted(component))
    return sorted(components)


def find_cycles(graph: DependencyGraph | Edges) -> list[list[str]]:
    """Return canonical sorted cycles (SCCs of size > 1, or self loops)."""
    edges = normalize_edges(graph)
    return [
        component
        for component in strongly_connected_components(edges)
        if len(component) > 1 or component[0] in edges[component[0]]
    ]


def plan_waves(graph: DependencyGraph | Edges) -> list[list[str]]:
    """Partition nodes into dependency-ordered waves (dependencies first)."""
    edges = normalize_edges(graph)
    components = strongly_connected_components(edges)
    owner: dict[str, int] = {}
    for position, component in enumerate(components):
        for member in component:
            owner[member] = position
    deps: list[set[int]] = [set() for _ in components]
    dependents: list[set[int]] = [set() for _ in components]
    for source, targets in edges.items():
        for target in targets:
            a, b = owner[source], owner[target]
            if a != b:
                deps[a].add(b)
                dependents[b].add(a)
    remaining = [len(d) for d in deps]
    ready = sorted(i for i, count in enumerate(remaining) if count == 0)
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


def _path_to_module(graph: DependencyGraph | Edges, path: str) -> str | None:
    if isinstance(graph, DependencyGraph):
        found = graph.module_for_path(path)
        if found is not None:
            return found
    return module_name_for_path(path)


def impacted_modules(graph: DependencyGraph | Edges, changed_paths: Iterable[str]) -> list[str]:
    """Return changed modules plus all transitive dependents, sorted.

    Paths that do not map to a known module are ignored.
    """
    edges = normalize_edges(graph)
    reverse: dict[str, set[str]] = {node: set() for node in edges}
    for source, targets in edges.items():
        for target in targets:
            reverse[target].add(source)
    seeds: set[str] = set()
    for path in changed_paths:
        module = _path_to_module(graph, path)
        if module is not None and module in edges:
            seeds.add(module)
    seen = set(seeds)
    frontier = sorted(seeds)
    while frontier:
        nxt: set[str] = set()
        for node in frontier:
            for dependent in reverse[node]:
                if dependent not in seen:
                    seen.add(dependent)
                    nxt.add(dependent)
        frontier = sorted(nxt)
    return sorted(seen)


def impacted_waves(graph: DependencyGraph | Edges, changed_paths: Iterable[str]) -> list[list[str]]:
    """Return ``plan_waves`` restricted to the impacted modules, empty waves dropped."""
    impacted = set(impacted_modules(graph, changed_paths))
    waves = ([m for m in wave if m in impacted] for wave in plan_waves(graph))
    return [wave for wave in waves if wave]


def summarize(graph: DependencyGraph | Edges, changed_paths: Iterable[str] | None = None) -> dict:
    """Return a deterministic summary of the graph and, optionally, an impact query."""
    edges = normalize_edges(graph)
    changed = list(changed_paths) if changed_paths is not None else []
    summary: dict = {
        "node_count": len(edges),
        "edge_count": sum(len(targets) for targets in edges.values()),
        "cycles": find_cycles(edges),
        "waves": plan_waves(edges),
        "impacted_modules": impacted_modules(graph, changed),
        "impacted_waves": impacted_waves(graph, changed),
    }
    if isinstance(graph, DependencyGraph):
        summary["parse_errors"] = list(graph.parse_errors)
    return summary


def summary_to_json(summary: Mapping, *, indent: int | None = 2) -> str:
    """Serialize ``summary`` as sorted-key JSON terminated by a newline."""
    return json.dumps(summary, indent=indent, sort_keys=True) + "\n"
