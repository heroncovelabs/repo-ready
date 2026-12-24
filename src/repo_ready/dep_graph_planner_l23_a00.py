"""Cycle detection, Kahn execution waves, impact analysis and JSON summary.

All results are deterministic: lists are sorted lexicographically, and each
wave is sorted. Graphs are mappings ``module -> iterable of direct dependencies``
(as produced by ``build_dependency_graph``); every dependency must itself be a key.
"""

from __future__ import annotations

import json
from typing import Dict, Iterable, List, Mapping, Optional

from repo_ready.dep_graph_ast_l23_a00 import build_dependency_graph, module_name_from_path


def _normalize(graph: Mapping[str, Iterable[str]]) -> Dict[str, List[str]]:
    if not isinstance(graph, Mapping):
        raise TypeError("graph must be a mapping of module to dependencies")
    norm: Dict[str, List[str]] = {}
    for node in graph:
        if not isinstance(node, str) or not node:
            raise ValueError(f"invalid module name: {node!r}")
        deps = graph[node]
        if isinstance(deps, str):
            raise TypeError(f"dependencies of {node!r} must be a collection, not a string")
        norm[node] = sorted(set(deps))
    for node, deps in norm.items():
        for dep in deps:
            if not isinstance(dep, str) or dep not in norm:
                raise ValueError(f"{node!r} depends on unknown module {dep!r}")
    return norm


def _strongly_connected_components(graph: Mapping[str, List[str]]) -> List[List[str]]:
    """Iterative Tarjan SCC. Each component is returned sorted."""
    index: Dict[str, int] = {}
    low: Dict[str, int] = {}
    on_stack: set = set()
    stack: List[str] = []
    components: List[List[str]] = []
    counter = 0
    for root in sorted(graph):
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work = [(root, 0)]
        while work:
            node, pos = work[-1]
            nbrs = graph[node]
            if pos < len(nbrs):
                work[-1] = (node, pos + 1)
                nxt = nbrs[pos]
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, 0))
                elif nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            else:
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[node])
                if low[node] == index[node]:
                    comp: List[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        comp.append(member)
                        if member == node:
                            break
                    components.append(sorted(comp))
    return components


def find_cycles(graph: Mapping[str, Iterable[str]]) -> List[List[str]]:
    """Return cyclic strongly connected components as sorted lists, sorted overall.

    A component counts when it has two or more modules, or one module importing itself.
    """
    g = _normalize(graph)
    cycles = [
        comp
        for comp in _strongly_connected_components(g)
        if len(comp) > 1 or comp[0] in g[comp[0]]
    ]
    return sorted(cycles)


def topological_waves(graph: Mapping[str, Iterable[str]]) -> List[List[str]]:
    """Partition modules into Kahn execution waves (dependencies first).

    Wave 0 holds modules with no dependencies; a module lands in the wave after
    the latest wave of its dependencies. Modules inside a cycle are grouped and
    scheduled together as one unit. Each wave is sorted lexicographically.
    """
    g = _normalize(graph)
    comps = _strongly_connected_components(g)
    comp_of = {node: i for i, comp in enumerate(comps) for node in comp}
    deps: List[set] = [set() for _ in comps]
    for node, dep_list in g.items():
        for dep in dep_list:
            if comp_of[node] != comp_of[dep]:
                deps[comp_of[node]].add(comp_of[dep])
    remaining = [len(d) for d in deps]
    dependents: List[List[int]] = [[] for _ in comps]
    for a, dep_set in enumerate(deps):
        for b in dep_set:
            dependents[b].append(a)

    waves: List[List[str]] = []
    ready = [i for i, count in enumerate(remaining) if count == 0]
    while ready:
        waves.append(sorted(node for i in ready for node in comps[i]))
        nxt: List[int] = []
        for i in ready:
            for a in dependents[i]:
                remaining[a] -= 1
                if remaining[a] == 0:
                    nxt.append(a)
        ready = sorted(nxt)
    return waves


def impacted_modules(
    graph: Mapping[str, Iterable[str]], changed_paths: Iterable[str]
) -> List[str]:
    """Return changed modules plus all transitive importers, sorted.

    Non-Python paths and Python files that do not name a module in ``graph``
    (for example deleted or out-of-graph files) impact nothing. Malformed
    Python paths raise ``ValueError``.
    """
    g = _normalize(graph)
    if isinstance(changed_paths, str):
        raise TypeError("changed_paths must be an iterable of paths, not a string")
    seeds = set()
    for path in changed_paths:
        if not isinstance(path, str):
            raise TypeError("changed paths must be strings")
        if not path.replace("\\", "/").endswith(".py"):
            continue
        name, _ = module_name_from_path(path)
        if name in g:
            seeds.add(name)

    reverse: Dict[str, List[str]] = {node: [] for node in g}
    for node, deps in g.items():
        for dep in deps:
            reverse[dep].append(node)

    impacted = set(seeds)
    frontier = list(seeds)
    while frontier:
        current = frontier.pop()
        for importer in reverse[current]:
            if importer not in impacted:
                impacted.add(importer)
                frontier.append(importer)
    return sorted(impacted)


def summarize(
    sources: Mapping[str, str], changed_paths: Optional[Iterable[str]] = None
) -> dict:
    """Analyse ``{relative_path: source}`` and return a structured summary dict.

    Keys: ``node_count``, ``edge_count``, ``cycles``, ``waves``, ``impacted_modules``.
    """
    graph = build_dependency_graph(sources)
    changed = [] if changed_paths is None else list(changed_paths)
    return {
        "node_count": len(graph),
        "edge_count": sum(len(deps) for deps in graph.values()),
        "cycles": find_cycles(graph),
        "waves": topological_waves(graph),
        "impacted_modules": impacted_modules(graph, changed),
    }


def to_json(summary: Mapping) -> str:
    """Serialise a summary dict to deterministic, key-sorted JSON."""
    if not isinstance(summary, Mapping):
        raise TypeError("summary must be a mapping")
    return json.dumps(summary, sort_keys=True, indent=2)
