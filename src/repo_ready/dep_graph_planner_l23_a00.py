"""Cycle detection, execution wave planning and impact analysis for import graphs.

A graph is a mapping from module name to the module names it depends on
(``a -> [b]`` means ``a`` imports ``b``). Inputs are normalised first: self
dependencies are dropped, and dependencies that are not keys become nodes with
no dependencies of their own.

Outputs are deterministic: cycles are sorted lists of sorted members, and
every wave is a lexicographically sorted list of modules.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Dict, Iterable, List, Mapping, Sequence

from repo_ready.dep_graph_ast_l23_a00 import (
    PathLike,
    build_graph,
    modules_for_paths,
)


def normalize_graph(graph: Mapping[str, Iterable[str]]) -> Dict[str, List[str]]:
    """Return a canonical copy of ``graph`` with sorted, de-duplicated edges.

    Raises ``TypeError`` if ``graph`` is not a mapping or a dependency
    collection is a bare string, and ``ValueError`` for empty or non-string
    module names.
    """
    if not isinstance(graph, Mapping):
        raise TypeError("graph must be a mapping of module name to dependencies")
    edges: Dict[str, set] = {}
    for node, deps in graph.items():
        if not isinstance(node, str) or not node:
            raise ValueError(f"module names must be non-empty strings, got {node!r}")
        if isinstance(deps, (str, bytes)):
            raise TypeError(f"dependencies of {node!r} must be a collection, not a string")
        dep_set = set()
        for dep in deps:
            if not isinstance(dep, str) or not dep:
                raise ValueError(f"dependency of {node!r} must be a non-empty string, got {dep!r}")
            if dep != node:
                dep_set.add(dep)
        edges.setdefault(node, set()).update(dep_set)
        for dep in dep_set:
            edges.setdefault(dep, set())
    return {node: sorted(edges[node]) for node in sorted(edges)}


def strongly_connected_components(graph: Mapping[str, Sequence[str]]) -> List[List[str]]:
    """Return all strongly connected components (Tarjan, iterative).

    Each component is sorted, and the list is sorted by first member, so the
    output is canonical. Singleton components are included.
    """
    g = normalize_graph(graph)
    index: Dict[str, int] = {}
    low: Dict[str, int] = {}
    on_stack: set = set()
    stack: List[str] = []
    components: List[List[str]] = []
    counter = 0
    for root in g:
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work = [(root, 0)]
        while work:
            node, i = work[-1]
            deps = g[node]
            if i < len(deps):
                work[-1] = (node, i + 1)
                nxt = deps[i]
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
    return sorted(components, key=lambda c: c[0])


def find_cycles(graph: Mapping[str, Sequence[str]]) -> List[List[str]]:
    """Return the import cycles: strongly connected components with two or more modules.

    Self-imports are dropped by normalisation, so they never appear here.
    """
    return [c for c in strongly_connected_components(graph) if len(c) > 1]


def topological_waves(graph: Mapping[str, Sequence[str]]) -> List[List[str]]:
    """Partition modules into execution waves using Kahn's algorithm.

    Wave 0 holds modules with no dependencies. A module appears in the first
    wave after all of its dependencies have been scheduled. Modules in one
    import cycle share a wave. Each wave is sorted.
    """
    g = normalize_graph(graph)
    comps = strongly_connected_components(g)
    comp_of: Dict[str, int] = {}
    for i, comp in enumerate(comps):
        for member in comp:
            comp_of[member] = i
    deps_of = [set() for _ in comps]
    dependents_of = [set() for _ in comps]
    for node, deps in g.items():
        a = comp_of[node]
        for dep in deps:
            b = comp_of[dep]
            if a != b:
                deps_of[a].add(b)
                dependents_of[b].add(a)
    remaining = [len(d) for d in deps_of]
    ready = sorted(i for i in range(len(comps)) if remaining[i] == 0)
    waves: List[List[str]] = []
    while ready:
        waves.append(sorted(m for i in ready for m in comps[i]))
        next_ready = set()
        for i in ready:
            for j in dependents_of[i]:
                remaining[j] -= 1
                if remaining[j] == 0:
                    next_ready.add(j)
        ready = sorted(next_ready)
    return waves


def impacted_modules(graph: Mapping[str, Sequence[str]], changed: Iterable[str]) -> List[str]:
    """Return the changed modules plus every module that transitively imports them.

    The result is sorted. An empty ``changed`` gives ``[]``. Raises
    ``TypeError`` for non-string entries and ``ValueError`` for modules that
    are not in the graph.
    """
    g = normalize_graph(graph)
    reverse: Dict[str, List[str]] = {node: [] for node in g}
    for node, deps in g.items():
        for dep in deps:
            reverse[dep].append(node)
    seeds = set()
    for name in changed:
        if not isinstance(name, str):
            raise TypeError(f"changed module names must be strings, got {name!r}")
        if name not in g:
            raise ValueError(f"changed module is not in the graph: {name!r}")
        seeds.add(name)
    seen = set(seeds)
    queue = deque(sorted(seeds))
    while queue:
        node = queue.popleft()
        for dependent in reverse[node]:
            if dependent not in seen:
                seen.add(dependent)
                queue.append(dependent)
    return sorted(seen)


def build_summary(graph: Mapping[str, Iterable[str]], changed: Iterable[str] = ()) -> dict:
    """Return a structured summary with the keys ``node_count``, ``edge_count``,
    ``cycles``, ``waves`` and ``impacted_modules``."""
    g = normalize_graph(graph)
    return {
        "node_count": len(g),
        "edge_count": sum(len(deps) for deps in g.values()),
        "cycles": find_cycles(g),
        "waves": topological_waves(g),
        "impacted_modules": impacted_modules(g, changed),
    }


def summary_to_json(summary: dict) -> str:
    """Serialise a summary dict to deterministic, indented JSON."""
    return json.dumps(summary, indent=2, sort_keys=True)


def analyze_repository(root: PathLike, changed_paths: Iterable[PathLike] = ()) -> dict:
    """Extract the import graph under ``root`` and summarise it.

    ``changed_paths`` are file paths (absolute or relative to ``root``). Those
    that map to indexed modules seed the impact analysis; others are ignored.
    """
    graph = build_graph(root)
    changed = modules_for_paths(changed_paths, root, graph)
    return build_summary(graph, changed)
