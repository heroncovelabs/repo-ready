"""Cycle detection, execution wave planning and impact analysis for import graphs.

The graph is a mapping ``module -> modules it imports`` (as produced by
:mod:`repo_ready.dep_graph_ast_l23_c00`).  A dependency must be handled before
every module that imports it, so waves run from leaves to roots:

- ``find_cycles`` returns the strongly connected components that form import
  cycles (more than one module, or a module listed as importing itself), each
  sorted, and the list sorted;
- ``plan_waves`` partitions modules with Kahn's algorithm over the graph's
  condensation; every module of one cycle lands in the same wave and each wave
  is sorted lexicographically;
- ``impacted_modules`` returns the minimal set of modules that must be
  re-checked when some files change: the changed modules plus everything that
  transitively imports them;
- ``build_summary`` / ``summary_to_json`` expose the result as a plain dict and
  deterministic JSON.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath

from repo_ready.dep_graph_ast_l23_c00 import DependencyGraph

Edges = Mapping[str, Iterable[str]]


def normalize_edges(edges: Edges) -> dict[str, list[str]]:
    """Return a closed, sorted adjacency mapping that includes every referenced node."""
    nodes: set[str] = set(edges)
    for targets in edges.values():
        nodes.update(targets)
    return {node: sorted(set(edges.get(node, ()))) for node in sorted(nodes)}


def strongly_connected_components(edges: Edges) -> list[list[str]]:
    """Return every strongly connected component (sorted members), sorted canonically.

    Iterative Tarjan's algorithm, so deep graphs do not hit the recursion limit.
    """
    graph = normalize_edges(edges)
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0

    for start in graph:
        if start in index_of:
            continue
        work: list[tuple[str, int]] = [(start, 0)]
        while work:
            node, pos = work.pop()
            if pos == 0:
                index_of[node] = lowlink[node] = counter
                counter += 1
                stack.append(node)
                on_stack.add(node)
            targets = graph[node]
            recursed = False
            while pos < len(targets):
                nxt = targets[pos]
                pos += 1
                if nxt not in index_of:
                    work.append((node, pos))
                    work.append((nxt, 0))
                    recursed = True
                    break
                if nxt in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[nxt])
            if recursed:
                continue
            if lowlink[node] == index_of[node]:
                comp: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    comp.append(member)
                    if member == node:
                        break
                components.append(sorted(comp))
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
    return sorted(components)


def find_cycles(edges: Edges) -> list[list[str]]:
    """Return the import cycles as canonical sorted strongly connected components."""
    graph = normalize_edges(edges)
    cycles = []
    for comp in strongly_connected_components(graph):
        if len(comp) > 1 or comp[0] in graph[comp[0]]:
            cycles.append(comp)
    return cycles


def plan_waves(edges: Edges, nodes: Iterable[str] | None = None) -> list[list[str]]:
    """Partition modules into dependency-first execution waves (Kahn's algorithm).

    A module appears in a wave strictly after every module it imports, except
    that members of one cycle share a wave.  When ``nodes`` is given, only those
    modules are planned (edges to other modules are ignored).
    """
    graph = normalize_edges(edges)
    if nodes is not None:
        keep = set(nodes)
        graph = {n: [t for t in ts if t in keep] for n, ts in graph.items() if n in keep}
        for n in sorted(keep - set(graph)):
            graph[n] = []
        graph = dict(sorted(graph.items()))
    components = strongly_connected_components(graph)
    comp_of: dict[str, int] = {}
    for idx, comp in enumerate(components):
        for member in comp:
            comp_of[member] = idx

    # Condensation edges: dependency component -> dependent component.
    dependents: dict[int, set[int]] = {idx: set() for idx in range(len(components))}
    pending: dict[int, int] = {idx: 0 for idx in range(len(components))}
    for node, targets in graph.items():
        src = comp_of[node]
        for target in targets:
            dep = comp_of[target]
            if dep != src and src not in dependents[dep]:
                dependents[dep].add(src)
                pending[src] += 1

    waves: list[list[str]] = []
    ready = sorted(idx for idx, count in pending.items() if count == 0)
    while ready:
        wave = sorted(member for idx in ready for member in components[idx])
        waves.append(wave)
        nxt: set[int] = set()
        for idx in ready:
            for dependent in dependents[idx]:
                pending[dependent] -= 1
                if pending[dependent] == 0:
                    nxt.add(dependent)
        ready = sorted(nxt)
    return waves


def reverse_edges(edges: Edges) -> dict[str, list[str]]:
    """Return ``module -> sorted modules that import it``."""
    graph = normalize_edges(edges)
    reverse: dict[str, set[str]] = {node: set() for node in graph}
    for node, targets in graph.items():
        for target in targets:
            reverse[target].add(node)
    return {node: sorted(importers) for node, importers in reverse.items()}


def resolve_changed_paths(
    changed_paths: Iterable[str], modules: Mapping[str, str]
) -> tuple[list[str], list[str]]:
    """Map changed file paths (or dotted module names) to modules.

    Returns ``(sorted changed modules, sorted unmatched inputs)``.
    """
    by_path = {str(PurePosixPath(path)): name for name, path in modules.items()}
    matched: set[str] = set()
    unknown: set[str] = set()
    for raw in changed_paths:
        text = str(raw).replace("\\", "/")
        while text.startswith("./"):
            text = text[2:]
        key = str(PurePosixPath(text)) if text else text
        if key in by_path:
            matched.add(by_path[key])
        elif text in modules:
            matched.add(text)
        else:
            unknown.add(str(raw))
    return sorted(matched), sorted(unknown)


def impacted_modules(edges: Edges, changed_modules: Iterable[str]) -> list[str]:
    """Return the changed modules plus every module that transitively imports one."""
    reverse = reverse_edges(edges)
    seen: set[str] = set()
    frontier = [m for m in changed_modules if m in reverse]
    while frontier:
        node = frontier.pop()
        if node in seen:
            continue
        seen.add(node)
        frontier.extend(dep for dep in reverse[node] if dep not in seen)
    return sorted(seen)


def build_summary(graph: DependencyGraph, changed_paths: Iterable[str] | None = None) -> dict:
    """Return a deterministic summary of the graph and, optionally, of an impact query."""
    edges = {name: graph.edges.get(name, []) for name in graph.modules}
    cycles = find_cycles(edges)
    waves = plan_waves(edges)
    changed: list[str] = []
    unknown: list[str] = []
    impacted: list[str] = []
    impacted_waves: list[list[str]] = []
    if changed_paths is not None:
        changed, unknown = resolve_changed_paths(changed_paths, graph.modules)
        impacted = impacted_modules(edges, changed)
        impacted_waves = plan_waves(edges, impacted)
    return {
        "node_count": graph.node_count,
        "edge_count": graph.edge_count,
        "cycles": cycles,
        "waves": waves,
        "changed_modules": changed,
        "unknown_changed_paths": unknown,
        "impacted_modules": impacted,
        "impacted_waves": impacted_waves,
        "errors": [dict(err) for err in graph.errors],
    }


def summary_to_json(summary: Mapping, *, indent: int | None = 2) -> str:
    """Serialize a summary deterministically (sorted keys, trailing newline)."""
    return json.dumps(summary, indent=indent, sort_keys=True) + "\n"
