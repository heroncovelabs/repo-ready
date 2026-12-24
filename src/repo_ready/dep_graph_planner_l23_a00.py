"""Cycle detection, topological wave planning and change-impact queries.

Graphs are mappings ``module -> iterable of modules it depends on`` (as
produced by :mod:`repo_ready.dep_graph_ast_l23_a00`).  Edge targets that are
not keys are treated as nodes without dependencies.

* :func:`find_cycles` returns strongly connected components that form import
  cycles (more than one member, or a self-loop), each sorted, the list sorted.
* :func:`plan_waves` runs Kahn's algorithm over the SCC condensation so that a
  module's dependencies always land in an earlier wave; members of a cycle
  share a wave.  Every wave is sorted lexicographically.
* :func:`impacted_modules` returns the changed modules plus everything that
  transitively imports them - the minimal set that must be re-validated.
* :func:`build_summary` / :func:`summary_to_json` expose a structured result.
"""

from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_a00 import ModuleGraph

Graph = Mapping[str, Iterable[str]]


def normalize_graph(graph: Graph | ModuleGraph) -> dict[str, tuple[str, ...]]:
    """Return a closed, sorted copy of ``graph`` (every edge target is a key)."""
    edges = graph.edges if isinstance(graph, ModuleGraph) else graph
    out: dict[str, set[str]] = {}
    for node, deps in edges.items():
        out.setdefault(node, set())
        for dep in deps:
            out[node].add(dep)
            out.setdefault(dep, set())
    return {node: tuple(sorted(out[node])) for node in sorted(out)}


def strongly_connected_components(graph: Graph | ModuleGraph) -> list[list[str]]:
    """Return every SCC (iterative Tarjan), members sorted, list sorted."""
    g = normalize_graph(graph)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0
    for start in g:
        if start in index:
            continue
        work: list[tuple[str, int]] = [(start, 0)]
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, pos = work[-1]
            deps = g[node]
            if pos < len(deps):
                work[-1] = (node, pos + 1)
                dep = deps[pos]
                if dep not in index:
                    index[dep] = low[dep] = counter
                    counter += 1
                    stack.append(dep)
                    on_stack.add(dep)
                    work.append((dep, 0))
                elif dep in on_stack:
                    low[node] = min(low[node], index[dep])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                comp: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    comp.append(member)
                    if member == node:
                        break
                components.append(sorted(comp))
    return sorted(components)


def find_cycles(graph: Graph | ModuleGraph) -> list[list[str]]:
    """Return canonical import cycles: sorted SCCs of size > 1 or with a self-loop."""
    g = normalize_graph(graph)
    return [
        comp for comp in strongly_connected_components(g)
        if len(comp) > 1 or comp[0] in g[comp[0]]
    ]


def plan_waves(graph: Graph | ModuleGraph) -> list[list[str]]:
    """Partition modules into dependency-ordered waves using Kahn's algorithm.

    Wave ``0`` holds modules with no dependencies; each later wave only
    depends on earlier waves.  Cycle members are condensed into one unit and
    placed in the same wave.  Each wave is sorted lexicographically.
    """
    g = normalize_graph(graph)
    if not g:
        return []
    comps = strongly_connected_components(g)
    comp_of = {member: i for i, comp in enumerate(comps) for member in comp}
    remaining: dict[int, int] = {i: 0 for i in range(len(comps))}
    dependents: dict[int, set[int]] = {i: set() for i in range(len(comps))}
    for node, deps in g.items():
        src = comp_of[node]
        for dep in deps:
            dst = comp_of[dep]
            if dst != src and src not in dependents[dst]:
                dependents[dst].add(src)
                remaining[src] += 1
    ready = sorted((i for i, count in remaining.items() if count == 0), key=lambda i: comps[i])
    waves: list[list[str]] = []
    while ready:
        waves.append(sorted(member for i in ready for member in comps[i]))
        nxt: list[int] = []
        for i in ready:
            for j in dependents[i]:
                remaining[j] -= 1
                if remaining[j] == 0:
                    nxt.append(j)
        ready = sorted(nxt, key=lambda i: comps[i])
    return waves


def reverse_graph(graph: Graph | ModuleGraph) -> dict[str, tuple[str, ...]]:
    """Return ``module -> sorted modules that import it``."""
    g = normalize_graph(graph)
    rev: dict[str, set[str]] = {node: set() for node in g}
    for node, deps in g.items():
        for dep in deps:
            rev[dep].add(node)
    return {node: tuple(sorted(rev[node])) for node in sorted(rev)}


def modules_for_paths(paths: Iterable[str], modules: Mapping[str, str]) -> list[str]:
    """Map changed file paths to module names using ``modules`` (name -> path).

    A path matches a module whose recorded path equals it or is a trailing
    path component suffix of it (``src/pkg/a.py`` matches ``pkg/a.py``).
    Unknown paths are ignored.
    """
    by_path = {str(PurePosixPath(p)): name for name, p in modules.items()}
    found: set[str] = set()
    for raw in paths:
        pure = PurePosixPath(str(raw).replace("\\", "/"))
        parts = pure.parts
        for start in range(len(parts)):
            candidate = str(PurePosixPath(*parts[start:]))
            if candidate in by_path:
                found.add(by_path[candidate])
                break
    return sorted(found)


def impacted_modules(graph: Graph | ModuleGraph, changed: Iterable[str]) -> list[str]:
    """Return the changed modules plus all their transitive importers, sorted.

    Changed names that are not in the graph are ignored.
    """
    rev = reverse_graph(graph)
    seen: set[str] = set()
    todo = [name for name in changed if name in rev]
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.add(node)
        todo.extend(dep for dep in rev[node] if dep not in seen)
    return sorted(seen)


def impacted_waves(graph: Graph | ModuleGraph, changed: Iterable[str]) -> list[list[str]]:
    """Return :func:`plan_waves` restricted to the impacted modules (empty waves dropped)."""
    hit = set(impacted_modules(graph, changed))
    waves = [[m for m in wave if m in hit] for wave in plan_waves(graph)]
    return [wave for wave in waves if wave]


def build_summary(graph: Graph | ModuleGraph, changed_paths: Iterable[str] | None = None) -> dict:
    """Return a structured, deterministic summary of ``graph``.

    Keys: ``node_count``, ``edge_count``, ``cycles``, ``waves``,
    ``impacted_modules``, ``impacted_waves``, ``changed_modules`` and
    ``parse_errors``.  With ``changed_paths`` omitted, nothing is impacted.
    For a plain mapping, changed paths are matched against module names
    derived from ``.py`` paths.
    """
    g = normalize_graph(graph)
    if isinstance(graph, ModuleGraph):
        modules = graph.modules
        errors = list(graph.parse_errors)
    else:
        modules = {name: name.replace(".", "/") + ".py" for name in g}
        errors = []
    changed = modules_for_paths(changed_paths or [], modules)
    if not isinstance(graph, ModuleGraph):
        pkg_paths = {name: name.replace(".", "/") + "/__init__.py" for name in g}
        changed = sorted(set(changed) | set(modules_for_paths(changed_paths or [], pkg_paths)))
    return {
        "node_count": len(g),
        "edge_count": sum(len(deps) for deps in g.values()),
        "cycles": find_cycles(g),
        "waves": plan_waves(g),
        "changed_modules": changed,
        "impacted_modules": impacted_modules(g, changed),
        "impacted_waves": impacted_waves(g, changed),
        "parse_errors": errors,
    }


def summary_to_json(summary: Mapping[str, object], *, indent: int | None = 2) -> str:
    """Serialize a summary deterministically (sorted keys, trailing newline)."""
    return json.dumps(summary, indent=indent, sort_keys=True) + "\n"
