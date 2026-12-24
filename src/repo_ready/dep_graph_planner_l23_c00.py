"""Cycle detection, execution waves and change impact for a module dependency graph.

All functions take ``edges``, a mapping of module -> modules it imports (as
produced by :mod:`repo_ready.dep_graph_ast_l23_c00`), and return sorted lists,
so results are deterministic regardless of input ordering.

- ``find_cycles`` returns the strongly connected components that form import
  cycles, each sorted, in sorted order.
- ``plan_waves`` partitions modules into Kahn topological waves: every module
  appears after all modules it depends on.  Each import cycle is collapsed
  into a single unit, so its members share one wave.
- ``impacted_modules`` returns the minimal set of modules affected by a list
  of changed files: the changed modules plus everything that transitively
  imports them.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath

from repo_ready.dep_graph_ast_l23_c00 import DependencyGraph

Edges = Mapping[str, Iterable[str]]


def find_cycles(edges: Edges) -> list[list[str]]:
    """Return the import cycles in ``edges`` as sorted strongly connected components."""
    return sorted(
        component
        for component in _strongly_connected_components(edges)
        if len(component) > 1 or component[0] in _dependencies(edges, component[0])
    )


def plan_waves(edges: Edges, *, only: Iterable[str] | None = None) -> list[list[str]]:
    """Partition modules into dependency-ordered waves, each sorted lexicographically.

    With ``only``, the waves cover just those modules, ordered by the
    dependencies among them.
    """
    nodes = _nodes(edges)
    if only is not None:
        selected = set(only) & set(nodes)
        edges = {node: [dep for dep in _dependencies(edges, node) if dep in selected] for node in sorted(selected)}
        nodes = sorted(selected)

    unit_of: dict[str, int] = {}
    units = _strongly_connected_components(edges)
    for index, component in enumerate(units):
        for node in component:
            unit_of[node] = index

    pending = {index: set() for index in range(len(units))}
    dependents: dict[int, set[int]] = {index: set() for index in range(len(units))}
    for node in nodes:
        for dep in _dependencies(edges, node):
            if unit_of[dep] != unit_of[node]:
                pending[unit_of[node]].add(unit_of[dep])
                dependents[unit_of[dep]].add(unit_of[node])

    waves: list[list[str]] = []
    ready = [index for index, deps in pending.items() if not deps]
    while ready:
        waves.append(sorted(node for index in ready for node in units[index]))
        next_ready: list[int] = []
        for index in ready:
            for dependent in dependents[index]:
                pending[dependent].discard(index)
                if not pending[dependent]:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def impacted_modules(graph: DependencyGraph, changed_paths: Iterable[str | os.PathLike[str]]) -> list[str]:
    """Return the sorted modules affected by ``changed_paths``.

    Paths may be relative to the graph root or absolute; paths that are not
    modules of the graph (non-Python files, unparsable files) are ignored.
    """
    module_by_path = {path: module for module, path in graph.modules.items()}
    dependents: dict[str, set[str]] = {node: set() for node in _nodes(graph.edges)}
    for node, deps in graph.edges.items():
        for dep in deps:
            dependents[dep].add(node)

    stack = sorted(
        module_by_path[relpath]
        for relpath in (_relative_path(graph.root, path) for path in changed_paths)
        if relpath in module_by_path
    )
    impacted = set(stack)
    while stack:
        for dependent in dependents.get(stack.pop(), ()):
            if dependent not in impacted:
                impacted.add(dependent)
                stack.append(dependent)
    return sorted(impacted)


def build_summary(graph: DependencyGraph, changed_paths: Iterable[str | os.PathLike[str]] = ()) -> dict:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``.

    Keys: ``node_count``, ``edge_count``, ``cycles``, ``waves``,
    ``impacted_modules``, ``impacted_waves`` (the waves restricted to the
    impacted modules) and ``parse_errors``.
    """
    impacted = impacted_modules(graph, changed_paths)
    return {
        "node_count": len(_nodes(graph.edges)),
        "edge_count": sum(len(set(deps)) for deps in graph.edges.values()),
        "cycles": find_cycles(graph.edges),
        "waves": plan_waves(graph.edges),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(graph.edges, only=impacted),
        "parse_errors": list(graph.parse_errors),
    }


def summary_to_json(summary: Mapping) -> str:
    """Serialize a summary from :func:`build_summary` as stable, indented JSON."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _nodes(edges: Edges) -> list[str]:
    nodes = set(edges)
    for deps in edges.values():
        nodes.update(deps)
    return sorted(nodes)


def _dependencies(edges: Edges, node: str) -> list[str]:
    return sorted(set(edges.get(node, ())))


def _strongly_connected_components(edges: Edges) -> list[list[str]]:
    """Iterative Tarjan's algorithm; each component is returned sorted."""
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []

    for start in _nodes(edges):
        if start in index_of:
            continue
        work = [(start, iter(_dependencies(edges, start)))]
        index_of[start] = lowlink[start] = len(index_of)
        stack.append(start)
        on_stack.add(start)
        while work:
            node, deps = work[-1]
            for dep in deps:
                if dep not in index_of:
                    index_of[dep] = lowlink[dep] = len(index_of)
                    stack.append(dep)
                    on_stack.add(dep)
                    work.append((dep, iter(_dependencies(edges, dep))))
                    break
                if dep in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[dep])
            else:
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


def _relative_path(root: Path, path: str | os.PathLike[str]) -> str:
    text = os.fspath(path).replace("\\", "/")
    candidate = Path(text)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(root).as_posix()
        except ValueError:
            return text
    return PurePosixPath(text).as_posix()
