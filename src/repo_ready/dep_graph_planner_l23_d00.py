"""Cycle detection, Kahn wave planning and impact analysis over import graphs.

A graph is a mapping ``module -> iterable of modules it depends on``. Every
dependency must itself be a key of the graph, and self-dependencies are
rejected. ``build_dependency_graph`` from the AST module produces such graphs.

Waves are dependency-first: wave 0 holds modules that import nothing internal,
and each later wave only imports modules from earlier waves. Strongly connected
components (import cycles) are planned as a unit, so cyclic modules share a wave.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Iterable, Mapping, Sequence

from .dep_graph_ast_l23_d00 import DepGraphError, build_dependency_graph, module_name_for_path

__all__ = [
    "validate_graph",
    "strongly_connected_components",
    "find_cycles",
    "plan_waves",
    "impacted_modules",
    "summarize",
    "analyze_sources",
    "to_json",
]


def validate_graph(graph: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """Validate a graph and return a normalised copy with sorted, unique dependency lists.

    Raises :class:`DepGraphError` for a non-mapping graph, empty or non-string
    module names, non-string dependencies, dependencies missing from the graph,
    and self-dependencies.
    """
    if not isinstance(graph, Mapping):
        raise DepGraphError("graph must be a mapping of module to dependencies")
    for module, deps in graph.items():
        if not isinstance(module, str) or not module:
            raise DepGraphError(f"module names must be non-empty strings: {module!r}")
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Iterable):
            raise DepGraphError(f"dependencies of {module!r} must be an iterable of names")
    normalised: dict[str, list[str]] = {}
    for module in sorted(graph):
        deps_list = []
        for dep in graph[module]:
            if not isinstance(dep, str) or not dep:
                raise DepGraphError(f"dependency of {module!r} must be a non-empty string")
            if dep == module:
                raise DepGraphError(f"module {module!r} depends on itself")
            if dep not in graph:
                raise DepGraphError(f"module {module!r} depends on unknown module {dep!r}")
            deps_list.append(dep)
        normalised[module] = sorted(set(deps_list))
    return normalised


def strongly_connected_components(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return the strongly connected components (Tarjan, iterative), canonically ordered.

    Each component is a sorted list of module names, and the components are
    sorted by their first member. Singletons are included.
    """
    g = validate_graph(graph)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0

    for root in sorted(g):
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work: list[tuple[str, int]] = [(root, 0)]
        while work:
            node, pos = work[-1]
            deps = g[node]
            if pos < len(deps):
                work[-1] = (node, pos + 1)
                nxt = deps[pos]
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
                    comp: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        comp.append(member)
                        if member == node:
                            break
                    components.append(sorted(comp))
    return sorted(components, key=lambda c: c[0])


def find_cycles(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return the import cycles: strongly connected components with more than one module."""
    return [comp for comp in strongly_connected_components(graph) if len(comp) > 1]


def plan_waves(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Partition modules into dependency-first execution waves using Kahn's algorithm.

    Cycles are collapsed into single components first, so the planner always
    terminates. Each wave is a lexicographically sorted list of module names.
    Modules in wave ``k`` depend only on modules in waves ``< k``, except for
    members of the same cycle, which share a wave.
    """
    g = validate_graph(graph)
    comps = strongly_connected_components(g)
    comp_of = {m: i for i, comp in enumerate(comps) for m in comp}

    remaining = [0] * len(comps)
    dependents: list[set[int]] = [set() for _ in comps]
    for i, comp in enumerate(comps):
        targets = {comp_of[d] for m in comp for d in g[m] if comp_of[d] != i}
        remaining[i] = len(targets)
        for j in targets:
            dependents[j].add(i)

    waves: list[list[str]] = []
    ready = deque(sorted(i for i in range(len(comps)) if remaining[i] == 0))
    while ready:
        current = sorted(ready)
        ready.clear()
        waves.append(sorted(m for i in current for m in comps[i]))
        released: set[int] = set()
        for i in current:
            for j in dependents[i]:
                remaining[j] -= 1
                if remaining[j] == 0:
                    released.add(j)
        ready.extend(sorted(released))
    return waves


def impacted_modules(graph: Mapping[str, Iterable[str]], changed: Iterable[str]) -> list[str]:
    """Return the sorted set of changed modules plus every module that transitively imports them.

    Names in ``changed`` that are not graph modules are ignored. Passing no
    changed modules returns an empty list.
    """
    g = validate_graph(graph)
    if isinstance(changed, str):
        raise DepGraphError("changed must be an iterable of module names, not a string")
    reverse: dict[str, set[str]] = {m: set() for m in g}
    for module, deps in g.items():
        for dep in deps:
            reverse[dep].add(module)

    seeds = {name for name in changed if isinstance(name, str) and name in g}
    seen = set(seeds)
    queue = deque(sorted(seeds))
    while queue:
        current = queue.popleft()
        for parent in sorted(reverse[current]):
            if parent not in seen:
                seen.add(parent)
                queue.append(parent)
    return sorted(seen)


def summarize(graph: Mapping[str, Iterable[str]], changed_paths: Sequence[str] = ()) -> dict:
    """Return the structured summary for a graph and a list of changed repo-relative paths.

    The result has ``node_count``, ``edge_count``, ``cycles``, ``waves`` and
    ``impacted_modules``. Changed paths that are not ``.py`` files are ignored.
    Malformed ``.py`` paths raise :class:`DepGraphError`.
    """
    g = validate_graph(graph)
    if isinstance(changed_paths, str):
        raise DepGraphError("changed_paths must be a sequence of paths, not a string")
    changed = [
        module_name_for_path(path)
        for path in changed_paths
        if isinstance(path, str) and path.replace("\\", "/").endswith(".py")
    ]
    return {
        "node_count": len(g),
        "edge_count": sum(len(deps) for deps in g.values()),
        "cycles": find_cycles(g),
        "waves": plan_waves(g),
        "impacted_modules": impacted_modules(g, changed),
    }


def analyze_sources(sources: Mapping[str, str], changed_paths: Sequence[str] = ()) -> dict:
    """Extract the import graph from ``sources`` and return its :func:`summarize` result."""
    return summarize(build_dependency_graph(sources), changed_paths)


def to_json(summary: Mapping) -> str:
    """Serialise a summary to deterministic, key-sorted, indented JSON."""
    return json.dumps(summary, indent=2, sort_keys=True)
