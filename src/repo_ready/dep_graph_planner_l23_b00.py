"""Cycle detection, Kahn wave planning and impact analysis over an import graph.

Graph convention: ``graph[m]`` is the collection of modules that ``m`` imports
(its dependencies). Waves are execution levels: every module in wave ``k`` depends
only on modules in earlier waves, so each wave can run in parallel. Modules in a
dependency cycle cannot be ordered; they are reported in ``cycles`` and excluded
from ``waves``.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable, Mapping

from .dep_graph_ast_l23_b00 import build_import_graph

__all__ = [
    "find_cycles",
    "plan_waves",
    "impacted_modules",
    "summarize",
    "to_json",
]


def _normalise(graph: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    """Validate a graph and return it with sorted, de-duplicated edges.

    Every dependency must itself be a key, so the graph is closed.
    """
    if not isinstance(graph, Mapping):
        raise TypeError("graph must be a mapping of module to dependencies")
    result: dict[str, tuple[str, ...]] = {}
    for node in sorted(graph):
        if not isinstance(node, str) or not node:
            raise ValueError("module names must be non-empty strings")
        deps = graph[node]
        if isinstance(deps, str):
            raise TypeError(f"dependencies of {node!r} must be a collection, not a string")
        clean = sorted(set(deps))
        for dep in clean:
            if not isinstance(dep, str) or not dep:
                raise ValueError(f"invalid dependency of {node!r}: {dep!r}")
            if dep not in graph:
                raise ValueError(f"{node!r} depends on unknown module {dep!r}")
        result[node] = tuple(clean)
    return result


def find_cycles(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return strongly connected components that form cycles, canonically sorted.

    A component is reported when it has more than one module, or a single module
    that imports itself. Each component is a sorted list of module names; the
    list of components is sorted by their first element. Uses iterative Tarjan.
    """
    g = _normalise(graph)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0

    for root in g:
        if root in index:
            continue
        work: list[tuple[str, int]] = [(root, 0)]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, child_pos = work[-1]
            deps = g[node]
            if child_pos < len(deps):
                work[-1] = (node, child_pos + 1)
                child = deps[child_pos]
                if child not in index:
                    index[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, 0))
                elif child in on_stack:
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
                    if len(component) > 1 or node in g[node]:
                        components.append(sorted(component))

    return sorted(components, key=lambda comp: comp[0])


def plan_waves(graph: Mapping[str, Iterable[str]]) -> dict[str, object]:
    """Partition acyclic modules into Kahn execution waves.

    Returns ``{"waves": [[...], ...], "cyclic": [...]}``. Wave 0 holds modules with no
    dependencies; wave ``k`` holds modules whose dependencies all lie in earlier
    waves, and is sorted lexicographically. Modules that belong to or depend on a
    cycle are left out of ``waves`` and listed (sorted) in ``cyclic``.
    """
    g = _normalise(graph)
    remaining = {node: len(deps) for node, deps in g.items()}
    dependents: dict[str, list[str]] = {node: [] for node in g}
    for node, deps in g.items():
        for dep in deps:
            dependents[dep].append(node)

    current = sorted(node for node, count in remaining.items() if count == 0)
    waves: list[list[str]] = []
    placed: set[str] = set()
    while current:
        waves.append(current)
        placed.update(current)
        nxt: set[str] = set()
        for node in current:
            for parent in dependents[node]:
                remaining[parent] -= 1
                if remaining[parent] == 0:
                    nxt.add(parent)
        current = sorted(nxt)

    cyclic = sorted(node for node in g if node not in placed)
    return {"waves": waves, "cyclic": cyclic}


def impacted_modules(
    graph: Mapping[str, Iterable[str]], changed: Iterable[str]
) -> list[str]:
    """Return changed modules plus every module that transitively imports them.

    ``changed`` must name modules present in the graph; unknown names raise
    ``ValueError``. The result is sorted lexicographically. An empty ``changed``
    yields an empty list.
    """
    g = _normalise(graph)
    if isinstance(changed, str):
        raise TypeError("changed must be an iterable of module names, not a string")
    seeds = set(changed)
    for name in seeds:
        if name not in g:
            raise ValueError(f"changed module {name!r} is not in the graph")

    reverse: dict[str, list[str]] = {node: [] for node in g}
    for node, deps in g.items():
        for dep in deps:
            reverse[dep].append(node)

    seen: set[str] = set(seeds)
    queue: deque[str] = deque(sorted(seeds))
    while queue:
        node = queue.popleft()
        for parent in reverse[node]:
            if parent not in seen:
                seen.add(parent)
                queue.append(parent)
    return sorted(seen)


def summarize(
    graph: Mapping[str, Iterable[str]], changed: Iterable[str] = ()
) -> dict[str, object]:
    """Return a structured summary dict of the graph.

    Keys: ``node_count``, ``edge_count`` (distinct import edges), ``cycles``,
    ``waves``, ``cyclic`` (modules outside the waves) and ``impacted_modules``.
    """
    g = _normalise(graph)
    changed_list = list(changed)
    plan = plan_waves(g)
    return {
        "node_count": len(g),
        "edge_count": sum(len(deps) for deps in g.values()),
        "cycles": find_cycles(g),
        "waves": plan["waves"],
        "cyclic": plan["cyclic"],
        "impacted_modules": impacted_modules(g, changed_list),
    }


def to_json(summary: Mapping[str, object]) -> str:
    """Serialise a summary dict to deterministic, indented JSON."""
    if not isinstance(summary, Mapping):
        raise TypeError("summary must be a mapping")
    return json.dumps(summary, indent=2, sort_keys=True)


def analyze_sources(
    sources: Mapping[str, str], changed_paths: Iterable[str] = ()
) -> dict[str, object]:
    """Build the graph from file contents and summarise it.

    ``changed_paths`` are repo-relative file paths; each is mapped to its module
    name before impact analysis. Paths not present in ``sources`` raise ``ValueError``.
    """
    from .dep_graph_ast_l23_b00 import path_to_module

    graph = build_import_graph(sources)
    modules: list[str] = []
    for path in changed_paths:
        if path not in sources:
            raise ValueError(f"changed path {path!r} is not in the sources")
        modules.append(path_to_module(path)[0])
    return summarize(graph, modules)
