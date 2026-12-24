"""Cycle detection, execution waves and change impact for module graphs.

All functions take a dependency mapping (module -> modules it imports), as
produced by :func:`repo_ready.dep_graph_ast_l23_b00.build_module_graph`, and
return results that depend only on the graph, never on input order:

* ``find_cycles`` lists strongly connected components that form cycles.
* ``plan_waves`` partitions modules into Kahn topological waves, so every
  module comes after the modules it depends on.  Each cycle is scheduled as a
  single unit, its members sharing one wave.
* ``impacted_modules`` returns the changed modules plus everything that
  transitively imports them.
* ``summarize`` and ``summary_to_json`` combine these into a report.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from repo_ready.dep_graph_ast_l23_b00 import ModuleGraph, normalize_path

Dependencies = Mapping[str, Iterable[str]]


def _adjacency(dependencies: Dependencies) -> dict[str, set[str]]:
    """Return a copy of ``dependencies`` in which every referenced module is a node."""
    adjacency: dict[str, set[str]] = {}
    for module, deps in dependencies.items():
        adjacency.setdefault(module, set()).update(deps)
        for dep in adjacency[module]:
            adjacency.setdefault(dep, set())
    return adjacency


def strongly_connected_components(dependencies: Dependencies) -> list[list[str]]:
    """Return every strongly connected component, members sorted, components sorted.

    Uses an iterative Tarjan traversal, so deep graphs do not hit the
    recursion limit.
    """
    adjacency = _adjacency(dependencies)
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    for root in sorted(adjacency):
        if root in index_of:
            continue
        work: list[tuple[str, list[str]]] = []

        def visit(node: str) -> None:
            index_of[node] = lowlink[node] = len(index_of)
            stack.append(node)
            on_stack.add(node)
            work.append((node, sorted(adjacency[node], reverse=True)))

        visit(root)
        while work:
            node, pending = work[-1]
            if pending:
                child = pending.pop()
                if child not in index_of:
                    visit(child)
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[child])
                continue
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
    return sorted(components)


def find_cycles(dependencies: Dependencies) -> list[list[str]]:
    """Return import cycles as canonical sorted components, ordered by first member.

    A component is a cycle when it has several modules or a self-import.
    """
    adjacency = _adjacency(dependencies)
    return [
        component
        for component in strongly_connected_components(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    ]


def plan_waves(dependencies: Dependencies, only: Iterable[str] | None = None) -> list[list[str]]:
    """Partition modules into topological waves using Kahn's algorithm.

    Wave 0 holds modules with no dependencies; each later wave holds modules
    whose dependencies all sit in earlier waves.  Modules in one cycle are
    placed together in a single wave.  Modules within a wave are sorted.

    When ``only`` is given, waves are restricted to those modules (unknown
    names are ignored) and dependencies outside the subset are treated as
    already satisfied.
    """
    adjacency = _adjacency(dependencies)
    if only is not None:
        keep = set(only) & adjacency.keys()
        adjacency = {module: deps & keep for module, deps in adjacency.items() if module in keep}

    component_of: dict[str, int] = {}
    components = strongly_connected_components(adjacency)
    for number, component in enumerate(components):
        for member in component:
            component_of[member] = number

    remaining = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for module, deps in adjacency.items():
        for dep in deps:
            source, target = component_of[module], component_of[dep]
            if source != target and source not in dependents[target]:
                dependents[target].add(source)
                remaining[source] += 1

    waves: list[list[str]] = []
    ready = [number for number, count in enumerate(remaining) if count == 0]
    while ready:
        waves.append(sorted(member for number in ready for member in components[number]))
        next_ready: list[int] = []
        for number in ready:
            for dependent in dependents[number]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def modules_for_paths(graph: ModuleGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the sorted modules defined by ``changed_paths``; unknown paths are ignored."""
    module_of = {path: module for module, path in graph.modules.items()}
    return sorted({module_of[path] for path in map(normalize_path, changed_paths) if path in module_of})


def impacted_modules(graph: ModuleGraph, changed_paths: Iterable[str]) -> list[str]:
    """Return the minimal sorted set of modules affected by ``changed_paths``.

    That is the changed modules plus every module that imports one of them,
    directly or transitively.
    """
    importers: dict[str, set[str]] = {}
    for module, deps in graph.dependencies.items():
        for dep in deps:
            importers.setdefault(dep, set()).add(module)

    impacted = set(modules_for_paths(graph, changed_paths))
    pending = list(impacted)
    while pending:
        for importer in importers.get(pending.pop(), ()):
            if importer not in impacted:
                impacted.add(importer)
                pending.append(importer)
    return sorted(impacted)


def summarize(graph: ModuleGraph, changed_paths: Iterable[str] = ()) -> dict[str, Any]:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``.

    ``waves`` covers the whole graph; ``impacted_waves`` schedules only
    ``impacted_modules``.  ``errors`` lists files that failed to parse.
    """
    impacted = impacted_modules(graph, changed_paths)
    return {
        "node_count": len(graph.modules),
        "edge_count": sum(len(deps) for deps in graph.dependencies.values()),
        "cycles": find_cycles(graph.dependencies),
        "waves": plan_waves(graph.dependencies),
        "impacted_modules": impacted,
        "impacted_waves": plan_waves(graph.dependencies, only=impacted),
        "errors": dict(sorted(graph.errors.items())),
    }


def summary_to_json(summary: Mapping[str, Any]) -> str:
    """Serialize ``summary`` as stable, indented JSON with a trailing newline."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"
