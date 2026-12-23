"""Cycle detection, execution waves and change impact for module graphs.

Graphs map each module to the modules it depends on.  ``find_cycles``
returns strongly connected components that form cycles, each sorted, in
sorted order.  ``plan_waves`` runs Kahn's algorithm over the component graph
so dependencies always land in an earlier wave than their dependents;
members of a cycle share one wave.  ``impacted_modules`` maps changed file
paths to modules and returns them plus every transitive dependent.
``build_summary`` and ``summary_to_json`` combine these into a deterministic
report.  Every list in the output is sorted, independent of input order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .dep_graph_ast_l23_a00 import ModuleGraph, normalize_path


def find_cycles(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return the cycles of ``graph`` as sorted member lists, in sorted order.

    A cycle is a strongly connected component with several members or a
    self-loop.  Dependencies missing from ``graph``'s keys count as nodes.
    """
    adjacency = _normalize(graph)
    return sorted(
        component
        for component in _strongly_connected_components(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    )


def plan_waves(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Partition ``graph`` into execution waves, dependencies first.

    Wave 0 holds modules without dependencies; each later wave holds modules
    whose dependencies all sit in earlier waves.  Cycles are collapsed so
    their members run together in a single wave.  Each wave is sorted.
    """
    adjacency = _normalize(graph)
    components = _strongly_connected_components(adjacency)
    component_of = {member: index for index, component in enumerate(components) for member in component}

    remaining = [0] * len(components)
    dependents: list[set[int]] = [set() for _ in components]
    for node, targets in adjacency.items():
        for target in targets:
            source_component, target_component = component_of[node], component_of[target]
            if source_component != target_component and source_component not in dependents[target_component]:
                dependents[target_component].add(source_component)
                remaining[source_component] += 1

    ready = [index for index, count in enumerate(remaining) if count == 0]
    waves: list[list[str]] = []
    while ready:
        waves.append(sorted(member for index in ready for member in components[index]))
        next_ready: list[int] = []
        for index in ready:
            for dependent in dependents[index]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    next_ready.append(dependent)
        ready = next_ready
    return waves


def changed_modules(graph: ModuleGraph, changed_paths: Sequence[str]) -> list[str]:
    """Return the sorted modules of ``graph`` defined by ``changed_paths``.

    Paths are compared after normalization (``./`` prefixes and backslashes
    are ignored); paths that are not modules of ``graph`` are skipped.
    """
    if isinstance(changed_paths, (str, bytes)):
        raise TypeError("changed_paths must be a sequence of paths, not a single string")
    module_by_path = {path: module for module, path in graph.modules.items()}
    found = {module_by_path.get(normalize_path(path).as_posix()) for path in changed_paths}
    return sorted(module for module in found if module is not None)


def impacted_modules(graph: ModuleGraph, changed_paths: Sequence[str]) -> list[str]:
    """Return the changed modules plus all their transitive dependents, sorted.

    This is the minimal set of modules whose behaviour may change: nothing
    outside the reverse dependency closure of the changed modules is included.
    """
    reverse: dict[str, set[str]] = {module: set() for module in graph.modules}
    for module, targets in graph.dependencies.items():
        for target in targets:
            reverse.setdefault(target, set()).add(module)

    impacted = set(changed_modules(graph, changed_paths))
    pending = list(impacted)
    while pending:
        for dependent in reverse.get(pending.pop(), ()):
            if dependent not in impacted:
                impacted.add(dependent)
                pending.append(dependent)
    return sorted(impacted)


def build_summary(graph: ModuleGraph, changed_paths: Sequence[str] = ()) -> dict[str, Any]:
    """Return a JSON-ready summary of ``graph`` and the impact of ``changed_paths``.

    Keys: ``node_count``, ``edge_count``, ``cycles``, ``waves`` (the full
    plan), ``changed_modules``, ``impacted_modules``, ``impacted_waves``
    (the plan restricted to impacted modules, empty waves dropped) and
    ``errors`` (unparsable files).
    """
    waves = plan_waves(graph.dependencies)
    impacted = impacted_modules(graph, changed_paths)
    impacted_set = set(impacted)
    impacted_waves = [kept for wave in waves if (kept := [module for module in wave if module in impacted_set])]
    return {
        "node_count": len(graph.modules),
        "edge_count": graph.edge_count,
        "cycles": find_cycles(graph.dependencies),
        "waves": waves,
        "changed_modules": changed_modules(graph, changed_paths),
        "impacted_modules": impacted,
        "impacted_waves": impacted_waves,
        "errors": dict(sorted(graph.errors.items())),
    }


def summary_to_json(summary: Mapping[str, Any]) -> str:
    """Serialize ``summary`` as stable, indented JSON with a trailing newline."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _normalize(graph: Mapping[str, Iterable[str]]) -> dict[str, set[str]]:
    """Return ``graph`` as an adjacency dict that also lists dependency-only nodes."""
    adjacency: dict[str, set[str]] = {}
    for node, targets in graph.items():
        if isinstance(targets, (str, bytes)):
            raise TypeError("dependencies must be an iterable of module names, not a string")
        dependencies = set(targets)
        adjacency.setdefault(node, set()).update(dependencies)
        for target in dependencies:
            adjacency.setdefault(target, set())
    return adjacency


def _strongly_connected_components(adjacency: Mapping[str, set[str]]) -> list[list[str]]:
    """Return every strongly connected component as a sorted member list.

    Uses an iterative Tarjan traversal visiting nodes in sorted order, so the
    result is deterministic and deep graphs do not hit the recursion limit.
    """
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
    return components
