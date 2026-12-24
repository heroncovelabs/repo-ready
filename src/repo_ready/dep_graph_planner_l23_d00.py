"""Cycle detection, Kahn wave planning and change-impact queries over a dependency graph.

Graphs are mappings ``module -> iterable of modules it depends on``.  Targets
that are not keys are added as nodes without dependencies.

- ``find_cycles`` returns the strongly connected components that form import
  cycles (more than one module, or a module depending on itself), each sorted,
  in sorted order.
- ``plan_waves`` partitions modules into execution waves with Kahn's
  algorithm over the component condensation: every module comes in a later
  wave than everything it depends on, and modules of one cycle share a wave.
  Each wave is sorted lexicographically.
- ``impacted_modules`` maps changed file paths to modules and returns them
  plus every transitive dependent, sorted.
- ``build_summary`` / ``summary_to_json`` give a structured, deterministic report.
"""

from __future__ import annotations

import json
from typing import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_d00 import DependencyGraph, module_name_for_path, normalize_path

Graph = Mapping[str, Iterable[str]]


def normalize_graph(graph: Graph) -> dict[str, list[str]]:
    """Return ``graph`` with every node present as a key and sorted, de-duplicated targets."""
    result: dict[str, set[str]] = {}
    for source, targets in graph.items():
        bucket = result.setdefault(source, set())
        for target in targets:
            bucket.add(target)
            result.setdefault(target, set())
    return {node: sorted(result[node]) for node in sorted(result)}


def strongly_connected_components(graph: Graph) -> list[list[str]]:
    """Return every strongly connected component (singletons included), each sorted, sorted."""
    adjacency = normalize_graph(graph)
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0

    for start in adjacency:
        if start in index_of:
            continue
        work: list[tuple[str, int]] = [(start, 0)]
        index_of[start] = lowlink[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, position = work[-1]
            targets = adjacency[node]
            if position < len(targets):
                work[-1] = (node, position + 1)
                target = targets[position]
                if target not in index_of:
                    index_of[target] = lowlink[target] = counter
                    counter += 1
                    stack.append(target)
                    on_stack.add(target)
                    work.append((target, 0))
                elif target in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[target])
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


def find_cycles(graph: Graph) -> list[list[str]]:
    """Return the canonical import cycles of ``graph``: sorted SCCs that contain a cycle."""
    adjacency = normalize_graph(graph)
    return [
        component
        for component in strongly_connected_components(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    ]


def plan_waves(graph: Graph) -> list[list[str]]:
    """Partition the modules into dependency-ordered waves (dependencies first).

    Cycles are condensed so that their members share one wave; the result
    therefore always covers every node exactly once.
    """
    adjacency = normalize_graph(graph)
    components = strongly_connected_components(adjacency)
    component_of = {member: i for i, comp in enumerate(components) for member in comp}
    pending: dict[int, set[int]] = {i: set() for i in range(len(components))}
    dependents: dict[int, set[int]] = {i: set() for i in range(len(components))}
    for node, targets in adjacency.items():
        for target in targets:
            a, b = component_of[node], component_of[target]
            if a != b:
                pending[a].add(b)
                dependents[b].add(a)

    waves: list[list[str]] = []
    ready = [i for i in pending if not pending[i]]
    while ready:
        waves.append(sorted(member for i in ready for member in components[i]))
        next_ready: list[int] = []
        for i in ready:
            for dependent in dependents[i]:
                pending[dependent].discard(i)
                if not pending[dependent]:
                    next_ready.append(dependent)
        ready = sorted(set(next_ready))
    return waves


def reverse_graph(graph: Graph) -> dict[str, list[str]]:
    """Return ``target -> sorted modules depending on it`` for every node."""
    adjacency = normalize_graph(graph)
    reverse: dict[str, set[str]] = {node: set() for node in adjacency}
    for node, targets in adjacency.items():
        for target in targets:
            reverse[target].add(node)
    return {node: sorted(reverse[node]) for node in sorted(reverse)}


def modules_for_paths(changed_paths: Iterable[str], modules: Mapping[str, str] | None = None) -> list[str]:
    """Map changed file paths to module names, sorted; unknown or non-module paths are dropped.

    With ``modules`` (module -> relative path) given, paths are matched against
    it exactly; otherwise names are derived from the path alone.
    """
    found: set[str] = set()
    path_to_module = {normalize_path(path): name for name, path in (modules or {}).items()}
    for raw in changed_paths:
        path = normalize_path(raw)
        if modules is not None:
            if path in path_to_module:
                found.add(path_to_module[path])
            continue
        mapped = module_name_for_path(path)
        if mapped is not None:
            found.add(mapped[0])
    return sorted(found)


def impacted_modules(
    graph: Graph,
    changed_paths: Iterable[str],
    modules: Mapping[str, str] | None = None,
) -> list[str]:
    """Return the minimal sorted set of modules affected by ``changed_paths``.

    That is the changed modules present in ``graph`` plus every module that
    transitively depends on one of them.
    """
    reverse = reverse_graph(graph)
    seeds = [name for name in modules_for_paths(changed_paths, modules) if name in reverse]
    seen = set(seeds)
    frontier = list(seeds)
    while frontier:
        node = frontier.pop()
        for dependent in reverse[node]:
            if dependent not in seen:
                seen.add(dependent)
                frontier.append(dependent)
    return sorted(seen)


def impacted_waves(graph: Graph, changed_paths: Iterable[str], modules: Mapping[str, str] | None = None) -> list[list[str]]:
    """Return ``plan_waves`` restricted to the impacted modules, dropping empty waves."""
    impacted = set(impacted_modules(graph, changed_paths, modules))
    return [[m for m in wave if m in impacted] for wave in plan_waves(graph) if impacted.intersection(wave)]


def build_summary(
    graph: DependencyGraph | Graph,
    changed_paths: Iterable[str] | None = None,
) -> dict:
    """Return a deterministic summary dict of ``graph``.

    Keys: ``node_count``, ``edge_count``, ``cycles``, ``waves``,
    ``impacted_modules`` (empty without ``changed_paths``), ``impacted_waves``
    and ``parse_errors``.
    """
    if isinstance(graph, DependencyGraph):
        adjacency = normalize_graph({**{name: [] for name in graph.modules}, **graph.edges})
        modules: Mapping[str, str] | None = graph.modules
        errors = list(graph.parse_errors)
    else:
        adjacency = normalize_graph(graph)
        modules = None
        errors = []
    changed = list(changed_paths or [])
    return {
        "node_count": len(adjacency),
        "edge_count": sum(len(targets) for targets in adjacency.values()),
        "cycles": find_cycles(adjacency),
        "waves": plan_waves(adjacency),
        "impacted_modules": impacted_modules(adjacency, changed, modules),
        "impacted_waves": impacted_waves(adjacency, changed, modules),
        "parse_errors": errors,
    }


def summary_to_json(summary: Mapping) -> str:
    """Serialize ``summary`` as stable, sorted-key, indented JSON with a trailing newline."""
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"
