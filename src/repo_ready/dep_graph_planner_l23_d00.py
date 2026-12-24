"""Cycle detection, execution waves and impact analysis for module import graphs.

A graph is a mapping ``module -> iterable of modules it depends on`` (its
imports).  Targets that are not keys are treated as nodes with no
dependencies of their own.  Self-dependencies are kept as edges.

``find_cycles`` returns the canonical strongly connected components that form
cycles: components with more than one member, or a single member that depends
on itself.  Each component is a sorted list and the list of components is
sorted, so the output is deterministic.

``plan_waves`` partitions the modules into execution waves with Kahn's
algorithm over the condensation of the graph.  Wave 0 holds modules with no
dependencies; every module appears in the first wave after all of its
dependencies, and members of one cycle share a wave.  Each wave is sorted.

``impacted_modules`` returns the changed modules together with every module
that transitively imports one of them, which is the minimal set that must be
re-checked after those changes.  ``summarize_graph`` combines the results into
a plain dictionary and ``summary_to_json`` serialises it deterministically.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

Graph = Mapping[str, Iterable[str]]


def normalize_graph(graph: Graph) -> dict[str, frozenset[str]]:
    """Validate ``graph`` and return ``module -> frozenset of dependencies``.

    Every dependency becomes a node, so the result contains every module that
    appears anywhere in the graph.  Raises ``TypeError`` for a non-mapping
    graph, non-text names or a non-iterable dependency collection, and
    ``ValueError`` for blank module names.
    """
    if not isinstance(graph, Mapping):
        raise TypeError("graph must be a mapping of module -> dependencies")
    result: dict[str, set[str]] = {}
    for module, deps in graph.items():
        _check_name(module, "module")
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Iterable):
            raise TypeError(f"dependencies of {module!r} must be an iterable of names")
        cleaned = set()
        for dep in deps:
            _check_name(dep, f"dependency of {module!r}")
            cleaned.add(dep)
        result.setdefault(module, set()).update(cleaned)
        for dep in cleaned:
            result.setdefault(dep, set())
    return {module: frozenset(deps) for module, deps in result.items()}


def find_cycles(graph: Graph) -> list[list[str]]:
    """Return the cycles of ``graph`` as sorted member lists, sorted overall.

    A cycle is a strongly connected component with more than one module, or a
    single module that depends on itself.  Uses an iterative Tarjan pass, so
    deep chains do not hit the recursion limit.
    """
    adjacency = normalize_graph(graph)
    return sorted(
        sorted(component)
        for component in _strongly_connected(adjacency)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    )


def plan_waves(graph: Graph) -> list[list[str]]:
    """Partition the modules of ``graph`` into sorted execution waves.

    Modules in a dependency cycle are placed together.  Each wave depends only
    on modules in earlier waves.  Returns an empty list for an empty graph.
    """
    adjacency = normalize_graph(graph)
    components = _strongly_connected(adjacency)
    owner: dict[str, int] = {}
    for index, component in enumerate(components):
        for module in component:
            owner[module] = index

    component_deps: list[set[int]] = [set() for _ in components]
    for index, component in enumerate(components):
        for module in component:
            for dep in adjacency[module]:
                if owner[dep] != index:
                    component_deps[index].add(owner[dep])

    dependents: list[set[int]] = [set() for _ in components]
    for index, deps in enumerate(component_deps):
        for dep in deps:
            dependents[dep].add(index)

    remaining = [len(deps) for deps in component_deps]
    current = sorted(index for index, count in enumerate(remaining) if count == 0)
    waves: list[list[str]] = []
    while current:
        waves.append(sorted(module for index in current for module in components[index]))
        following: set[int] = set()
        for index in current:
            for dependent in dependents[index]:
                remaining[dependent] -= 1
                if remaining[dependent] == 0:
                    following.add(dependent)
        current = sorted(following)
    return waves


def impacted_modules(graph: Graph, changed: Iterable[str]) -> list[str]:
    """Return the sorted changed modules plus every module that transitively imports them.

    Raises ``TypeError`` if ``changed`` is text or holds non-text names, and
    ``ValueError`` if a changed module is blank or not part of ``graph``.
    """
    adjacency = normalize_graph(graph)
    if isinstance(changed, (str, bytes)) or not isinstance(changed, Iterable):
        raise TypeError("changed must be an iterable of module names")
    reverse: dict[str, set[str]] = {module: set() for module in adjacency}
    for module, deps in adjacency.items():
        for dep in deps:
            reverse[dep].add(module)

    seeds: set[str] = set()
    for name in changed:
        _check_name(name, "changed module")
        if name not in adjacency:
            raise ValueError(f"changed module {name!r} is not in the graph")
        seeds.add(name)

    impacted = set(seeds)
    frontier = list(seeds)
    while frontier:
        module = frontier.pop()
        for importer in reverse[module]:
            if importer not in impacted:
                impacted.add(importer)
                frontier.append(importer)
    return sorted(impacted)


def summarize_graph(graph: Graph, changed: Iterable[str] = ()) -> dict:
    """Return a structured summary of ``graph`` with impact of the ``changed`` modules.

    Keys: ``node_count`` (distinct modules), ``edge_count`` (distinct
    ``(module, dependency)`` pairs, self-dependencies included), ``cycles``,
    ``waves`` and ``impacted_modules``.  ``changed`` may be empty, in which
    case ``impacted_modules`` is an empty list.
    """
    adjacency = normalize_graph(graph)
    changed_list = list(changed) if not isinstance(changed, (str, bytes)) else changed
    return {
        "node_count": len(adjacency),
        "edge_count": sum(len(deps) for deps in adjacency.values()),
        "cycles": find_cycles(adjacency),
        "waves": plan_waves(adjacency),
        "impacted_modules": impacted_modules(adjacency, changed_list),
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialise a summary from :func:`summarize_graph` to deterministic, sorted JSON.

    Raises ``TypeError`` if ``summary`` is not a mapping.
    """
    if not isinstance(summary, Mapping):
        raise TypeError("summary must be a mapping")
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _check_name(name: object, where: str) -> None:
    """Raise ``TypeError`` for non-text names and ``ValueError`` for blank ones."""
    if not isinstance(name, str):
        raise TypeError(f"{where} must be str, not {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{where} must not be blank")


def _strongly_connected(adjacency: Mapping[str, frozenset[str]]) -> list[list[str]]:
    """Return every strongly connected component (including singletons) as a sorted list."""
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
