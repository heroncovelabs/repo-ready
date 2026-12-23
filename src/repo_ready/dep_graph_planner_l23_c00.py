"""Cycle detection, execution wave planning and impact analysis for import graphs.

Input graphs use the shape produced by
``repo_ready.dep_graph_ast_l23_c00.build_import_graph``:
``{"nodes": [...], "edges": {module: [dependency, ...]}}``. An edge
``a -> b`` means ``a`` imports ``b``, so ``b`` must run in an earlier wave.
"""

import json
from typing import Dict, Iterable, List, Mapping, Sequence, Set

from repo_ready.dep_graph_ast_l23_c00 import build_import_graph, module_name_from_path  # noqa: F401


def _normalise_graph(graph: Mapping[str, object]) -> Dict[str, List[str]]:
    """Validate a graph mapping and return ``{module: sorted unique dependencies}``.

    Dependencies that are not nodes are rejected with ``ValueError``.
    """
    if not isinstance(graph, Mapping):
        raise TypeError("graph must be a mapping with 'nodes' and 'edges'")
    if "nodes" not in graph or "edges" not in graph:
        raise ValueError("graph must contain 'nodes' and 'edges'")
    nodes = graph["nodes"]
    edges = graph["edges"]
    if not isinstance(nodes, (list, tuple, set, frozenset)):
        raise TypeError("graph['nodes'] must be a collection of module names")
    if not isinstance(edges, Mapping):
        raise TypeError("graph['edges'] must be a mapping")
    node_set: Set[str] = set()
    for node in nodes:
        if not isinstance(node, str) or not node:
            raise ValueError(f"invalid node name: {node!r}")
        if node in node_set:
            raise ValueError(f"duplicate node: {node!r}")
        node_set.add(node)
    result: Dict[str, List[str]] = {}
    for node in sorted(node_set):
        deps = edges.get(node, [])
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Iterable):
            raise TypeError(f"edges for {node!r} must be a list of module names")
        clean: Set[str] = set()
        for dep in deps:
            if dep not in node_set:
                raise ValueError(f"edge from {node!r} to unknown node {dep!r}")
            clean.add(dep)
        result[node] = sorted(clean)
    unknown = set(edges) - node_set
    if unknown:
        raise ValueError(f"edges declared for unknown nodes: {sorted(unknown)!r}")
    return result


def find_cycles(graph: Mapping[str, object]) -> List[List[str]]:
    """Return strongly connected components containing a cycle.

    Only components with more than one module, or a module importing itself,
    are reported. Each component is sorted, and the list of components is
    sorted by its first member, so the output is canonical.
    """
    adj = _normalise_graph(graph)
    index_of: Dict[str, int] = {}
    low: Dict[str, int] = {}
    on_stack: Set[str] = set()
    stack: List[str] = []
    components: List[List[str]] = []
    counter = [0]

    def strongconnect(v: str) -> None:
        index_of[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj[v]:
            if w not in index_of:
                strongconnect(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index_of[w])
        if low[v] == index_of[v]:
            comp: List[str] = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                comp.append(w)
                if w == v:
                    break
            components.append(sorted(comp))

    for node in sorted(adj):
        if node not in index_of:
            strongconnect(node)

    cyclic = [c for c in components if len(c) > 1 or c[0] in adj[c[0]]]
    return sorted(cyclic)


def execution_waves(graph: Mapping[str, object]) -> List[List[str]]:
    """Partition modules into Kahn topological waves, dependencies first.

    Wave 0 holds modules with no dependencies. Each later wave holds modules
    whose dependencies all lie in earlier waves. Modules inside a cycle are
    grouped as one unit, placed in the wave where the unit becomes ready, and
    listed together. Every wave is sorted lexicographically. Empty graphs
    give an empty list.
    """
    adj = _normalise_graph(graph)
    if not adj:
        return []
    comp_of: Dict[str, int] = {}
    comps = _components_for(adj)
    for i, comp in enumerate(comps):
        for m in comp:
            comp_of[m] = i
    comp_deps: Dict[int, Set[int]] = {i: set() for i in range(len(comps))}
    for m, deps in adj.items():
        for d in deps:
            if comp_of[d] != comp_of[m]:
                comp_deps[comp_of[m]].add(comp_of[d])
    remaining = {i: set(deps) for i, deps in comp_deps.items()}
    waves: List[List[str]] = []
    done: Set[int] = set()
    while len(done) < len(comps):
        ready = sorted(
            i for i in remaining if i not in done and not (remaining[i] - done)
        )
        if not ready:
            raise ValueError("internal error: condensation is not acyclic")
        waves.append(sorted(m for i in ready for m in comps[i]))
        done.update(ready)
    return waves


def _components_for(adj: Mapping[str, Sequence[str]]) -> List[List[str]]:
    """Return every strongly connected component (singletons included).

    Uses Kosaraju's algorithm with iterative DFS passes. Components are
    sorted internally and the list is sorted, so the result is deterministic.
    """
    order: List[str] = []
    seen: Set[str] = set()
    for start in sorted(adj):
        if start in seen:
            continue
        seen.add(start)
        work = [(start, iter(adj[start]))]
        while work:
            node, it = work[-1]
            advanced = False
            for nxt in it:
                if nxt not in seen:
                    seen.add(nxt)
                    work.append((nxt, iter(adj[nxt])))
                    advanced = True
                    break
            if not advanced:
                work.pop()
                order.append(node)
    reverse: Dict[str, List[str]] = {n: [] for n in adj}
    for n, deps in adj.items():
        for d in deps:
            reverse[d].append(n)
    assigned: Set[str] = set()
    comps: List[List[str]] = []
    for start in reversed(order):
        if start in assigned:
            continue
        assigned.add(start)
        comp: List[str] = []
        todo = [start]
        while todo:
            n = todo.pop()
            comp.append(n)
            for p in reverse[n]:
                if p not in assigned:
                    assigned.add(p)
                    todo.append(p)
        comps.append(sorted(comp))
    return sorted(comps)


def _closure(adj: Mapping[str, Sequence[str]], start: Iterable[str], reverse: bool) -> Set[str]:
    """Return every node reachable from ``start`` (inclusive) along edges or reversed edges."""
    if reverse:
        rev: Dict[str, List[str]] = {n: [] for n in adj}
        for n, deps in adj.items():
            for d in deps:
                rev[d].append(n)
        links = rev
    else:
        links = {n: list(deps) for n, deps in adj.items()}
    seen: Set[str] = set()
    todo = list(start)
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        todo.extend(links[n])
    return seen


def impacted_modules(graph: Mapping[str, object], changed: Iterable[str]) -> List[str]:
    """Return modules affected by changing ``changed`` modules, transitively.

    ``changed`` holds dotted module names (use ``changed_modules_from_paths``
    to convert file paths). A module is impacted when it is a changed module
    or imports, directly or transitively, a changed module. Unknown changed
    names raise ``ValueError``. The result is sorted lexicographically.
    """
    adj = _normalise_graph(graph)
    if isinstance(changed, str):
        raise TypeError("changed must be an iterable of module names, not a string")
    names = list(changed)
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"changed module name must be a string: {name!r}")
        if name not in adj:
            raise ValueError(f"changed module not in graph: {name!r}")
    if not names:
        return []
    return sorted(_closure(adj, names, reverse=True))


def changed_modules_from_paths(paths: Iterable[str]) -> List[str]:
    """Convert repository-relative ``.py`` paths to sorted unique dotted module names.

    Raises ``TypeError`` for a plain string and ``ValueError`` for invalid paths
    (delegated to ``module_name_from_path``).
    """
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of strings, not a string")
    return sorted({module_name_from_path(p)[0] for p in paths})


def plan(sources: Mapping[str, str], changed_paths: Iterable[str] = ()) -> Dict[str, object]:
    """Analyse ``{relpath: source}`` and return the structured summary dict.

    Keys: ``node_count``, ``edge_count``, ``cycles`` (sorted SCC lists),
    ``waves`` (Kahn waves), ``impacted_modules`` (for ``changed_paths``),
    ``syntax_errors`` and ``nodes`` plus ``edges``.
    """
    graph = build_import_graph(sources)
    adj = _normalise_graph(graph)
    changed = changed_modules_from_paths(changed_paths)
    edge_count = sum(len(deps) for deps in adj.values())
    return {
        "node_count": len(adj),
        "edge_count": edge_count,
        "cycles": find_cycles(graph),
        "waves": execution_waves(graph),
        "impacted_modules": impacted_modules(graph, changed),
        "syntax_errors": graph["syntax_errors"],
        "nodes": sorted(adj),
        "edges": adj,
    }


def summary_to_json(summary: Mapping[str, object]) -> str:
    """Serialise a summary dict from ``plan`` to deterministic, sorted-key JSON."""
    if not isinstance(summary, Mapping):
        raise TypeError("summary must be a mapping")
    return json.dumps(summary, sort_keys=True, indent=2)
