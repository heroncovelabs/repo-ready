"""Cycle detection, execution wave planning and impact analysis for import graphs.

The input is an ``imports`` mapping as produced by
``dep_graph_ast_l23_c00.build_import_graph``: module name -> iterable of the
modules it depends on.  Every dependency must itself be a key of the mapping.

- ``strongly_connected_components`` / ``find_cycles`` report circular imports
  as canonical sorted lists of modules.
- ``execution_waves`` partitions modules with Kahn's algorithm so that every
  module appears after all of its dependencies.  Modules in one import cycle
  share a wave.  Each wave is sorted lexicographically.
- ``changed_modules`` maps changed file paths to modules and
  ``impacted_modules`` returns them together with every transitive importer.
- ``summarize`` builds a structured dict and ``to_json`` serialises it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping


def _normalise(imports: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    if not isinstance(imports, Mapping):
        raise TypeError("imports must be a mapping of module to dependencies")
    graph: dict[str, list[str]] = {}
    for module, deps in imports.items():
        if not isinstance(module, str) or not module:
            raise ValueError("module names must be non-empty strings")
        dep_list = sorted(set(deps))
        for dep in dep_list:
            if not isinstance(dep, str) or not dep:
                raise ValueError(f"invalid dependency of {module!r}")
            if dep not in imports:
                raise ValueError(f"{module!r} depends on unknown module {dep!r}")
            if dep == module:
                raise ValueError(f"module {module!r} depends on itself")
        graph[module] = dep_list
    return graph


def strongly_connected_components(imports: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return all strongly connected components, each sorted, the list sorted.

    Uses an iterative Tarjan traversal so deep import chains cannot exhaust
    the recursion limit.  Singleton components are included.
    """
    graph = _normalise(imports)
    index_of: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[list[str]] = []
    counter = 0
    for root in sorted(graph):
        if root in index_of:
            continue
        work: list[tuple[str, int]] = [(root, 0)]
        index_of[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, pos = work[-1]
            deps = graph[node]
            if pos < len(deps):
                work[-1] = (node, pos + 1)
                dep = deps[pos]
                if dep not in index_of:
                    index_of[dep] = low[dep] = counter
                    counter += 1
                    stack.append(dep)
                    on_stack.add(dep)
                    work.append((dep, 0))
                elif dep in on_stack:
                    low[node] = min(low[node], index_of[dep])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index_of[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component))
    return sorted(components)


def find_cycles(imports: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return the import cycles: strongly connected components with more than one module."""
    return [component for component in strongly_connected_components(imports) if len(component) > 1]


def execution_waves(imports: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Partition modules into dependency-ordered waves using Kahn's algorithm.

    Wave 0 holds modules without internal dependencies; each later wave holds
    modules whose dependencies all lie in earlier waves.  Modules of one cycle
    are placed together.  Each wave is sorted; an empty graph gives ``[]``.
    """
    graph = _normalise(imports)
    components = strongly_connected_components(graph)
    comp_of: dict[str, int] = {}
    for cid, members in enumerate(components):
        for member in members:
            comp_of[member] = cid
    deps_of: list[set[int]] = [set() for _ in components]
    dependents: list[set[int]] = [set() for _ in components]
    for cid, members in enumerate(components):
        for member in members:
            for dep in graph[member]:
                if comp_of[dep] != cid:
                    deps_of[cid].add(comp_of[dep])
                    dependents[comp_of[dep]].add(cid)
    remaining = [len(deps) for deps in deps_of]
    current = sorted(cid for cid, count in enumerate(remaining) if count == 0)
    waves: list[list[str]] = []
    while current:
        waves.append(sorted(m for cid in current for m in components[cid]))
        nxt: set[int] = set()
        for cid in current:
            for user in dependents[cid]:
                remaining[user] -= 1
                if remaining[user] == 0:
                    nxt.add(user)
        current = sorted(nxt)
    return waves


def changed_modules(modules: Mapping[str, str], changed_paths: Iterable[str]) -> list[str]:
    """Return the sorted modules whose source path is among ``changed_paths``.

    ``modules`` maps module name to relative path.  Backslashes are treated as
    separators and a leading ``./`` is dropped.  Paths that match no module are
    ignored.  Raises ``ValueError`` for empty path strings.
    """
    by_path = {path: name for name, path in modules.items()}
    found: set[str] = set()
    for raw in changed_paths:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("changed paths must be non-empty strings")
        path = raw.replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        if path in by_path:
            found.add(by_path[path])
    return sorted(found)


def impacted_modules(imports: Mapping[str, Iterable[str]], changed: Iterable[str]) -> list[str]:
    """Return the sorted changed modules plus every module that transitively imports them.

    ``changed`` holds module names; unknown names raise ``ValueError``.
    """
    graph = _normalise(imports)
    importers: dict[str, list[str]] = {m: [] for m in graph}
    for module, deps in graph.items():
        for dep in deps:
            importers[dep].append(module)
    seeds = set(changed)
    for name in seeds:
        if name not in graph:
            raise ValueError(f"unknown changed module {name!r}")
    seen = set(seeds)
    frontier = list(seeds)
    while frontier:
        node = frontier.pop()
        for user in importers[node]:
            if user not in seen:
                seen.add(user)
                frontier.append(user)
    return sorted(seen)


def summarize(graph: Mapping[str, object], changed_paths: Iterable[str] = ()) -> dict:
    """Return a structured summary for a graph dict from ``build_import_graph``.

    Keys: ``node_count`` (modules), ``edge_count`` (distinct internal import
    edges), ``cycles``, ``waves``, ``impacted_modules`` (modules impacted by
    ``changed_paths``, empty when none change), ``changed_modules`` and
    ``parse_errors``.
    """
    if not isinstance(graph, Mapping) or "imports" not in graph or "modules" not in graph:
        raise ValueError("graph must provide 'modules' and 'imports'")
    imports = _normalise(graph["imports"])
    modules = graph["modules"]
    changed = changed_modules(modules, changed_paths)
    return {
        "node_count": len(imports),
        "edge_count": sum(len(deps) for deps in imports.values()),
        "cycles": find_cycles(imports),
        "waves": execution_waves(imports),
        "changed_modules": changed,
        "impacted_modules": impacted_modules(imports, changed),
        "parse_errors": sorted(graph.get("parse_errors", [])),
    }


def to_json(summary: Mapping[str, object]) -> str:
    """Serialise a summary dict to deterministic JSON (sorted keys, two-space indent)."""
    if not isinstance(summary, Mapping):
        raise TypeError("summary must be a mapping")
    return json.dumps(summary, sort_keys=True, indent=2)
