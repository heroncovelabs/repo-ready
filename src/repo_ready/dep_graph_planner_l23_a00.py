"""Cycle detection, execution wave planning and impact analysis for import graphs.

The planner works on an ``imports`` mapping: module name -> iterable of the
internal modules it imports (the ``imports`` key produced by
``dep_graph_ast_l23_a00.build_import_graph``, or any equivalent mapping).

- ``find_cycles`` returns the strongly connected components with more than one
  module as sorted lists, themselves sorted.
- ``plan_waves`` partitions modules into Kahn layers.  Wave 0 holds modules with
  no internal imports; a module is placed one wave after its deepest import.
  Members of one import cycle share a wave.  Each wave is sorted.
- ``impacted_modules`` returns the changed modules plus every module that
  transitively imports one of them, sorted.
- ``summarize`` builds a structured dict and ``to_json`` serialises it.

Every function raises ``TypeError`` for wrongly typed input and ``ValueError``
for edges that point at modules missing from the graph.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

from repo_ready.dep_graph_ast_l23_a00 import module_name_for_path


def _validate_imports(imports: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """Return a normalised ``{module: sorted unique deps}`` copy after validating it."""
    if not isinstance(imports, Mapping):
        raise TypeError("imports must be a mapping of module name to dependencies")
    for name in imports:
        if not isinstance(name, str) or not name:
            raise ValueError("module names must be non-empty strings")
    normalised: dict[str, list[str]] = {}
    for name in sorted(imports):
        deps = imports[name]
        if isinstance(deps, (str, bytes)) or not isinstance(deps, Iterable):
            raise TypeError(f"dependencies of {name!r} must be an iterable of strings")
        dep_list = list(deps)
        for dep in dep_list:
            if not isinstance(dep, str):
                raise TypeError(f"dependency of {name!r} must be a string")
            if dep not in imports:
                raise ValueError(f"{name!r} imports unknown module {dep!r}")
        normalised[name] = sorted(set(dep_list))
    return normalised


def _strongly_connected_components(graph: Mapping[str, list[str]]) -> list[list[str]]:
    """Return all SCCs using an iterative Tarjan traversal (each SCC sorted)."""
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
            children = graph[node]
            if pos < len(children):
                work[-1] = (node, pos + 1)
                child = children[pos]
                if child not in index_of:
                    index_of[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, 0))
                elif child in on_stack:
                    low[node] = min(low[node], index_of[child])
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
    return components


def find_cycles(imports: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Return the import cycles as a sorted list of sorted module lists.

    Only strongly connected components with more than one module are cycles;
    an acyclic graph gives ``[]``.
    """
    graph = _validate_imports(imports)
    cycles = [c for c in _strongly_connected_components(graph) if len(c) > 1]
    return sorted(cycles)


def plan_waves(imports: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Partition modules into dependency-ordered execution waves (Kahn layers).

    Cycle members are contracted into one unit, so they always share a wave.
    Every module appears in exactly one wave, and each wave is sorted.  An
    empty graph gives ``[]``.
    """
    graph = _validate_imports(imports)
    components = _strongly_connected_components(graph)
    owner: dict[str, int] = {}
    for idx, comp in enumerate(components):
        for member in comp:
            owner[member] = idx

    unit_deps: list[set[int]] = [set() for _ in components]
    for name, deps in graph.items():
        for dep in deps:
            if owner[dep] != owner[name]:
                unit_deps[owner[name]].add(owner[dep])

    remaining = {idx: set(deps) for idx, deps in enumerate(unit_deps)}
    waves: list[list[str]] = []
    while remaining:
        ready = sorted(idx for idx, deps in remaining.items() if not deps)
        if not ready:
            raise RuntimeError("internal error: condensed graph is not acyclic")
        members: list[str] = []
        for idx in ready:
            members.extend(components[idx])
            del remaining[idx]
        for deps in remaining.values():
            deps.difference_update(ready)
        waves.append(sorted(members))
    return waves


def impacted_modules(
    imports: Mapping[str, Iterable[str]], changed_modules: Iterable[str]
) -> list[str]:
    """Return the changed modules and all their transitive importers, sorted.

    ``changed_modules`` are dotted module names that must exist in ``imports``.
    Raises ``TypeError`` for a plain string and ``ValueError`` for unknown names.
    """
    graph = _validate_imports(imports)
    if isinstance(changed_modules, (str, bytes)):
        raise TypeError("changed_modules must be an iterable of module names, not a string")
    changed = list(changed_modules)
    reverse: dict[str, set[str]] = {name: set() for name in graph}
    for name, deps in graph.items():
        for dep in deps:
            reverse[dep].add(name)
    seen: set[str] = set()
    frontier: list[str] = []
    for name in changed:
        if not isinstance(name, str):
            raise TypeError("changed module names must be strings")
        if name not in graph:
            raise ValueError(f"unknown changed module {name!r}")
        if name not in seen:
            seen.add(name)
            frontier.append(name)
    while frontier:
        current = frontier.pop()
        for importer in reverse[current]:
            if importer not in seen:
                seen.add(importer)
                frontier.append(importer)
    return sorted(seen)


def impacted_from_paths(
    graph: Mapping[str, object], changed_paths: Iterable[str]
) -> list[str]:
    """Map changed ``.py`` file paths to modules and return their impact set.

    ``graph`` is the output of ``build_import_graph`` (it needs ``modules`` and
    ``imports`` keys).  Paths that are not Python modules of the graph, such as
    README files, are ignored.  Raises ``TypeError`` if ``changed_paths`` is a
    plain string or contains non-strings, and ``ValueError`` for malformed
    module paths.
    """
    if not isinstance(graph, Mapping) or "modules" not in graph or "imports" not in graph:
        raise TypeError("graph must be the output of build_import_graph")
    if isinstance(changed_paths, (str, bytes)):
        raise TypeError("changed_paths must be an iterable of paths, not a string")
    known_paths = {path: name for name, path in graph["modules"].items()}
    names: list[str] = []
    for path in changed_paths:
        if not isinstance(path, str):
            raise TypeError("changed paths must be strings")
        if path in known_paths:
            names.append(known_paths[path])
            continue
        if path.endswith(".py"):
            # A Python file that is not a graph module (e.g. a parse failure
            # or a file outside the analysed package) still resolves by name.
            name, _ = module_name_for_path(path)
            if name in graph["imports"]:
                names.append(name)
    return impacted_modules(graph["imports"], names)


def summarize(graph: Mapping[str, object], changed_paths: Iterable[str] = ()) -> dict:
    """Return a structured summary of an import graph.

    ``graph`` is the output of ``build_import_graph``.  The result has the keys
    ``node_count``, ``edge_count``, ``cycles``, ``waves`` and
    ``impacted_modules``; the last is empty when no paths are changed.
    """
    if not isinstance(graph, Mapping) or "imports" not in graph:
        raise TypeError("graph must be the output of build_import_graph")
    imports = _validate_imports(graph["imports"])
    changed = list(changed_paths) if not isinstance(changed_paths, (str, bytes)) else None
    if changed is None:
        raise TypeError("changed_paths must be an iterable of paths, not a string")
    return {
        "node_count": len(imports),
        "edge_count": sum(len(deps) for deps in imports.values()),
        "cycles": find_cycles(imports),
        "waves": plan_waves(imports),
        "impacted_modules": impacted_from_paths(graph, changed) if changed else [],
    }


def to_json(summary: Mapping[str, object]) -> str:
    """Serialise a summary dict to deterministic, sorted-key JSON text."""
    if not isinstance(summary, Mapping):
        raise TypeError("summary must be a mapping")
    return json.dumps(dict(summary), sort_keys=True, indent=2)
