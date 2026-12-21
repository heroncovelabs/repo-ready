"""Static import-graph cycle detector built on Tarjan strongly connected components.

The detector works on an injected dependency graph -- a mapping from module
name to the modules it imports -- and never reads, imports, or executes code.
:func:`detect_import_cycles` partitions the graph with an iterative Tarjan
strongly connected component search, then reports for every component a
*minimal* import cycle: a closed path of distinct modules in which each
module imports the next and the last imports the first, so no edge of the
reported path can be dropped while the component stays cyclic.  The reported
cycle is a shortest cycle anywhere inside its component.

A strongly connected component with several modules always contains a cycle.
A single module that imports itself is a cycle of length one and is reported
when ``include_self_imports`` is true; it is ignored otherwise.

Every finding is a :class:`CycleReport` whose ``cycle`` is the path without
the repeated end, rotated to start at the alphabetically first module of the
cycle, and whose ``component`` is the sorted strongly connected component
that contains it.  ``CycleReport.path`` spells the path out with the first
module repeated at the end, and ``to_dict`` renders the record as plain
JSON-compatible data.  The report is deterministic: components, start
modules, and ties between equally short cycles all follow module-name order,
so the same graph always produces the same output regardless of mapping or
import order.

Invalid input raises ``TypeError`` or ``ValueError``:

- the graph is not a mapping, a module name is not a string, or an import
  list is a bare string instead of an iterable of names;
- a module name is empty or not a dotted name (``a.b`` style, each segment
  starting with a letter or underscore followed by letters, digits or
  underscores);
- an import name is not a string, is empty or malformed;
- ``include_self_imports`` is not a bool, or ``max_cycles_per_component`` is
  neither ``None`` nor a positive int.

A module that appears only as an import becomes a node with an empty import
list, so every reported path names modules the graph defines.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CycleReport",
    "ImportCycleReport",
    "analyze_import_graph",
    "contains_import_cycle",
    "detect_import_cycles",
    "strongly_connected_components",
]

_SEGMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


@dataclass(frozen=True)
class CycleReport:
    """One minimal import cycle and the strongly connected component holding it."""

    cycle: tuple[str, ...]
    component: tuple[str, ...]
    is_self_import: bool = False

    @property
    def path(self) -> tuple[str, ...]:
        """Return the closed path, with the starting module repeated at the end."""
        return self.cycle + (self.cycle[0],)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible mapping describing the cycle."""
        return {
            "cycle": list(self.cycle),
            "path": list(self.path),
            "component": list(self.component),
            "is_self_import": self.is_self_import,
        }


@dataclass(frozen=True)
class ImportCycleReport:
    """The deterministic outcome of analyzing one import graph."""

    modules: tuple[str, ...]
    components: tuple[tuple[str, ...], ...]
    cycles: tuple[CycleReport, ...]

    @property
    def has_cycles(self) -> bool:
        """True when at least one import cycle was found."""
        return bool(self.cycles)

    @property
    def cycle_count(self) -> int:
        """The number of reported cycles."""
        return len(self.cycles)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible mapping describing the whole report."""
        return {
            "modules": list(self.modules),
            "components": [list(component) for component in self.components],
            "cycles": [cycle.to_dict() for cycle in self.cycles],
            "has_cycles": self.has_cycles,
        }


def detect_import_cycles(
    imports: Mapping[str, Iterable[str]],
    *,
    include_self_imports: bool = True,
    max_cycles_per_component: int | None = None,
) -> tuple[CycleReport, ...]:
    """Return the minimal import cycles of ``imports``, in deterministic order.

    ``imports`` maps each module name to the modules it imports.  A module
    named only as an import is still a node of the graph.

    Each strongly connected component of two or more modules contributes at
    least one cycle: a shortest closed path of distinct modules inside the
    component (the shortest cycle anywhere in the component), rotated to
    start at its alphabetically first module.  A component of one module
    contributes a one-module cycle exactly when that module imports itself
    and ``include_self_imports`` is true; self-imports of modules inside a
    larger component are left out, since that component already reports its
    own shortest cycle.  Results are ordered by the first module of the
    reported cycle, then by the rest of it.

    ``max_cycles_per_component`` caps how many equally short cycles are
    listed for one component -- the alphabetically first ``limit`` of them;
    the default reports one cycle per component.  A component whose shortest
    cycle is longer is still reported once, with that shortest cycle.

    Raises ``TypeError`` or ``ValueError`` as described in the module
    docstring when the graph or the options are malformed.
    """
    return analyze_import_graph(
        imports,
        include_self_imports=include_self_imports,
        max_cycles_per_component=max_cycles_per_component,
    ).cycles


def analyze_import_graph(
    imports: Mapping[str, Iterable[str]],
    *,
    include_self_imports: bool = True,
    max_cycles_per_component: int | None = None,
) -> ImportCycleReport:
    """Return the full :class:`ImportCycleReport` for ``imports``.

    The report holds the sorted module list, every strongly connected
    component with more than one module (each sorted), and the cycles
    selected by :func:`detect_import_cycles`.  Validation is the same as for
    that function.
    """
    _check_bool(include_self_imports, "include_self_imports")
    limit = _check_limit(max_cycles_per_component)
    adjacency = _check_graph(imports)
    nodes = tuple(sorted(adjacency))
    all_components = _tarjan_components(adjacency)
    components = [component for component in all_components if len(component) > 1]

    reports: list[CycleReport] = []
    for component in components:
        for path in _shortest_cycles(adjacency, component, limit):
            reports.append(CycleReport(cycle=path, component=component))

    if include_self_imports:
        for component in all_components:
            if len(component) == 1 and component[0] in adjacency[component[0]]:
                reports.append(
                    CycleReport(
                        cycle=component, component=component, is_self_import=True
                    )
                )

    reports.sort(key=lambda report: (report.cycle[0], report.cycle, report.component))
    return ImportCycleReport(
        modules=nodes, components=tuple(components), cycles=tuple(reports)
    )


def contains_import_cycle(
    imports: Mapping[str, Iterable[str]],
    *,
    include_self_imports: bool = True,
) -> bool:
    """Return True when the graph has an import cycle.

    Uses the same Tarjan component search as :func:`detect_import_cycles`: a
    component of several modules is a cycle whenever it exists, and a
    one-module component is one only when the module imports itself and
    ``include_self_imports`` is true.  Validation matches
    :func:`detect_import_cycles`.
    """
    _check_bool(include_self_imports, "include_self_imports")
    adjacency = _check_graph(imports)
    for component in _tarjan_components(adjacency):
        if len(component) > 1:
            return True
        if include_self_imports and component[0] in adjacency[component[0]]:
            return True
    return False


def strongly_connected_components(
    imports: Mapping[str, Iterable[str]],
) -> tuple[tuple[str, ...], ...]:
    """Return every strongly connected component of the graph, sorted.

    Each component is a tuple of module names in alphabetical order; the
    components are ordered by their first module.  Modules without a cycle
    form components of one module.  Validation matches
    :func:`detect_import_cycles`.
    """
    adjacency = _check_graph(imports)
    return tuple(_tarjan_components(adjacency))


def _check_graph(imports: object) -> dict[str, tuple[str, ...]]:
    """Validate ``imports`` and return it as module -> unique imports.

    Every import is kept once -- repeated imports of the same module collapse
    -- and the imports of each module are stored in alphabetical order, which
    is what makes the cycle choice independent of the input order.  A module
    named only as an import becomes a node with an empty import list.
    """
    if not isinstance(imports, Mapping):
        raise TypeError(
            "imports must be a mapping of module names to imported module names"
        )

    adjacency: dict[str, tuple[str, ...]] = {}
    for module, raw_targets in imports.items():
        name = _check_module_name(module, "module name")
        adjacency[name] = tuple(sorted(set(_check_targets(raw_targets, name))))

    for targets in tuple(adjacency.values()):
        for target in targets:
            adjacency.setdefault(target, ())
    return adjacency


def _check_module_name(value: object, label: str) -> str:
    """Return ``value`` as a valid dotted module name, raising otherwise."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{label} must not be empty")
    if not all(_SEGMENT_RE.match(segment) for segment in value.split(".")):
        raise ValueError(f"{label} {value!r} is not a dotted module name")
    return value


def _check_targets(value: object, module: str) -> tuple[str, ...]:
    """Validate one module's import list and return the names."""
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(
            f"imports of module {module!r} must be an iterable of "
            "module names, not a string"
        )
    if not isinstance(value, Iterable):
        raise TypeError(
            f"imports of module {module!r} must be an iterable of module names"
        )
    return tuple(
        _check_module_name(target, f"import name of module {module!r}")
        for target in value
    )


def _check_bool(value: object, name: str) -> None:
    """Raise TypeError unless ``value`` is a bool."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")


def _check_limit(value: object) -> int | None:
    """Validate ``max_cycles_per_component``; None means the default of one."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("max_cycles_per_component must be a positive int or None")
    if value < 1:
        raise ValueError("max_cycles_per_component must be at least 1")
    return value


def _tarjan_components(
    adjacency: Mapping[str, tuple[str, ...]],
) -> list[tuple[str, ...]]:
    """Return sorted strongly connected components, each sorted, via iterative Tarjan.

    Nodes are visited in alphabetical order and edges follow each module's
    sorted import tuple, so the component partition is fixed for a given
    graph.  The recursion of textbook Tarjan is flattened into an explicit
    work stack, so deep graphs cannot hit Python's recursion limit.
    """
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[tuple[str, ...]] = []

    for start in sorted(adjacency):
        if start in index_of:
            continue
        index_of[start] = lowlink[start] = len(index_of)
        stack.append(start)
        on_stack.add(start)
        # (node, next target position)
        work: list[tuple[str, int]] = [(start, 0)]
        while work:
            node, position = work[-1]
            targets = adjacency[node]
            if position < len(targets):
                child = targets[position]
                work[-1] = (node, position + 1)
                if child not in index_of:
                    index_of[child] = lowlink[child] = len(index_of)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, 0))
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
                components.append(tuple(sorted(component)))
    return sorted(components, key=lambda component: (component[0], component))


def _shortest_cycles(
    adjacency: Mapping[str, tuple[str, ...]],
    component: tuple[str, ...],
    limit: int | None,
) -> list[tuple[str, ...]]:
    """Return up to ``limit`` shortest cycles of ``component`` (one by default).

    The component-wide shortest cycle length (its girth) is found first with
    one breadth-first distance search per module.  Then, for every module as
    a start, a breadth-first search collects each loop of exactly that length
    that returns to the start: the breadth-first tree path plus the closing
    import.  Trying every start -- not only the alphabetically first module
    -- is what makes every shortest cycle reachable, because each of its
    modules is a valid start whose loop is rebuilt along the way.

    Every loop is rotated to its alphabetically first module and deduplicated;
    the cycles are returned in alphabetical order and cut to ``limit``.
    Searches are polynomial: a breadth-first search visits each module at
    most once, so dense and long components cost no more than a few passes
    over the component's edges.
    """
    members = frozenset(component)
    if len(component) < 2:
        return []

    girth = _girth(adjacency, component)
    if girth is None:
        return []

    found: set[tuple[str, ...]] = set()
    for start in component:
        for path in _loops_of_length(adjacency, members, start, girth):
            found.add(_canonical(path))
    wanted = 1 if limit is None else limit
    return sorted(found)[:wanted]


def _girth(
    adjacency: Mapping[str, tuple[str, ...]], component: tuple[str, ...]
) -> int | None:
    """Return the length of the shortest cycle inside ``component``, or None.

    Runs one breadth-first search per module over the component's edges,
    ignoring self-imports: a cycle inside a component of several modules
    has at least two modules.  From a start ``s`` every module reachable
    from it has a shortest distance.  An edge ``v -> s`` back to the start
    then closes a loop of ``distance(v) + 1`` modules, and the shortest
    such loop is a simple shortest cycle through ``s`` (a shortest path is
    simple and cannot touch ``s`` twice).  The minimum over all starts is
    the girth of the component.
    """
    members = frozenset(component)
    best: int | None = None
    for start in component:
        limit = None if best is None else best - 2
        distance = _distances(adjacency, members, start, limit=limit)
        for node, steps in distance.items():
            if node != start and start in adjacency[node]:
                length = steps + 1
                if best is None or length < best:
                    best = length
    return best


def _distances(
    adjacency: Mapping[str, tuple[str, ...]],
    members: frozenset[str],
    start: str,
    *,
    limit: int | None = None,
) -> dict[str, int]:
    """Return shortest edge counts from ``start`` to reachable modules of ``members``.

    Breadth-first over the component's edges; self-imports are skipped, as
    are modules outside ``members``.  When ``limit`` is given, modules
    farther than ``limit`` edges are not explored, which lets a caller that
    already knows a shorter loop stop early.
    """
    distance: dict[str, int] = {start: 0}
    queue: list[str] = [start]
    head = 0
    while head < len(queue):
        node = queue[head]
        head += 1
        if limit is not None and distance[node] >= limit:
            continue
        for target in adjacency[node]:
            if target not in members or target == node:
                continue
            if target not in distance:
                distance[target] = distance[node] + 1
                queue.append(target)
    return distance


def _loops_of_length(
    adjacency: Mapping[str, tuple[str, ...]],
    members: frozenset[str],
    start: str,
    length: int,
) -> list[tuple[str, ...]]:
    """Return every simple cycle through ``start`` with ``length`` modules.

    A breadth-first search from ``start`` records each module's distance and
    the first module to reach it (its parent).  Every module ``v`` at
    distance ``length - 1`` whose import list contains ``start`` closes a
    loop of ``length`` modules; the loop is the tree path from ``start`` to
    ``v`` followed by the closing import ``v -> start``.  A shortest tree
    path never revisits a module, so each loop is a simple cycle.  A module
    may be reached by several paths of the same length, in which case the
    tree path is one of them; other ``start`` values cover the rest.
    Self-imports are ignored.
    """
    distance: dict[str, int] = {start: 0}
    parent: dict[str, str] = {}
    queue: list[str] = [start]
    head = 0
    while head < len(queue):
        node = queue[head]
        head += 1
        for target in adjacency[node]:
            if target not in members or target == node:
                continue
            if target not in distance:
                distance[target] = distance[node] + 1
                parent[target] = node
                queue.append(target)

    loops: list[tuple[str, ...]] = []
    for node in sorted(distance):
        if node == start or distance[node] + 1 != length:
            continue
        if start not in adjacency[node]:
            continue
        path = [node]
        while path[-1] != start:
            path.append(parent[path[-1]])
        path.reverse()
        loops.append(tuple(path))
    return loops


def _canonical(cycle: tuple[str, ...]) -> tuple[str, ...]:
    """Rotate ``cycle`` to start at its alphabetically first module."""
    first = min(range(len(cycle)), key=cycle.__getitem__)
    return cycle[first:] + cycle[:first]
