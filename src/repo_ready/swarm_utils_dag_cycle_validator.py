"""Validate directed acyclic task graphs and report exact cycle paths.

A swarm task graph is a mapping of task id to the task ids it depends on.  The
graph is valid only when every dependency names a known task and no task can
reach itself through a chain of dependencies.  :func:`validate_dag` returns a
:class:`DagValidation` describing the outcome:

- ``is_acyclic``: ``True`` only when the graph is well formed and cycle free;
- ``cycles``: one exact cycle path per distinct circular dependency, each a
  tuple of task ids where the first id repeats as the last element, so
  ``("build", "test", "build")`` reads "build depends on test depends on
  build";
- ``topological_order``: a deterministic dependency-first ordering of every
  task, empty when the graph is invalid;
- ``unknown_dependencies``: sorted ``(task, dependency)`` pairs naming a task
  that is not part of the graph;
- ``self_dependencies``: sorted task ids that depend on themselves.

Cycle paths are canonical: each cycle starts at its lexicographically smallest
task id and follows the lexicographically smallest dependency at every step,
so the reported path depends only on the graph, never on input order.  Cycles
are reported once each and sorted by their path.  The traversal is iterative,
so deep graphs never hit the recursion limit.

The module is pure standard library and deterministic: no clock, no
environment and no filesystem access.  It is used to gate changes to the
public repo and the private repo alike, and the same rules apply to a Graded
delivery.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DagValidation",
    "DagValidationError",
    "find_cycles",
    "topological_order",
    "validate_dag",
]


class DagValidationError(ValueError):
    """Raised when the graph input itself is malformed."""


@dataclass(frozen=True)
class DagValidation:
    """Deterministic outcome of validating one task graph.

    ``cycles`` holds canonical cycle paths (first id repeated last) sorted by
    path; ``topological_order`` is dependency-first and empty for an invalid
    graph; ``unknown_dependencies`` and ``self_dependencies`` are sorted.
    """

    is_acyclic: bool
    cycles: tuple[tuple[str, ...], ...] = ()
    topological_order: tuple[str, ...] = ()
    unknown_dependencies: tuple[tuple[str, str], ...] = ()
    self_dependencies: tuple[str, ...] = ()
    task_count: int = 0
    edge_count: int = 0

    @property
    def is_valid(self) -> bool:
        """``True`` when the graph is well formed and cycle free."""
        return self.is_acyclic

    @property
    def has_unknown_dependencies(self) -> bool:
        """``True`` when some dependency names a task outside the graph."""
        return bool(self.unknown_dependencies)

    def describe(self) -> str:
        """Return a stable, human-readable summary of the validation."""
        if self.is_acyclic:
            return (
                f"task graph is acyclic: {self.task_count} task(s),"
                f" {self.edge_count} dependency edge(s)"
            )
        lines = [
            f"task graph is invalid: {self.task_count} task(s),"
            f" {self.edge_count} dependency edge(s)"
        ]
        for task, dependency in self.unknown_dependencies:
            lines.append(f"  unknown dependency: {task} -> {dependency}")
        for task in self.self_dependencies:
            lines.append(f"  self dependency: {task} -> {task}")
        for cycle in self.cycles:
            lines.append(f"  cycle: {' -> '.join(cycle)}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly view of the validation."""
        return {
            "cycles": [list(cycle) for cycle in self.cycles],
            "edge_count": self.edge_count,
            "is_acyclic": self.is_acyclic,
            "self_dependencies": list(self.self_dependencies),
            "task_count": self.task_count,
            "topological_order": list(self.topological_order),
            "unknown_dependencies": [list(pair) for pair in self.unknown_dependencies],
        }


def validate_dag(graph: Mapping[str, Iterable[str]]) -> DagValidation:
    """Validate ``graph`` and return a :class:`DagValidation`.

    ``graph`` maps each task id to the task ids it depends on.  Task ids must
    be non-empty strings; dependency collections must be iterables of
    non-empty strings.  Duplicate dependencies are collapsed, so the result
    depends only on the set of edges.

    Raises :class:`DagValidationError` when ``graph`` is not a mapping, when a
    task id is not a non-empty string, or when a dependency collection is a
    string or contains a non-string or empty entry.
    """
    adjacency = _normalize_graph(graph)
    tasks = tuple(sorted(adjacency))
    edges = sum(len(dependencies) for dependencies in adjacency.values())

    unknown = tuple(
        sorted(
            (task, dependency)
            for task, dependencies in adjacency.items()
            for dependency in dependencies
            if dependency not in adjacency
        )
    )
    self_dependencies = tuple(
        task for task in tasks if task in adjacency[task]
    )

    cycles = find_cycles(adjacency)
    is_acyclic = not unknown and not self_dependencies and not cycles
    order = topological_order(adjacency) if is_acyclic else ()
    return DagValidation(
        is_acyclic=is_acyclic,
        cycles=cycles,
        topological_order=order,
        unknown_dependencies=unknown,
        self_dependencies=self_dependencies,
        task_count=len(tasks),
        edge_count=edges,
    )


def find_cycles(graph: Mapping[str, Iterable[str]]) -> tuple[tuple[str, ...], ...]:
    """Return the canonical cycle paths of ``graph``, sorted by path.

    Each path starts and ends with the same task id and lists the dependency
    chain in between.  A self dependency yields a two-element path such as
    ``("build", "build")``.  Dependencies naming tasks outside the graph are
    ignored here; :func:`validate_dag` reports them separately.
    """
    adjacency = _normalize_graph(graph)
    cycles: set[tuple[str, ...]] = set()
    for start in sorted(adjacency):
        for cycle in _cycles_through(start, adjacency):
            cycles.add(cycle)
    return tuple(sorted(cycles))


def topological_order(graph: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """Return a dependency-first ordering of the tasks in ``graph``.

    Ties are broken by task id, so the order is deterministic.  Raises
    :class:`DagValidationError` when the graph contains a cycle or a
    dependency on an unknown task.
    """
    adjacency = _normalize_graph(graph)
    unknown = sorted(
        (task, dependency)
        for task, dependencies in adjacency.items()
        for dependency in dependencies
        if dependency not in adjacency
    )
    if unknown:
        task, dependency = unknown[0]
        raise DagValidationError(
            f"task {task!r} depends on unknown task {dependency!r}"
        )

    remaining = {task: set(dependencies) for task, dependencies in adjacency.items()}
    ready = sorted(task for task, dependencies in remaining.items() if not dependencies)
    order: list[str] = []
    while ready:
        task = ready.pop(0)
        order.append(task)
        for other in sorted(remaining):
            dependencies = remaining[other]
            if task in dependencies:
                dependencies.discard(task)
                if not dependencies and other not in order and other not in ready:
                    ready.append(other)
        ready.sort()

    if len(order) != len(remaining):
        cycles = find_cycles(adjacency)
        detail = "; ".join(" -> ".join(cycle) for cycle in cycles) or "unknown"
        raise DagValidationError(f"task graph contains a cycle: {detail}")
    return tuple(order)


def _cycles_through(
    start: str, adjacency: Mapping[str, frozenset[str]]
) -> list[tuple[str, ...]]:
    """Return canonical cycles that begin and end at ``start``.

    Only tasks greater than or equal to ``start`` are traversed, so every
    cycle is discovered from its smallest member exactly once.  The search is
    iterative and explores dependencies in sorted order, which makes the first
    path found for a given cycle the lexicographically smallest one.
    """
    found: list[tuple[str, ...]] = []
    path: list[str] = [start]
    on_path: set[str] = {start}
    stack: list[list[str]] = [sorted(adjacency[start])]
    while stack:
        pending = stack[-1]
        if not pending:
            stack.pop()
            on_path.discard(path.pop())
            continue
        node = pending.pop(0)
        if node == start:
            found.append(tuple(path + [start]))
            continue
        if node < start or node in on_path or node not in adjacency:
            continue
        path.append(node)
        on_path.add(node)
        stack.append(sorted(adjacency[node]))
    return found


def _normalize_graph(graph: Mapping[str, Iterable[str]]) -> dict[str, frozenset[str]]:
    """Return ``graph`` as task id -> sorted, de-duplicated dependency set."""
    if not isinstance(graph, Mapping):
        raise DagValidationError("graph must be a mapping of task id to dependencies")
    adjacency: dict[str, frozenset[str]] = {}
    for task, dependencies in graph.items():
        if not isinstance(task, str) or not task.strip():
            raise DagValidationError("task ids must be non-empty strings")
        if isinstance(dependencies, str) or not isinstance(dependencies, Iterable):
            raise DagValidationError(
                f"dependencies of task {task!r} must be an iterable of task ids"
            )
        collected: set[str] = set()
        for dependency in dependencies:
            if not isinstance(dependency, str) or not dependency.strip():
                raise DagValidationError(
                    f"dependencies of task {task!r} must be non-empty strings"
                )
            collected.add(dependency)
        adjacency[task] = frozenset(collected)
    return adjacency
