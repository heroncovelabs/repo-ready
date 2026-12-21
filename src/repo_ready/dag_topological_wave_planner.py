"""Group dependent engineering tasks into minimal sequential waves.

:func:`plan_waves` takes a mapping ``task -> prerequisites`` and runs Kahn's
algorithm level by level.  Every task lands in the earliest wave that follows
all of its prerequisites, so the number of waves equals the length of the
longest dependency chain (the minimum possible).  Tasks inside one wave are
independent and sorted by name, which makes the output deterministic.

Invalid graphs raise :class:`WaveCycleError` carrying the exact cycle path
(``a -> b -> c -> a``, where each task depends on the next one), or
:class:`WaveGraphError` for malformed input such as unknown prerequisites.
Standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


class WaveGraphError(ValueError):
    """Raised when the dependency graph input is malformed."""


class WaveCycleError(WaveGraphError):
    """Raised when the graph has a cycle; ``path`` is the exact cycle."""

    def __init__(self, path: tuple[str, ...]) -> None:
        self.path = path
        super().__init__("dependency cycle: " + " -> ".join(path))


@dataclass(frozen=True)
class WavePlan:
    """Ordered waves; ``waves[i]`` is a sorted tuple of task ids."""

    waves: tuple[tuple[str, ...], ...]

    @property
    def wave_count(self) -> int:
        return len(self.waves)

    def wave_of(self, task_id: str) -> int:
        for index, wave in enumerate(self.waves):
            if task_id in wave:
                return index
        raise KeyError(task_id)

    def to_dict(self) -> dict[str, object]:
        return {
            "wave_count": self.wave_count,
            "waves": [list(wave) for wave in self.waves],
        }


def _normalize(graph: Mapping[str, Iterable[str]]) -> dict[str, tuple[str, ...]]:
    if not isinstance(graph, Mapping):
        raise WaveGraphError("graph must be a mapping of task -> prerequisites")
    result: dict[str, tuple[str, ...]] = {}
    for task, prereqs in graph.items():
        if not isinstance(task, str) or not task:
            raise WaveGraphError(f"invalid task id: {task!r}")
        if isinstance(prereqs, str):
            raise WaveGraphError(f"prerequisites of {task!r} must not be a bare string")
        items = tuple(prereqs)
        for dep in items:
            if not isinstance(dep, str) or not dep:
                raise WaveGraphError(f"invalid prerequisite of {task!r}: {dep!r}")
        result[task] = tuple(sorted(set(items)))
    for task, items in sorted(result.items()):
        for dep in items:
            if dep not in result:
                raise WaveGraphError(f"task {task!r} depends on unknown task {dep!r}")
    return result


def _find_cycle(remaining: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Return one exact cycle among nodes that Kahn could not release.

    Every remaining node has at least one remaining prerequisite, so walking
    the smallest remaining prerequisite must eventually revisit a node.
    """
    node = min(remaining)
    seen: dict[str, int] = {}
    walk: list[str] = []
    while node not in seen:
        seen[node] = len(walk)
        walk.append(node)
        node = min(dep for dep in remaining[node] if dep in remaining)
    cycle = walk[seen[node]:]
    start = cycle.index(min(cycle))
    cycle = cycle[start:] + cycle[:start]
    return tuple(cycle + [cycle[0]])


def plan_waves(graph: Mapping[str, Iterable[str]]) -> WavePlan:
    """Plan minimal sequential waves for ``graph`` (task -> prerequisites)."""
    deps = _normalize(graph)
    indegree = {task: len(items) for task, items in deps.items()}
    dependents: dict[str, list[str]] = {task: [] for task in deps}
    for task, items in deps.items():
        for dep in items:
            dependents[dep].append(task)

    waves: list[tuple[str, ...]] = []
    ready = sorted(task for task, count in indegree.items() if count == 0)
    placed = 0
    while ready:
        waves.append(tuple(ready))
        placed += len(ready)
        nxt: list[str] = []
        for task in ready:
            for child in dependents[task]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    nxt.append(child)
        ready = sorted(nxt)

    if placed != len(deps):
        remaining = {
            task: items for task, items in deps.items() if indegree[task] > 0
        }
        raise WaveCycleError(_find_cycle(remaining))
    return WavePlan(waves=tuple(waves))
