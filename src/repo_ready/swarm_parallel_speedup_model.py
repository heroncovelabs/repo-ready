"""Model Verified Swarm Execution speedup for file-disjoint task DAGs.

Each :class:`DagTask` is one swarm task: an id, an estimated duration, the
tasks it depends on and the files it is allowed to edit.  No two tasks may
own the same file, so any set of ready tasks can run side by side without
merge conflicts.  :func:`simulate_swarm_schedule` list-schedules the DAG on
``max_workers`` workers and returns a :class:`SpeedupReport` with

* the serial time (sum of all durations) and the simulated wall time,
* the critical-path time, a lower bound no amount of workers can beat,
* speedup (serial / wall) and parallel efficiency (speedup / workers), and
* the bottleneck spans: when each critical-path task actually ran.

Ready tasks are started longest-remaining-path first, ties broken by id, and
always on the lowest free worker, so the schedule is fully deterministic.
:func:`compare_worker_levels` runs the model for several concurrency limits,
by default the 1, 5, 10 and 25 worker swarm sizes.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_WORKER_LEVELS = (1, 5, 10, 25)


@dataclass(frozen=True)
class DagTask:
    """One swarm task: its estimated ``duration``, dependencies and files.

    ``depends_on`` and ``paths`` are sorted and de-duplicated.  Invalid
    values raise ``TypeError`` or ``ValueError`` at construction time.
    """

    id: str
    duration: float
    depends_on: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("task id must be a non-empty string")
        if isinstance(self.duration, bool) or not isinstance(self.duration, (int, float)):
            raise TypeError(f"task {self.id!r} duration must be a number")
        if not math.isfinite(self.duration) or self.duration < 0:
            raise ValueError(f"task {self.id!r} duration must be finite and non-negative")
        deps = _string_set(self.depends_on, "depends_on")
        if self.id in deps:
            raise ValueError(f"task {self.id!r} depends on itself")
        object.__setattr__(self, "depends_on", tuple(sorted(deps)))
        object.__setattr__(self, "paths", tuple(sorted(_string_set(self.paths, "paths"))))


@dataclass(frozen=True)
class TaskSpan:
    """When and on which worker a task ran in the simulated schedule."""

    task_id: str
    worker: int
    start: float
    finish: float

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "worker": self.worker,
            "start": self.start,
            "finish": self.finish,
        }


@dataclass(frozen=True)
class SpeedupReport:
    """Simulated swarm schedule and its speedup metrics."""

    max_workers: int
    task_count: int
    serial_time: float
    critical_path_time: float
    wall_time: float
    speedup: float
    parallel_efficiency: float
    critical_path: tuple[str, ...]
    bottleneck_spans: tuple[TaskSpan, ...]
    schedule: tuple[TaskSpan, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "max_workers": self.max_workers,
            "task_count": self.task_count,
            "serial_time": self.serial_time,
            "critical_path_time": self.critical_path_time,
            "wall_time": self.wall_time,
            "speedup": self.speedup,
            "parallel_efficiency": self.parallel_efficiency,
            "critical_path": list(self.critical_path),
            "bottleneck_spans": [span.to_dict() for span in self.bottleneck_spans],
            "schedule": [span.to_dict() for span in self.schedule],
        }


def simulate_swarm_schedule(tasks: Iterable[DagTask], *, max_workers: int) -> SpeedupReport:
    """Simulate running ``tasks`` on at most ``max_workers`` parallel workers.

    ``schedule`` lists every task ordered by (start, worker).  A DAG with no
    work (no tasks, or only zero-duration ones) reports a speedup of 1.0.

    Raises ``TypeError`` for non-``DagTask`` items or a non-integer
    ``max_workers`` and ``ValueError`` for ``max_workers`` below 1, duplicate
    ids, files owned by more than one task, unknown dependencies, or cycles.
    """
    if isinstance(max_workers, bool) or not isinstance(max_workers, int):
        raise TypeError("max_workers must be an integer")
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    by_id = _index_tasks(tasks)
    dependents: dict[str, list[str]] = {task_id: [] for task_id in by_id}
    for task in by_id.values():
        for dep in task.depends_on:
            dependents[dep].append(task.id)
    order = _topological_order(by_id, dependents)

    # Earliest finish with unlimited workers gives the critical path; the
    # longest path from a task to the end (its "bottom level") is the
    # scheduling priority.
    earliest_finish: dict[str, float] = {}
    for task_id in order:
        task = by_id[task_id]
        start = max((earliest_finish[dep] for dep in task.depends_on), default=0.0)
        earliest_finish[task_id] = start + task.duration
    bottom_level: dict[str, float] = {}
    for task_id in reversed(order):
        tail = max((bottom_level[child] for child in dependents[task_id]), default=0.0)
        bottom_level[task_id] = by_id[task_id].duration + tail

    spans = _list_schedule(by_id, dependents, bottom_level, max_workers)
    critical_path = _critical_path(by_id, earliest_finish)

    serial_time = float(sum(task.duration for task in by_id.values()))
    wall_time = max((span.finish for span in spans.values()), default=0.0)
    speedup = serial_time / wall_time if wall_time > 0 else 1.0
    return SpeedupReport(
        max_workers=max_workers,
        task_count=len(by_id),
        serial_time=serial_time,
        critical_path_time=max(earliest_finish.values(), default=0.0),
        wall_time=wall_time,
        speedup=speedup,
        parallel_efficiency=speedup / max_workers,
        critical_path=critical_path,
        bottleneck_spans=tuple(spans[task_id] for task_id in critical_path),
        schedule=tuple(sorted(spans.values(), key=lambda s: (s.start, s.worker))),
    )


def compare_worker_levels(
    tasks: Iterable[DagTask], levels: Iterable[int] = DEFAULT_WORKER_LEVELS
) -> tuple[SpeedupReport, ...]:
    """Return one :class:`SpeedupReport` per concurrency limit in ``levels``."""
    task_list = list(tasks)
    return tuple(simulate_swarm_schedule(task_list, max_workers=n) for n in levels)


def _list_schedule(
    by_id: dict[str, DagTask],
    dependents: dict[str, list[str]],
    bottom_level: dict[str, float],
    max_workers: int,
) -> dict[str, TaskSpan]:
    remaining = {task_id: len(task.depends_on) for task_id, task in by_id.items()}
    ready = [(-bottom_level[t], t) for t, count in remaining.items() if count == 0]
    heapq.heapify(ready)
    free_workers = list(range(min(max_workers, len(by_id))))
    running: list[tuple[float, int, str]] = []
    spans: dict[str, TaskSpan] = {}
    now = 0.0
    while ready or running:
        while ready and free_workers:
            _, task_id = heapq.heappop(ready)
            worker = heapq.heappop(free_workers)
            finish = now + by_id[task_id].duration
            spans[task_id] = TaskSpan(task_id, worker, now, finish)
            heapq.heappush(running, (finish, worker, task_id))
        # Complete every task finishing at the next event time before
        # starting more work, so simultaneous releases compete fairly.
        now = running[0][0]
        while running and running[0][0] == now:
            _, worker, task_id = heapq.heappop(running)
            heapq.heappush(free_workers, worker)
            for child in dependents[task_id]:
                remaining[child] -= 1
                if remaining[child] == 0:
                    heapq.heappush(ready, (-bottom_level[child], child))
    return spans


def _critical_path(by_id: dict[str, DagTask], earliest_finish: dict[str, float]) -> tuple[str, ...]:
    if not by_id:
        return ()
    # Latest-finishing task first, ties broken by smallest id; then walk back
    # through the dependency that finishes last.
    current = min(by_id, key=lambda t: (-earliest_finish[t], t))
    path = [current]
    while by_id[current].depends_on:
        current = min(by_id[current].depends_on, key=lambda t: (-earliest_finish[t], t))
        path.append(current)
    return tuple(reversed(path))


def _index_tasks(tasks: Iterable[DagTask]) -> dict[str, DagTask]:
    if isinstance(tasks, (str, bytes)):
        raise TypeError("tasks must be an iterable of DagTask")
    by_id: dict[str, DagTask] = {}
    owner: dict[str, str] = {}
    for task in tasks:
        if not isinstance(task, DagTask):
            raise TypeError("tasks must contain only DagTask instances")
        if task.id in by_id:
            raise ValueError(f"duplicate task id: {task.id!r}")
        for path in task.paths:
            if path in owner:
                raise ValueError(f"path {path!r} is owned by both {owner[path]!r} and {task.id!r}")
            owner[path] = task.id
        by_id[task.id] = task
    for task in by_id.values():
        for dep in task.depends_on:
            if dep not in by_id:
                raise ValueError(f"task {task.id!r} depends on unknown task {dep!r}")
    return by_id


def _topological_order(by_id: dict[str, DagTask], dependents: dict[str, list[str]]) -> list[str]:
    remaining = {task_id: len(task.depends_on) for task_id, task in by_id.items()}
    ready = sorted(t for t, count in remaining.items() if count == 0)
    order: list[str] = []
    while ready:
        task_id = ready.pop()
        order.append(task_id)
        for child in dependents[task_id]:
            remaining[child] -= 1
            if remaining[child] == 0:
                ready.append(child)
    if len(order) != len(by_id):
        stuck = sorted(t for t, count in remaining.items() if count > 0)
        raise ValueError(f"dependency cycle among tasks: {', '.join(stuck)}")
    return order


def _string_set(values: object, name: str) -> set[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of strings")
    result: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} entries must be non-empty strings")
        result.add(value.strip())
    return result
