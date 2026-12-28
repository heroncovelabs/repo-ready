"""Schedule a static task DAG with concurrency limits and failure propagation.

Pure standard library.  A DAG is described by :class:`TaskSpec` records
(``name`` plus ``deps``, the names it depends on).  :func:`schedule_dag`
simulates an execution with at most ``max_concurrency`` tasks running at
once, given each task's outcome via a mapping of ``name -> bool``
(``True`` = success, ``False`` = failure).  Tasks not present in the outcome
mapping are treated as successful.

Rules:

- A task becomes *ready* once every dependency has succeeded.
- When more tasks are ready than there are free slots, ready tasks are
  started in deterministic order: lexicographic by name.
- If a dependency fails, every transitive dependent is *skipped* and never
  started; skipped tasks are reported with status ``"skipped"``.
- The schedule is returned as a list of :class:`ScheduleEvent` in the order
  they happened, plus the final :class:`ScheduleResult`.

Invalid input (empty or duplicate names, unknown dependencies, self
dependencies, cycles, non-positive concurrency) raises :class:`DagError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DagError",
    "ScheduleEvent",
    "ScheduleResult",
    "TaskSpec",
    "schedule_dag",
    "validate_dag",
]

STATUSES = ("succeeded", "failed", "skipped")


class DagError(ValueError):
    """Raised for malformed, cyclic or otherwise invalid DAG input."""


@dataclass(frozen=True)
class TaskSpec:
    """One node of the DAG: a unique ``name`` and the names in ``deps``."""

    name: str
    deps: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScheduleEvent:
    """A state transition: ``action`` is ``"start"``, ``"finish"`` or ``"skip"``."""

    step: int
    action: str
    name: str
    status: str = ""


@dataclass(frozen=True)
class ScheduleResult:
    """Outcome of a scheduling run.

    ``order`` lists the names started, in start order; ``statuses`` maps each
    task name to one of :data:`STATUSES`; ``events`` is the full trace.
    """

    order: tuple[str, ...]
    statuses: Mapping[str, str]
    events: tuple[ScheduleEvent, ...]
    max_running: int = 0


def _check_name(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise DagError(f"{what} must be a string, got {value!r}")
    if not value.strip():
        raise DagError(f"{what} must not be empty")
    return value


def validate_dag(tasks: Iterable[TaskSpec]) -> dict[str, tuple[str, ...]]:
    """Validate ``tasks`` and return ``name -> sorted unique deps``.

    Raises :class:`DagError` for non-TaskSpec items, empty or duplicate
    names, unknown dependencies, self dependencies, or cycles.
    """
    graph: dict[str, tuple[str, ...]] = {}
    for task in tasks:
        if not isinstance(task, TaskSpec):
            raise DagError(f"expected TaskSpec, got {type(task).__name__}")
        name = _check_name(task.name, "task name")
        if name in graph:
            raise DagError(f"duplicate task name: {name!r}")
        if not isinstance(task.deps, tuple):
            raise DagError(f"deps of {name!r} must be a tuple")
        deps = [_check_name(d, f"dependency of {name!r}") for d in task.deps]
        if name in deps:
            raise DagError(f"task {name!r} depends on itself")
        graph[name] = tuple(sorted(set(deps)))

    for name, deps in graph.items():
        for dep in deps:
            if dep not in graph:
                raise DagError(f"task {name!r} depends on unknown task {dep!r}")

    _assert_acyclic(graph)
    return graph


def _assert_acyclic(graph: Mapping[str, tuple[str, ...]]) -> None:
    state: dict[str, int] = {}  # 1 = visiting, 2 = done

    for root in sorted(graph):
        if state.get(root) == 2:
            continue
        stack: list[tuple[str, int]] = [(root, 0)]
        state[root] = 1
        path = [root]
        while stack:
            node, idx = stack[-1]
            deps = graph[node]
            if idx < len(deps):
                stack[-1] = (node, idx + 1)
                nxt = deps[idx]
                if state.get(nxt) == 1:
                    cycle = path[path.index(nxt):] + [nxt]
                    raise DagError("dependency cycle: " + " -> ".join(cycle))
                if state.get(nxt) is None:
                    state[nxt] = 1
                    stack.append((nxt, 0))
                    path.append(nxt)
            else:
                state[node] = 2
                stack.pop()
                path.pop()


def schedule_dag(
    tasks: Iterable[TaskSpec],
    *,
    max_concurrency: int,
    outcomes: Mapping[str, bool] | None = None,
) -> ScheduleResult:
    """Simulate running ``tasks`` with at most ``max_concurrency`` at once.

    ``outcomes`` maps task names to ``True`` (success) or ``False`` (failure);
    missing names succeed.  Failures skip all transitive dependents.
    Raises :class:`DagError` for invalid DAGs, a non-int or non-positive
    ``max_concurrency``, or non-boolean outcome values / unknown outcome names.
    """
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
        raise DagError(f"max_concurrency must be an int, got {max_concurrency!r}")
    if max_concurrency < 1:
        raise DagError(f"max_concurrency must be at least 1, got {max_concurrency}")

    graph = validate_dag(tasks)
    outcome_map: dict[str, bool] = {}
    if outcomes is not None:
        for key, value in outcomes.items():
            if key not in graph:
                raise DagError(f"outcome for unknown task {key!r}")
            if not isinstance(value, bool):
                raise DagError(f"outcome for {key!r} must be a bool, got {value!r}")
            outcome_map[key] = value

    statuses: dict[str, str] = {}
    events: list[ScheduleEvent] = []
    order: list[str] = []
    running: list[str] = []
    step = 0
    max_running = 0

    def emit(action: str, name: str, status: str = "") -> None:
        nonlocal step
        step += 1
        events.append(ScheduleEvent(step, action, name, status))

    def skip_dependents(failed: str) -> None:
        for name in sorted(graph):
            if name in statuses:
                continue
            if _depends_on(graph, name, failed, statuses):
                statuses[name] = "skipped"
                emit("skip", name, "skipped")

    def ready_tasks() -> list[str]:
        return sorted(
            name
            for name in graph
            if name not in statuses
            and name not in running
            and all(statuses.get(d) == "succeeded" for d in graph[name])
        )

    # Mark tasks blocked by a dependency failure in the initial state too.
    while True:
        # Skip any pending task whose dependency already failed or was skipped.
        for name in sorted(graph):
            if name in statuses or name in running:
                continue
            if any(statuses.get(d) in ("failed", "skipped") for d in graph[name]):
                statuses[name] = "skipped"
                emit("skip", name, "skipped")

        free = max_concurrency - len(running)
        for name in ready_tasks()[:free]:
            running.append(name)
            order.append(name)
            emit("start", name)
        max_running = max(max_running, len(running))

        if not running:
            break

        # Finish the lexicographically first running task (deterministic).
        done = min(running)
        running.remove(done)
        ok = outcome_map.get(done, True)
        statuses[done] = "succeeded" if ok else "failed"
        emit("finish", done, statuses[done])
        if not ok:
            skip_dependents(done)

    for name in graph:
        if name not in statuses:
            statuses[name] = "skipped"
            emit("skip", name, "skipped")

    return ScheduleResult(
        order=tuple(order),
        statuses=dict(sorted(statuses.items())),
        events=tuple(events),
        max_running=max_running,
    )


def _depends_on(
    graph: Mapping[str, tuple[str, ...]],
    name: str,
    ancestor: str,
    statuses: Mapping[str, str],
) -> bool:
    seen: set[str] = set()
    stack = list(graph[name])
    while stack:
        dep = stack.pop()
        if dep == ancestor:
            return True
        if dep in seen:
            continue
        seen.add(dep)
        stack.extend(graph[dep])
    return False
