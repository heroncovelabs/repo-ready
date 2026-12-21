"""Pack heterogeneous swarm tasks onto worker slots to minimize tail latency.

Each :class:`SlotTask` is an independent unit of swarm work with an estimated
``duration``.  :func:`schedule_slots` assigns every task to one of
``slot_count`` identical worker slots so that the tail completion latency (the
makespan: the time the busiest slot finishes) is as small as possible:

1. Longest-processing-time first: tasks are placed longest first, ties broken
   by id, each on the currently least-loaded slot (lowest index on ties).
2. Local refinement: while moving one task off the busiest slot, or swapping
   it with a shorter task on another slot, strictly lowers the larger of the
   two slot loads involved, the best such change is applied.

Every step uses a fixed tie-break order, so equal inputs always produce equal
schedules.  The returned :class:`SlotSchedule` also carries
:func:`makespan_lower_bound`, a bound no assignment can beat, so callers can
see how close the schedule is to optimal.  Invalid inputs raise
:class:`SlotSchedulerError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


class SlotSchedulerError(ValueError):
    """Raised for malformed tasks or slot counts."""


@dataclass(frozen=True)
class SlotTask:
    """One independent unit of work and its estimated ``duration``."""

    task_id: str
    duration: float

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise SlotSchedulerError("task_id must be a non-empty string")
        object.__setattr__(
            self, "duration", _check_duration(self.duration, f"task {self.task_id!r}")
        )


@dataclass(frozen=True)
class ScheduledTask:
    """Where and when a task runs: its ``slot`` and ``[start, end)`` window."""

    task_id: str
    slot: int
    start: float
    end: float


@dataclass(frozen=True)
class SlotSchedule:
    """The outcome of :func:`schedule_slots`.

    ``placements`` are ordered by slot, then start time.  Within a slot, tasks
    run back to back, longest first.  ``slot_loads[i]`` is the total duration
    on slot ``i``; ``makespan`` is the largest load.
    """

    slot_count: int
    placements: tuple[ScheduledTask, ...]
    slot_loads: tuple[float, ...]
    makespan: float
    lower_bound: float

    @property
    def is_provably_optimal(self) -> bool:
        """Whether the makespan meets the lower bound, so nothing can beat it."""
        return self.makespan <= self.lower_bound or math.isclose(
            self.makespan, self.lower_bound
        )

    def slot_of(self, task_id: str) -> int:
        """Return the slot a task was assigned to."""
        for placement in self.placements:
            if placement.task_id == task_id:
                return placement.slot
        raise KeyError(task_id)

    def tasks_on(self, slot: int) -> tuple[str, ...]:
        """Return the task ids on ``slot`` in execution order."""
        if not 0 <= slot < self.slot_count:
            raise SlotSchedulerError(f"slot {slot} is out of range")
        return tuple(p.task_id for p in self.placements if p.slot == slot)


def makespan_lower_bound(durations: Iterable[float], slot_count: int) -> float:
    """Return a lower bound on the makespan of any assignment.

    The bound is the largest of: the longest task, the average load per slot,
    and (with more tasks than slots) the sum of the ``slot_count``-th and
    ``slot_count + 1``-th longest tasks, since two of the longest
    ``slot_count + 1`` tasks must share a slot.
    """
    _check_slot_count(slot_count)
    values = sorted(
        (_check_duration(value, "task") for value in durations), reverse=True
    )
    if not values:
        return 0.0
    bound = max(values[0], math.fsum(values) / slot_count)
    if len(values) > slot_count:
        bound = max(bound, values[slot_count - 1] + values[slot_count])
    return float(bound)


def schedule_slots(tasks: Iterable[SlotTask], slot_count: int) -> SlotSchedule:
    """Assign ``tasks`` to ``slot_count`` slots, minimizing the makespan."""
    _check_slot_count(slot_count)
    task_list = list(tasks)
    seen: set[str] = set()
    for task in task_list:
        if not isinstance(task, SlotTask):
            raise SlotSchedulerError("tasks must be SlotTask instances")
        if task.task_id in seen:
            raise SlotSchedulerError(f"duplicate task_id {task.task_id!r}")
        seen.add(task.task_id)

    ordered = sorted(task_list, key=_priority)
    slots: list[list[SlotTask]] = [[] for _ in range(slot_count)]
    loads = [0.0] * slot_count
    for task in ordered:
        target = min(range(slot_count), key=lambda index: (loads[index], index))
        slots[target].append(task)
        loads[target] += task.duration

    _refine(slots, loads)
    return _build_schedule(slots, [t.duration for t in task_list])


def _refine(slots: list[list[SlotTask]], loads: list[float]) -> None:
    """Apply improving moves and swaps off the busiest slot until none remain.

    Each applied change strictly lowers the larger of the two loads it touches
    without raising any load above the old one, so the sorted load vector
    decreases and the loop terminates.
    """
    while True:
        busiest = max(range(len(slots)), key=lambda index: (loads[index], -index))
        peak = loads[busiest]
        best: tuple[float, int, int, int] | None = None
        for other in range(len(slots)):
            if other == busiest:
                continue
            for i, task in enumerate(slots[busiest]):
                # j == -1 encodes a plain move with no task coming back.
                for j in range(-1, len(slots[other])):
                    back = slots[other][j].duration if j >= 0 else 0.0
                    if back >= task.duration:
                        continue
                    new_peak = max(
                        peak - task.duration + back, loads[other] + task.duration - back
                    )
                    if new_peak < peak and (best is None or new_peak < best[0]):
                        best = (new_peak, other, i, j)
        if best is None:
            return
        _, other, i, j = best
        task = slots[busiest].pop(i)
        loads[busiest] -= task.duration
        if j >= 0:
            back_task = slots[other].pop(j)
            slots[busiest].append(back_task)
            loads[other] -= back_task.duration
            loads[busiest] += back_task.duration
        slots[other].append(task)
        loads[other] += task.duration


def _build_schedule(slots: list[list[SlotTask]], durations: list[float]) -> SlotSchedule:
    placements: list[ScheduledTask] = []
    slot_loads: list[float] = []
    for index, slot in enumerate(slots):
        clock = 0.0
        for task in sorted(slot, key=_priority):
            end = clock + task.duration
            placements.append(ScheduledTask(task.task_id, index, clock, end))
            clock = end
        slot_loads.append(clock)
    return SlotSchedule(
        slot_count=len(slots),
        placements=tuple(placements),
        slot_loads=tuple(slot_loads),
        makespan=max(slot_loads),
        lower_bound=makespan_lower_bound(durations, len(slots)),
    )


def _priority(task: SlotTask) -> tuple[float, str]:
    return (-task.duration, task.task_id)


def _check_duration(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SlotSchedulerError(f"{label} duration must be a number")
    if not math.isfinite(value) or value < 0:
        raise SlotSchedulerError(f"{label} duration must be finite and non-negative")
    return float(value)


def _check_slot_count(slot_count: object) -> None:
    if isinstance(slot_count, bool) or not isinstance(slot_count, int):
        raise SlotSchedulerError("slot_count must be an integer")
    if slot_count < 1:
        raise SlotSchedulerError("slot_count must be at least 1")
