"""Weighted fair-share scheduling of multi-tenant work queues (variant d28c-010).

``schedule`` picks which queued tasks to start given free ``capacity``:

1. Tasks waiting at least ``starvation_after`` time units are started first
   (oldest first), still honouring per-tenant inflight caps.
2. Remaining slots go to the eligible tenant with the lowest
   ``inflight / weight`` ratio (ties by tenant name), one task at a time.

Tasks inside a tenant run in ``(enqueued_at, task_id)`` order.  Output is fully
deterministic.  Any malformed input raises ``QueueFairshareError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable


class QueueFairshareError(ValueError):
    """Raised for invalid tenants, tasks or scheduling parameters."""


@dataclass(frozen=True)
class Tenant:
    name: str
    weight: int
    max_inflight: int
    inflight: int = 0


@dataclass(frozen=True)
class Task:
    task_id: str
    tenant: str
    enqueued_at: int


@dataclass(frozen=True)
class Assignment:
    task_id: str
    tenant: str
    starved: bool


@dataclass(frozen=True)
class Schedule:
    assignments: tuple[Assignment, ...]
    deferred: tuple[str, ...]


def _int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueFairshareError(f"{label} must be an integer")
    if value < minimum:
        raise QueueFairshareError(f"{label} must be >= {minimum}")
    return value


def _name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise QueueFairshareError(f"{label} must be a non-empty string")
    return value


def _validate_tenants(tenants: Iterable[Tenant]) -> dict[str, Tenant]:
    result: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise QueueFairshareError("tenants must contain Tenant records")
        name = _name(tenant.name, "tenant name")
        _int(tenant.weight, "weight", 1)
        _int(tenant.max_inflight, "max_inflight", 0)
        _int(tenant.inflight, "inflight", 0)
        if name in result:
            raise QueueFairshareError(f"duplicate tenant: {name}")
        result[name] = tenant
    return result


def _validate_tasks(tasks: Iterable[Task], tenants: dict[str, Tenant]) -> list[Task]:
    seen: set[str] = set()
    result: list[Task] = []
    for task in tasks:
        if not isinstance(task, Task):
            raise QueueFairshareError("tasks must contain Task records")
        task_id = _name(task.task_id, "task_id")
        if _name(task.tenant, "task tenant") not in tenants:
            raise QueueFairshareError(f"unknown tenant: {task.tenant}")
        _int(task.enqueued_at, "enqueued_at", 0)
        if task_id in seen:
            raise QueueFairshareError(f"duplicate task_id: {task_id}")
        seen.add(task_id)
        result.append(task)
    return result


def schedule(
    tenants: Iterable[Tenant],
    tasks: Iterable[Task],
    capacity: int,
    now: int,
    starvation_after: int,
) -> Schedule:
    """Choose tasks to start; the rest are returned in ``deferred``."""
    _int(capacity, "capacity", 0)
    _int(now, "now", 0)
    _int(starvation_after, "starvation_after", 1)
    by_name = _validate_tenants(tenants)
    pending = sorted(_validate_tasks(tasks, by_name), key=lambda t: (t.enqueued_at, t.task_id))
    for task in pending:
        if task.enqueued_at > now:
            raise QueueFairshareError("enqueued_at must be <= now")

    running = {name: t.inflight for name, t in by_name.items()}
    chosen: list[Assignment] = []
    taken: set[str] = set()

    def can_start(tenant: str) -> bool:
        return running[tenant] < by_name[tenant].max_inflight

    def start(task: Task, starved: bool) -> None:
        running[task.tenant] += 1
        taken.add(task.task_id)
        chosen.append(Assignment(task.task_id, task.tenant, starved))

    for task in pending:
        if len(chosen) >= capacity:
            break
        if now - task.enqueued_at >= starvation_after and can_start(task.tenant):
            start(task, True)

    queues: dict[str, list[Task]] = {name: [] for name in by_name}
    for task in pending:
        if task.task_id not in taken:
            queues[task.tenant].append(task)

    while len(chosen) < capacity:
        eligible = [n for n in sorted(by_name) if queues[n] and can_start(n)]
        if not eligible:
            break
        best = min(eligible, key=lambda n: (Fraction(running[n], by_name[n].weight), n))
        start(queues[best].pop(0), False)

    deferred = tuple(t.task_id for t in pending if t.task_id not in taken)
    return Schedule(tuple(chosen), deferred)
