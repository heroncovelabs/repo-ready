"""Weighted fair-share scheduling for multi-tenant work queues (variant d28c-050).

``plan_fairshare`` takes a snapshot of tenants and their queued jobs and returns
a deterministic dispatch plan without touching threads, clocks or I/O:

- Each tenant has a weight (``>= 1``) and a concurrency cap ``max_inflight``.
  ``inflight`` jobs are already running, so the tenant may receive at most
  ``max(0, max_inflight - inflight)`` new dispatches in one plan.
- ``slots`` is the number of free worker positions available to the plan.
- Within a tenant, jobs are served in ``(enqueued_at, job_id)`` order (FIFO).
- Across tenants, each dispatch goes to the eligible tenant with the smallest
  virtual finish time ``(dispatched + 1) / weight`` (exact ``Fraction``), ties
  broken by tenant name.
- Starvation prevention: an eligible tenant that is passed over
  ``starvation_limit`` times in a row is served before any non-starving tenant.
  Among starving tenants, the one passed over most often goes first, then by name.

Invalid arguments raise ``TypeError`` (wrong type) or ``FairShareError``
(a ``ValueError`` subclass, wrong value). Messages name the offending field only.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

__all__ = [
    "Assignment",
    "FairShareError",
    "FairSharePlan",
    "JobSpec",
    "TenantSpec",
    "plan_fairshare",
]


class FairShareError(ValueError):
    """Raised when a tenant, job or argument has an invalid value."""


def _check_name(value: object, field: str) -> None:
    if type(value) is not str:
        raise TypeError(f"{field} must be a str")
    if not value.strip():
        raise FairShareError(f"{field} must be a non-empty string")


def _check_int(value: object, field: str, minimum: int) -> None:
    if type(value) is not int:
        raise TypeError(f"{field} must be an int")
    if value < minimum:
        raise FairShareError(f"{field} must be >= {minimum}")


@dataclass(frozen=True)
class TenantSpec:
    """A tenant's share weight and inflight cap.

    ``weight`` >= 1 sets the relative share; ``max_inflight`` >= 0 is the cap on
    concurrently running jobs; ``inflight`` (0 <= inflight) counts jobs already
    running, which reduce the room available to the plan.
    """

    name: str
    weight: int
    max_inflight: int
    inflight: int = 0

    def __post_init__(self) -> None:
        _check_name(self.name, "tenant name")
        _check_int(self.weight, "weight", 1)
        _check_int(self.max_inflight, "max_inflight", 0)
        _check_int(self.inflight, "inflight", 0)

    @property
    def available(self) -> int:
        """Number of new dispatches this tenant may receive in one plan."""
        return max(0, self.max_inflight - self.inflight)


@dataclass(frozen=True)
class JobSpec:
    """A queued job belonging to one tenant."""

    job_id: str
    tenant: str
    enqueued_at: int

    def __post_init__(self) -> None:
        _check_name(self.job_id, "job_id")
        _check_name(self.tenant, "tenant")
        _check_int(self.enqueued_at, "enqueued_at", 0)


@dataclass(frozen=True)
class Assignment:
    """One dispatch: ``position`` is the 0-based slot order in the plan."""

    position: int
    job_id: str
    tenant: str


@dataclass(frozen=True)
class FairSharePlan:
    """Result of ``plan_fairshare``.

    ``assignments`` is in dispatch order. ``unscheduled`` lists the remaining job
    ids sorted by name. ``dispatched_per_tenant`` lists ``(tenant, count)`` pairs
    sorted by tenant name and includes tenants that received nothing.
    """

    assignments: tuple[Assignment, ...]
    unscheduled: tuple[str, ...]
    dispatched_per_tenant: tuple[tuple[str, int], ...]


def _validate(
    tenants: Sequence[TenantSpec], jobs: Sequence[JobSpec], slots: int, starvation_limit: int
) -> None:
    if not isinstance(tenants, (list, tuple)):
        raise TypeError("tenants must be a list or tuple")
    if not isinstance(jobs, (list, tuple)):
        raise TypeError("jobs must be a list or tuple")
    _check_int(slots, "slots", 0)
    _check_int(starvation_limit, "starvation_limit", 1)

    names: set[str] = set()
    for tenant in tenants:
        if not isinstance(tenant, TenantSpec):
            raise TypeError("every tenant must be a TenantSpec")
        if tenant.name in names:
            raise FairShareError(f"duplicate tenant name: {tenant.name!r}")
        names.add(tenant.name)

    job_ids: set[str] = set()
    for job in jobs:
        if not isinstance(job, JobSpec):
            raise TypeError("every job must be a JobSpec")
        if job.job_id in job_ids:
            raise FairShareError(f"duplicate job_id: {job.job_id!r}")
        job_ids.add(job.job_id)
        if job.tenant not in names:
            raise FairShareError(f"job {job.job_id!r} references an unknown tenant")


def plan_fairshare(
    tenants: Sequence[TenantSpec],
    jobs: Sequence[JobSpec],
    slots: int,
    *,
    starvation_limit: int = 3,
) -> FairSharePlan:
    """Plan up to ``slots`` dispatches of ``jobs`` under weighted fair share.

    Empty ``tenants``/``jobs`` or ``slots == 0`` yield an empty plan. The result
    is a pure function of the inputs, so equal inputs give equal plans.
    """
    _validate(tenants, jobs, slots, starvation_limit)

    by_name = sorted(tenants, key=lambda t: t.name)
    queues: dict[str, deque[JobSpec]] = {t.name: deque() for t in by_name}
    for job in sorted(jobs, key=lambda j: (j.enqueued_at, j.job_id)):
        queues[job.tenant].append(job)

    dispatched = {t.name: 0 for t in by_name}
    skips = {t.name: 0 for t in by_name}
    weights = {t.name: t.weight for t in by_name}
    caps = {t.name: t.available for t in by_name}

    assignments: list[Assignment] = []
    while len(assignments) < slots:
        eligible = [
            name
            for name, queue in queues.items()
            if queue and dispatched[name] < caps[name]
        ]
        if not eligible:
            break
        starving = [name for name in eligible if skips[name] >= starvation_limit]
        if starving:
            pick = min(starving, key=lambda n: (-skips[n], n))
        else:
            pick = min(
                eligible,
                key=lambda n: (Fraction(dispatched[n] + 1, weights[n]), n),
            )
        job = queues[pick].popleft()
        dispatched[pick] += 1
        assignments.append(Assignment(len(assignments), job.job_id, pick))
        for name in eligible:
            skips[name] = 0 if name == pick else skips[name] + 1

    unscheduled = sorted(job.job_id for queue in queues.values() for job in queue)
    return FairSharePlan(
        assignments=tuple(assignments),
        unscheduled=tuple(unscheduled),
        dispatched_per_tenant=tuple((name, dispatched[name]) for name in sorted(dispatched)),
    )
