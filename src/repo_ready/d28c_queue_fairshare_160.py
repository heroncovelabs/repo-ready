"""Weighted fair-share scheduling of multi-tenant work queues (variant d28c-160).

Inputs
------
:class:`Job` is one unit of work owned by a tenant, with an integer duration
in ticks.  :class:`TenantPolicy` gives a tenant a positive integer ``weight``
(its share of capacity) and a ``max_inflight`` cap on jobs it may run at the
same time.

Model
-----
:func:`schedule_fair_share` runs a deterministic discrete-event simulation on
``capacity`` identical slots, starting at tick 0:

* Whenever a slot is free, the next job is chosen among tenants that have
  pending jobs and are below their ``max_inflight`` cap.
* Starvation prevention: a candidate tenant that has been passed over
  ``starvation_limit`` times in a row is dispatched before any other tenant
  (the most-skipped one first, ties by tenant name).
* Otherwise the candidate with the smallest virtual time wins, where each
  dispatched job of duration ``d`` advances its tenant's virtual time by
  ``d / weight`` (exact :class:`fractions.Fraction` arithmetic).  Ties are
  broken by tenant name, so equal-weight tenants alternate.
* When no job can start, time advances to the next completion.

Every choice depends only on the inputs, so the output is reproducible.  The
result lists assignments in dispatch order (non-decreasing ``start``).
Only the Python standard library is used.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "DEFAULT_STARVATION_LIMIT",
    "Assignment",
    "Job",
    "TenantPolicy",
    "schedule_fair_share",
]

DEFAULT_STARVATION_LIMIT = 8


def _check_int(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_name(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class Job:
    """One unit of work: ``job_id`` owned by ``tenant`` running for ``duration`` ticks."""

    job_id: str
    tenant: str
    duration: int

    def __post_init__(self) -> None:
        _check_name("job_id", self.job_id)
        _check_name("tenant", self.tenant)
        _check_int("duration", self.duration)


@dataclass(frozen=True)
class TenantPolicy:
    """Share and concurrency limit for one tenant."""

    tenant: str
    weight: int = 1
    max_inflight: int = 1

    def __post_init__(self) -> None:
        _check_name("tenant", self.tenant)
        _check_int("weight", self.weight)
        _check_int("max_inflight", self.max_inflight)


@dataclass(frozen=True)
class Assignment:
    """A job scheduled to run from ``start`` (inclusive) to ``finish`` (exclusive)."""

    job_id: str
    tenant: str
    start: int
    finish: int


def _validate_jobs(jobs: object) -> list[Job]:
    if not isinstance(jobs, (list, tuple)):
        raise TypeError(f"jobs must be a list or tuple, got {type(jobs).__name__}")
    seen: set[str] = set()
    checked: list[Job] = []
    for index, job in enumerate(jobs):
        if not isinstance(job, Job):
            raise TypeError(f"jobs[{index}] must be a Job, got {type(job).__name__}")
        if job.job_id in seen:
            raise ValueError(f"duplicate job_id: {job.job_id!r}")
        seen.add(job.job_id)
        checked.append(job)
    return checked


def _validate_policies(policies: object) -> dict[str, TenantPolicy]:
    if not isinstance(policies, (list, tuple)):
        raise TypeError(f"policies must be a list or tuple, got {type(policies).__name__}")
    by_tenant: dict[str, TenantPolicy] = {}
    for index, policy in enumerate(policies):
        if not isinstance(policy, TenantPolicy):
            raise TypeError(f"policies[{index}] must be a TenantPolicy, got {type(policy).__name__}")
        if policy.tenant in by_tenant:
            raise ValueError(f"duplicate tenant policy: {policy.tenant!r}")
        by_tenant[policy.tenant] = policy
    return by_tenant


def schedule_fair_share(
    jobs: Sequence[Job],
    policies: Sequence[TenantPolicy],
    *,
    capacity: int,
    starvation_limit: int = DEFAULT_STARVATION_LIMIT,
) -> tuple[Assignment, ...]:
    """Schedule ``jobs`` onto ``capacity`` slots with weighted fair share.

    Raises :class:`TypeError` for wrongly typed arguments or records, and
    :class:`ValueError` for out-of-range values, duplicate ids, or jobs whose
    tenant has no policy.  Empty ``jobs`` yields an empty tuple.
    """
    job_list = _validate_jobs(jobs)
    policy_map = _validate_policies(policies)
    slots = _check_int("capacity", capacity)
    limit = _check_int("starvation_limit", starvation_limit)
    for job in job_list:
        if job.tenant not in policy_map:
            raise ValueError(f"job {job.job_id!r} has no policy for tenant {job.tenant!r}")

    tenants = sorted({job.tenant for job in job_list})
    order = {tenant: rank for rank, tenant in enumerate(tenants)}
    queues: dict[str, deque[Job]] = {tenant: deque() for tenant in tenants}
    for job in job_list:
        queues[job.tenant].append(job)
    virtual: dict[str, Fraction] = {tenant: Fraction(0) for tenant in tenants}
    inflight: dict[str, int] = {tenant: 0 for tenant in tenants}
    skipped: dict[str, int] = {tenant: 0 for tenant in tenants}

    running: list[tuple[int, int, str]] = []  # (finish, sequence, tenant)
    assignments: list[Assignment] = []
    now = 0
    sequence = 0
    pending = len(job_list)

    while pending or running:
        while len(running) < slots and pending:
            candidates = [
                tenant
                for tenant in tenants
                if queues[tenant] and inflight[tenant] < policy_map[tenant].max_inflight
            ]
            if not candidates:
                break
            starved = [tenant for tenant in candidates if skipped[tenant] >= limit]
            if starved:
                chosen = min(starved, key=lambda t: (-skipped[t], order[t]))
            else:
                chosen = min(candidates, key=lambda t: (virtual[t], order[t]))

            job = queues[chosen].popleft()
            policy = policy_map[chosen]
            virtual[chosen] += Fraction(job.duration, policy.weight)
            inflight[chosen] += 1
            skipped[chosen] = 0
            for tenant in candidates:
                if tenant != chosen:
                    skipped[tenant] += 1

            finish = now + job.duration
            heapq.heappush(running, (finish, sequence, chosen))
            sequence += 1
            assignments.append(Assignment(job.job_id, chosen, now, finish))
            pending -= 1

        if not running:
            break
        now = running[0][0]
        while running and running[0][0] == now:
            _, _, tenant = heapq.heappop(running)
            inflight[tenant] -= 1

    return tuple(assignments)
