"""Weighted fair-share scheduling of multi-tenant work queues (variant d28c-070).

``plan_dispatch`` simulates a pool of ``workers`` identical workers that pull
jobs from several tenants.  Each job names its tenant, the logical tick at
which it was submitted, and how many ticks it runs.  Each tenant has a
``TenantPolicy`` with:

- ``weight``: its share of dispatches relative to other tenants (weighted
  fair share: the tenant with the lowest ``dispatched / weight`` goes next);
- ``max_inflight``: the most jobs of that tenant that may run at once.

Starvation prevention: any queued job that has waited at least
``starvation_limit`` ticks is dispatched before fair-share selection applies,
oldest first.

The simulation is event driven (time jumps between submissions, completions
and starvation deadlines), so large tick values cost nothing.  Ties are broken
by submission tick, then job id, then tenant name, so identical inputs always
yield an identical plan.

Invalid input raises ``TypeError`` when a value has the wrong type and
``FairshareError`` (a ``ValueError``) when a value has the right type but an
invalid value.  Every record is validated, including ones that could not change
the plan.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Dispatch",
    "FairshareError",
    "Job",
    "TenantPolicy",
    "plan_dispatch",
]


class FairshareError(ValueError):
    """Raised when a job, policy, or scheduler argument has an invalid value."""


def _check_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise FairshareError(f"{name} must be a non-empty string")
    return value


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise FairshareError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class Job:
    """One unit of work submitted by a tenant.

    ``submitted_at`` is a logical tick >= 0; ``duration`` is the number of
    ticks the job occupies a worker and must be >= 1.
    """

    job_id: str
    tenant: str
    submitted_at: int
    duration: int

    def __post_init__(self) -> None:
        _check_str("job_id", self.job_id)
        _check_str("tenant", self.tenant)
        _check_int("submitted_at", self.submitted_at, 0)
        _check_int("duration", self.duration, 1)


@dataclass(frozen=True)
class TenantPolicy:
    """Fair-share weight (>= 1) and inflight cap (>= 1) for one tenant."""

    tenant: str
    weight: int
    max_inflight: int

    def __post_init__(self) -> None:
        _check_str("tenant", self.tenant)
        _check_int("weight", self.weight, 1)
        _check_int("max_inflight", self.max_inflight, 1)


@dataclass(frozen=True)
class Dispatch:
    """A job's placement: it starts at ``start`` on ``worker`` and ends at ``end``."""

    job_id: str
    tenant: str
    worker: int
    start: int
    end: int


def _validate_jobs(jobs: object) -> tuple[Job, ...]:
    if not isinstance(jobs, (list, tuple)):
        raise TypeError(f"jobs must be a list or tuple, not {type(jobs).__name__}")
    for index, job in enumerate(jobs):
        if not isinstance(job, Job):
            raise TypeError(f"jobs[{index}] must be a Job, not {type(job).__name__}")
    seen: set[str] = set()
    for job in jobs:
        if job.job_id in seen:
            raise FairshareError(f"duplicate job_id {job.job_id!r}")
        seen.add(job.job_id)
    return tuple(jobs)


def _validate_policies(policies: object) -> dict[str, TenantPolicy]:
    if not isinstance(policies, (list, tuple)):
        raise TypeError(f"policies must be a list or tuple, not {type(policies).__name__}")
    table: dict[str, TenantPolicy] = {}
    for index, policy in enumerate(policies):
        if not isinstance(policy, TenantPolicy):
            raise TypeError(
                f"policies[{index}] must be a TenantPolicy, not {type(policy).__name__}"
            )
        if policy.tenant in table:
            raise FairshareError(f"duplicate policy for tenant {policy.tenant!r}")
        table[policy.tenant] = policy
    return table


def plan_dispatch(
    jobs: Sequence[Job],
    policies: Sequence[TenantPolicy],
    *,
    workers: int,
    starvation_limit: int,
) -> tuple[Dispatch, ...]:
    """Return the dispatch plan for ``jobs`` under ``policies``.

    ``workers`` (>= 1) is the number of parallel workers.  ``starvation_limit``
    (>= 0) is the number of ticks a job may wait before it jumps the fair-share
    order; 0 makes every waiting job starved, so dispatch is plain FIFO.

    Returns the dispatches in the order they were made.  Empty ``jobs`` returns
    an empty tuple.  Every job must name a tenant that has a policy.
    """
    job_tuple = _validate_jobs(jobs)
    table = _validate_policies(policies)
    worker_count = _check_int("workers", workers, 1)
    limit = _check_int("starvation_limit", starvation_limit, 0)

    for job in job_tuple:
        if job.tenant not in table:
            raise FairshareError(f"no policy for tenant {job.tenant!r}")
    if not job_tuple:
        return ()

    pending = sorted(job_tuple, key=lambda j: (j.submitted_at, j.job_id))
    # Never more workers than jobs: extra workers could not change the plan.
    free_workers = list(range(min(worker_count, len(job_tuple))))
    running: list[tuple[int, int, Job]] = []  # (end, worker, job)
    inflight: dict[str, int] = {name: 0 for name in table}
    served: dict[str, int] = {name: 0 for name in table}
    plan: list[Dispatch] = []

    now = pending[0].submitted_at
    while pending or running:
        for entry in [r for r in running if r[0] <= now]:
            running.remove(entry)
            end, worker, job = entry
            free_workers.append(worker)
            inflight[job.tenant] -= 1
        free_workers.sort()

        while free_workers:
            eligible = [
                job
                for job in pending
                if job.submitted_at <= now
                and inflight[job.tenant] < table[job.tenant].max_inflight
            ]
            if not eligible:
                break
            starved = [job for job in eligible if now - job.submitted_at >= limit]
            if starved:
                choice = starved[0]
            else:
                tenant = min(
                    {job.tenant for job in eligible},
                    key=lambda name: (Fraction(served[name], table[name].weight), name),
                )
                choice = next(job for job in eligible if job.tenant == tenant)

            pending.remove(choice)
            worker = free_workers.pop(0)
            inflight[choice.tenant] += 1
            served[choice.tenant] += 1
            end = now + choice.duration
            running.append((end, worker, choice))
            plan.append(
                Dispatch(
                    job_id=choice.job_id,
                    tenant=choice.tenant,
                    worker=worker,
                    start=now,
                    end=end,
                )
            )

        candidates = [end for end, _, _ in running]
        for job in pending:
            for when in (job.submitted_at, job.submitted_at + limit):
                if when > now:
                    candidates.append(when)
        if not candidates:
            break
        now = min(candidates)

    return tuple(plan)
