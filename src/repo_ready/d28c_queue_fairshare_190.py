"""Deterministic weighted fair-share scheduling for multi-tenant work queues.

``schedule_fair_share`` simulates a pool of ``capacity`` execution slots shared
by several tenants.  Each tenant has a positive integer ``weight`` (its share of
dispatches) and a ``max_inflight`` cap (the most jobs it may run at once).

Dispatch rules, applied at every decision point:

* Only tenants with queued work and spare inflight budget are eligible.
* Starvation prevention: an eligible tenant that has waited at least
  ``starvation_limit`` time units since it was last served (or since it became
  eligible) is dispatched before any tenant that has not.  Among starved
  tenants the longest-waiting one wins, ties broken by tenant name.
* Otherwise weighted fair share applies (stride scheduling): the tenant with
  the smallest virtual time wins, ties broken by tenant name.  Each dispatch
  advances that tenant's virtual time by ``1 / weight``.
* Jobs of one tenant run in ascending ``job_id`` order.

Inputs are validated strictly and malformed values raise
:class:`FairShareError` with a message that does not echo the input value.
The output depends only on the set of jobs and policies, not on their order.
Only the standard library is used.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

MAX_INT = 10**9
DEFAULT_STARVATION_LIMIT = 100


class FairShareError(ValueError):
    """Raised when scheduling input is malformed or inconsistent."""


def _check_str(value: Any, field: str) -> None:
    if type(value) is not str:
        raise FairShareError(f"{field} must be a str")
    if not value.strip():
        raise FairShareError(f"{field} must be a non-empty string")


def _check_int(value: Any, field: str, minimum: int, maximum: int = MAX_INT) -> None:
    if type(value) is not int:
        raise FairShareError(f"{field} must be an int")
    if value < minimum or value > maximum:
        raise FairShareError(f"{field} is out of range [{minimum}, {maximum}]")


@dataclass(frozen=True)
class Job:
    """A unit of work belonging to one tenant.

    ``duration`` is the number of time units the job occupies a slot.
    """

    job_id: str
    tenant: str
    duration: int = 1

    def __post_init__(self) -> None:
        _check_str(self.job_id, "job_id")
        _check_str(self.tenant, "tenant")
        _check_int(self.duration, "duration", 1)


@dataclass(frozen=True)
class TenantPolicy:
    """Fair-share parameters for one tenant."""

    tenant: str
    weight: int
    max_inflight: int

    def __post_init__(self) -> None:
        _check_str(self.tenant, "tenant")
        _check_int(self.weight, "weight", 1)
        _check_int(self.max_inflight, "max_inflight", 1)


@dataclass(frozen=True)
class ScheduledJob:
    """A job together with the time window it was dispatched into."""

    job_id: str
    tenant: str
    start: int
    end: int
    starved: bool


@dataclass(frozen=True)
class FairShareSchedule:
    """Result of :func:`schedule_fair_share`.

    ``entries`` is in dispatch order.  ``makespan`` is the time the last job
    finishes (0 when there are no jobs).  ``starvation_promotions`` counts the
    dispatches made because of starvation prevention.
    """

    entries: tuple[ScheduledJob, ...]
    makespan: int
    starvation_promotions: int


def _validate_inputs(
    jobs: Any, policies: Any, capacity: Any, starvation_limit: Any
) -> tuple[list[Job], dict[str, TenantPolicy]]:
    _check_int(capacity, "capacity", 1)
    _check_int(starvation_limit, "starvation_limit", 1)
    if not isinstance(jobs, Sequence) or isinstance(jobs, (str, bytes, bytearray)):
        raise FairShareError("jobs must be a sequence of Job")
    if not isinstance(policies, Sequence) or isinstance(policies, (str, bytes, bytearray)):
        raise FairShareError("policies must be a sequence of TenantPolicy")

    policy_by_tenant: dict[str, TenantPolicy] = {}
    for policy in policies:
        if type(policy) is not TenantPolicy:
            raise FairShareError("every policy must be a TenantPolicy")
        if policy.tenant in policy_by_tenant:
            raise FairShareError("duplicate tenant policy")
        policy_by_tenant[policy.tenant] = policy

    job_list: list[Job] = []
    seen_ids: set[str] = set()
    for job in jobs:
        if type(job) is not Job:
            raise FairShareError("every job must be a Job")
        if job.job_id in seen_ids:
            raise FairShareError("duplicate job_id")
        if job.tenant not in policy_by_tenant:
            raise FairShareError("job references a tenant without a policy")
        seen_ids.add(job.job_id)
        job_list.append(job)
    return job_list, policy_by_tenant


def schedule_fair_share(
    jobs: Sequence[Job],
    policies: Sequence[TenantPolicy],
    *,
    capacity: int,
    starvation_limit: int = DEFAULT_STARVATION_LIMIT,
) -> FairShareSchedule:
    """Simulate weighted fair-share dispatch of ``jobs`` over ``capacity`` slots.

    Raises :class:`FairShareError` for wrong argument types, out-of-range
    values, duplicate job ids or tenants, and jobs whose tenant has no policy.
    """
    job_list, policy_by_tenant = _validate_inputs(jobs, policies, capacity, starvation_limit)

    tenants = sorted(policy_by_tenant)
    queues: dict[str, deque[Job]] = {
        name: deque(sorted((j for j in job_list if j.tenant == name), key=lambda j: j.job_id))
        for name in tenants
    }
    virtual: dict[str, Fraction] = {name: Fraction(0) for name in tenants}
    inflight: dict[str, int] = {name: 0 for name in tenants}
    # Time since which each tenant has been continuously eligible and unserved.
    wait_start: dict[str, int | None] = {name: None for name in tenants}
    running: list[tuple[int, int, str]] = []  # (end, sequence, tenant)
    entries: list[ScheduledJob] = []
    promotions = 0
    sequence = 0
    now = 0

    def refresh(at: int) -> None:
        for name in tenants:
            eligible = bool(queues[name]) and inflight[name] < policy_by_tenant[name].max_inflight
            if not eligible:
                wait_start[name] = None
            elif wait_start[name] is None:
                wait_start[name] = at

    refresh(now)
    while True:
        running = [r for r in running if r[0] > now]
        for name in tenants:
            inflight[name] = 0
        for _, _, name in running:
            inflight[name] += 1
        refresh(now)

        while len(running) < capacity:
            eligible = [(n, since) for n in tenants if (since := wait_start[n]) is not None]
            if not eligible:
                break
            starved = [(n, since) for n, since in eligible if now - since >= starvation_limit]
            if starved:
                chosen = min(starved, key=lambda item: (item[1], item[0]))[0]
                promoted = True
            else:
                chosen = min((n for n, _ in eligible), key=lambda n: (virtual[n], n))
                promoted = False
            job = queues[chosen].popleft()
            policy = policy_by_tenant[chosen]
            virtual[chosen] += Fraction(1, policy.weight)
            end = now + job.duration
            running.append((end, sequence, chosen))
            sequence += 1
            inflight[chosen] += 1
            if promoted:
                promotions += 1
            entries.append(ScheduledJob(job.job_id, chosen, now, end, promoted))
            wait_start[chosen] = None
            refresh(now)

        if not running:
            break
        now = min(r[0] for r in running)

    makespan = max((e.end for e in entries), default=0)
    return FairShareSchedule(tuple(entries), makespan, promotions)
