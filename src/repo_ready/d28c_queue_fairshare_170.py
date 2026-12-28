"""Weighted fair-share dispatch for multi-tenant work queues (variant d28c-170).

:func:`schedule_fair_share` decides which pending :class:`Job` records fill
the next ``slots`` free worker slots.  Each :class:`Tenant` has a positive
``weight`` and a ``max_inflight`` cap; jobs already running for a tenant count
both towards its cap and towards its share.

For every slot the scheduler considers the tenants that still have pending
jobs and are below their cap:

1. Starvation prevention: if any such tenant's oldest pending job has waited
   at least ``starvation_age`` time units, the oldest of those jobs is
   dispatched (ties broken by tenant name).
2. Otherwise the tenant with the lowest ``running / weight`` ratio is served
   (compared exactly, ties broken by tenant name) and its oldest job runs.

Within a tenant jobs run in ``(enqueued_at, job_id)`` order, so the result is
fully deterministic for a given input regardless of input ordering.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

REASON_FAIR = "fair"
REASON_STARVATION = "starvation"

DispatchReason = Literal["fair", "starvation"]

_JOB_FIELDS = frozenset({"job_id", "tenant", "enqueued_at"})


class FairShareError(ValueError):
    """Raised for malformed tenants, jobs, records or scheduler arguments."""


def _require_name(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise FairShareError(f"{field} must be a non-empty string")


def _require_int(value: object, field: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FairShareError(f"{field} must be an integer")
    if value < minimum:
        raise FairShareError(f"{field} must be >= {minimum}, got {value}")


@dataclass(frozen=True)
class Tenant:
    """A queue owner with a fair-share weight and a concurrency cap."""

    name: str
    weight: int
    max_inflight: int
    inflight: int = 0

    def __post_init__(self) -> None:
        _require_name(self.name, "tenant name")
        _require_int(self.weight, "weight", 1)
        _require_int(self.max_inflight, "max_inflight", 1)
        _require_int(self.inflight, "inflight", 0)
        if self.inflight > self.max_inflight:
            raise FairShareError(
                f"tenant {self.name!r} inflight {self.inflight} exceeds "
                f"max_inflight {self.max_inflight}"
            )


@dataclass(frozen=True)
class Job:
    """A pending unit of work owned by a tenant."""

    job_id: str
    tenant: str
    enqueued_at: int

    def __post_init__(self) -> None:
        _require_name(self.job_id, "job_id")
        _require_name(self.tenant, "job tenant")
        _require_int(self.enqueued_at, "enqueued_at", 0)


@dataclass(frozen=True)
class Dispatch:
    """One scheduling decision: ``job_id`` fills worker ``slot``."""

    slot: int
    job_id: str
    tenant: str
    reason: DispatchReason


def parse_job_records(records: Iterable[Mapping[str, Any]]) -> tuple[Job, ...]:
    """Build :class:`Job` values from mappings with exactly the job fields.

    Raises :class:`FairShareError` naming the offending record index for
    non-mapping records, missing or unknown keys, and invalid values.
    """
    jobs: list[Job] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise FairShareError(f"record {index} must be a mapping")
        keys = set(record)
        missing = sorted(_JOB_FIELDS - keys)
        if missing:
            raise FairShareError(f"record {index} is missing {', '.join(missing)}")
        unknown = sorted(str(key) for key in keys - _JOB_FIELDS)
        if unknown:
            raise FairShareError(f"record {index} has unknown {', '.join(unknown)}")
        try:
            jobs.append(Job(record["job_id"], record["tenant"], record["enqueued_at"]))
        except FairShareError as exc:
            raise FairShareError(f"record {index}: {exc}") from None
    return tuple(jobs)


def schedule_fair_share(
    tenants: Iterable[Tenant],
    jobs: Iterable[Job],
    *,
    slots: int,
    now: int,
    starvation_age: int,
) -> tuple[Dispatch, ...]:
    """Return up to ``slots`` dispatches in slot order (see module docstring).

    Fewer dispatches are returned when pending jobs run out or every tenant
    with pending work has reached its ``max_inflight`` cap.
    """
    _require_int(slots, "slots", 0)
    _require_int(now, "now", 0)
    _require_int(starvation_age, "starvation_age", 1)

    by_name: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise FairShareError("tenants must contain Tenant instances")
        if tenant.name in by_name:
            raise FairShareError(f"duplicate tenant {tenant.name!r}")
        by_name[tenant.name] = tenant

    queues: dict[str, list[Job]] = {name: [] for name in by_name}
    seen_ids: set[str] = set()
    for job in jobs:
        if not isinstance(job, Job):
            raise FairShareError("jobs must contain Job instances")
        if job.job_id in seen_ids:
            raise FairShareError(f"duplicate job_id {job.job_id!r}")
        if job.tenant not in queues:
            raise FairShareError(f"job {job.job_id!r} references unknown tenant {job.tenant!r}")
        if job.enqueued_at > now:
            raise FairShareError(f"job {job.job_id!r} is enqueued after now")
        seen_ids.add(job.job_id)
        queues[job.tenant].append(job)
    for queue in queues.values():
        # Reverse order so the oldest job can be popped from the end.
        queue.sort(key=lambda job: (job.enqueued_at, job.job_id), reverse=True)

    running = {name: tenant.inflight for name, tenant in by_name.items()}
    dispatches: list[Dispatch] = []
    for slot in range(slots):
        eligible = sorted(
            name for name, queue in queues.items() if queue and running[name] < by_name[name].max_inflight
        )
        if not eligible:
            break
        starving = [name for name in eligible if now - queues[name][-1].enqueued_at >= starvation_age]
        reason: DispatchReason
        if starving:
            chosen = min(starving, key=lambda name: (queues[name][-1].enqueued_at, name))
            reason = REASON_STARVATION
        else:
            chosen = min(eligible, key=lambda name: (Fraction(running[name], by_name[name].weight), name))
            reason = REASON_FAIR
        job = queues[chosen].pop()
        running[chosen] += 1
        dispatches.append(Dispatch(slot, job.job_id, chosen, reason))
    return tuple(dispatches)
