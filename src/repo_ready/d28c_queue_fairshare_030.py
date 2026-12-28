"""Weighted fair-share dispatch for multi-tenant work queues (variant d28c-030).

``schedule_fair_share`` decides which queued jobs fill the free worker slots:

- each tenant's queue is served oldest-first (``enqueued_at``, then ``job_id``);
- a tenant whose running count has reached its ``max_inflight`` cap is skipped;
- starvation prevention: if any eligible tenant's oldest job has waited at
  least ``starvation_age`` ticks, the oldest such job is dispatched first;
- otherwise the eligible tenant with the lowest ``running / weight`` share is
  served, ties broken by tenant name.

Shares are compared as exact fractions, so the same inputs always yield the
same dispatch order.  Invalid inputs raise ``FairShareError``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

JOB_FIELDS = frozenset({"job_id", "tenant", "enqueued_at"})


class FairShareError(ValueError):
    """Raised when tenants, jobs, or scheduling parameters are invalid."""


def _require_name(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise FairShareError(f"{field} must be a non-empty string")


def _require_int(value: object, field: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FairShareError(f"{field} must be an integer")
    if value < minimum:
        raise FairShareError(f"{field} must be >= {minimum}")


@dataclass(frozen=True)
class Tenant:
    """A tenant with a relative share ``weight`` and a running-job cap."""

    name: str
    weight: int
    max_inflight: int

    def __post_init__(self) -> None:
        _require_name(self.name, "tenant name")
        _require_int(self.weight, "weight", 1)
        _require_int(self.max_inflight, "max_inflight", 1)


@dataclass(frozen=True)
class Job:
    """A queued unit of work owned by ``tenant``, enqueued at tick ``enqueued_at``."""

    job_id: str
    tenant: str
    enqueued_at: int

    def __post_init__(self) -> None:
        _require_name(self.job_id, "job_id")
        _require_name(self.tenant, "job tenant")
        _require_int(self.enqueued_at, "enqueued_at", 0)


@dataclass(frozen=True)
class Dispatch:
    """One scheduling decision; ``starved`` marks a starvation-rule pick."""

    job_id: str
    tenant: str
    starved: bool


def parse_job(record: Mapping[str, object]) -> Job:
    """Build a ``Job`` from a mapping with exactly the keys in ``JOB_FIELDS``."""
    if not isinstance(record, Mapping):
        raise FairShareError("job record must be a mapping")
    keys = set(record)
    if keys != JOB_FIELDS:
        missing = sorted(JOB_FIELDS - keys, key=str)
        extra = sorted(keys - JOB_FIELDS, key=str)
        raise FairShareError(f"job record keys invalid: missing={missing} extra={extra}")
    return Job(record["job_id"], record["tenant"], record["enqueued_at"])  # type: ignore[arg-type]


def schedule_fair_share(
    tenants: Iterable[Tenant],
    jobs: Iterable[Job],
    *,
    slots: int,
    now: int,
    starvation_age: int,
    inflight: Mapping[str, int] | None = None,
) -> tuple[Dispatch, ...]:
    """Return up to ``slots`` dispatches in the order they should start.

    ``inflight`` gives each tenant's currently running job count (missing
    tenants count as zero).  Jobs may not be enqueued after ``now``.
    """
    _require_int(slots, "slots", 0)
    _require_int(now, "now", 0)
    _require_int(starvation_age, "starvation_age", 1)

    by_name: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise FairShareError("tenants must be Tenant instances")
        if tenant.name in by_name:
            raise FairShareError(f"duplicate tenant: {tenant.name}")
        by_name[tenant.name] = tenant

    running = {name: 0 for name in by_name}
    for name, count in (inflight or {}).items():
        if name not in by_name:
            raise FairShareError(f"inflight references unknown tenant: {name}")
        _require_int(count, f"inflight[{name}]", 0)
        running[name] = count

    queues: dict[str, list[Job]] = {name: [] for name in by_name}
    seen_ids: set[str] = set()
    for job in jobs:
        if not isinstance(job, Job):
            raise FairShareError("jobs must be Job instances")
        if job.job_id in seen_ids:
            raise FairShareError(f"duplicate job_id: {job.job_id}")
        if job.tenant not in by_name:
            raise FairShareError(f"job {job.job_id} references unknown tenant: {job.tenant}")
        if job.enqueued_at > now:
            raise FairShareError(f"job {job.job_id} is enqueued after now")
        seen_ids.add(job.job_id)
        queues[job.tenant].append(job)
    for queue in queues.values():
        # Reverse order so the oldest job is popped from the end.
        queue.sort(key=lambda job: (job.enqueued_at, job.job_id), reverse=True)

    dispatches: list[Dispatch] = []
    while len(dispatches) < slots:
        eligible = [
            name
            for name, queue in queues.items()
            if queue and running[name] < by_name[name].max_inflight
        ]
        if not eligible:
            break
        starving = [name for name in eligible if now - queues[name][-1].enqueued_at >= starvation_age]
        if starving:
            chosen = min(starving, key=lambda name: (queues[name][-1].enqueued_at, name))
        else:
            chosen = min(eligible, key=lambda name: (Fraction(running[name], by_name[name].weight), name))
        job = queues[chosen].pop()
        running[chosen] += 1
        dispatches.append(Dispatch(job.job_id, chosen, bool(starving)))
    return tuple(dispatches)
