"""Weighted fair-share scheduling of multi-tenant work queues.

Pure standard library.  :func:`schedule_fairshare` picks up to ``slots`` jobs
from per-tenant FIFO queues:

- Each tenant is a :class:`Tenant` with a positive integer ``weight`` and an
  optional ``inflight_cap`` (a non-negative integer limiting how many jobs
  that tenant may receive in one scheduling pass; ``None`` means uncapped).
- Each :class:`Job` belongs to one tenant and keeps the order it was
  submitted in.
- Each pick goes to the eligible tenant with the lowest virtual time
  (``dispatched / weight``).  Ties are broken by tenant name, so the output
  is deterministic.
- Starvation prevention: a tenant whose head job has been passed over for at
  least ``starvation_rounds`` consecutive picks is served before any other
  tenant, oldest waiting first.

Malformed input raises :class:`FairShareError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_STARVATION_ROUNDS",
    "FairShareError",
    "Job",
    "ScheduleResult",
    "Tenant",
    "schedule_fairshare",
]

DEFAULT_STARVATION_ROUNDS = 8


class FairShareError(ValueError):
    """Raised for malformed tenants, jobs or scheduling arguments."""


@dataclass(frozen=True)
class Tenant:
    """A tenant with a fair-share ``weight`` and optional ``inflight_cap``."""

    name: str
    weight: int = 1
    inflight_cap: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise FairShareError("tenant name must be a non-empty string")
        if isinstance(self.weight, bool) or not isinstance(self.weight, int) or self.weight < 1:
            raise FairShareError(f"tenant {self.name!r} weight must be a positive integer")
        if self.inflight_cap is not None and (
            isinstance(self.inflight_cap, bool)
            or not isinstance(self.inflight_cap, int)
            or self.inflight_cap < 0
        ):
            raise FairShareError(f"tenant {self.name!r} inflight_cap must be a non-negative integer or None")


@dataclass(frozen=True)
class Job:
    """A unit of work submitted by ``tenant``; ``job_id`` must be non-empty."""

    job_id: str
    tenant: str

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id.strip():
            raise FairShareError("job_id must be a non-empty string")
        if not isinstance(self.tenant, str) or not self.tenant.strip():
            raise FairShareError(f"job {self.job_id!r} tenant must be a non-empty string")


@dataclass(frozen=True)
class ScheduleResult:
    """Outcome of one scheduling pass.

    ``dispatched`` lists job ids in the order they were picked.
    ``deferred`` lists job ids that were not picked, in submission order.
    ``served`` maps tenant name to the number of jobs dispatched to it.
    """

    dispatched: tuple[str, ...]
    deferred: tuple[str, ...]
    served: dict[str, int] = field(default_factory=dict)


def _coerce_tenants(tenants: Iterable[Tenant | Mapping[str, object]]) -> dict[str, Tenant]:
    result: dict[str, Tenant] = {}
    for item in tenants:
        if isinstance(item, Mapping):
            try:
                tenant = Tenant(
                    name=item.get("name"),  # type: ignore[arg-type]
                    weight=item.get("weight", 1),  # type: ignore[arg-type]
                    inflight_cap=item.get("inflight_cap"),  # type: ignore[arg-type]
                )
            except TypeError as exc:
                raise FairShareError(f"malformed tenant record: {dict(item)!r}") from exc
        elif isinstance(item, Tenant):
            tenant = item
        else:
            raise FairShareError(f"tenant must be a Tenant or mapping, got {type(item).__name__}")
        if tenant.name in result:
            raise FairShareError(f"duplicate tenant {tenant.name!r}")
        result[tenant.name] = tenant
    return result


def _coerce_jobs(jobs: Iterable[Job | Mapping[str, object]]) -> list[Job]:
    result: list[Job] = []
    for item in jobs:
        if isinstance(item, Mapping):
            try:
                job = Job(job_id=item.get("job_id"), tenant=item.get("tenant"))  # type: ignore[arg-type]
            except TypeError as exc:
                raise FairShareError(f"malformed job record: {dict(item)!r}") from exc
        elif isinstance(item, Job):
            job = item
        else:
            raise FairShareError(f"job must be a Job or mapping, got {type(item).__name__}")
        result.append(job)
    return result


def schedule_fairshare(
    tenants: Iterable[Tenant | Mapping[str, object]],
    jobs: Iterable[Job | Mapping[str, object]],
    *,
    slots: int,
    starvation_rounds: int = DEFAULT_STARVATION_ROUNDS,
) -> ScheduleResult:
    """Pick up to ``slots`` jobs fairly across tenants.

    Raises :class:`FairShareError` for a non-integer or negative ``slots``, a
    ``starvation_rounds`` below 1, duplicate tenants, a job referring to an
    unknown tenant, duplicate job ids, or any malformed record.
    """
    if isinstance(slots, bool) or not isinstance(slots, int) or slots < 0:
        raise FairShareError("slots must be a non-negative integer")
    if isinstance(starvation_rounds, bool) or not isinstance(starvation_rounds, int) or starvation_rounds < 1:
        raise FairShareError("starvation_rounds must be a positive integer")

    tenant_map = _coerce_tenants(tenants)
    job_list = _coerce_jobs(jobs)

    queues: dict[str, list[Job]] = {name: [] for name in tenant_map}
    seen_ids: set[str] = set()
    for job in job_list:
        if job.job_id in seen_ids:
            raise FairShareError(f"duplicate job_id {job.job_id!r}")
        seen_ids.add(job.job_id)
        if job.tenant not in tenant_map:
            raise FairShareError(f"job {job.job_id!r} references unknown tenant {job.tenant!r}")
        queues[job.tenant].append(job)

    cursors = {name: 0 for name in tenant_map}
    dispatched_count = {name: 0 for name in tenant_map}
    waiting = {name: 0 for name in tenant_map}  # consecutive picks passed over
    picked: list[str] = []
    total_picks = 0

    def eligible(name: str) -> bool:
        if cursors[name] >= len(queues[name]):
            return False
        cap = tenant_map[name].inflight_cap
        return cap is None or dispatched_count[name] < cap

    while total_picks < slots:
        candidates = [name for name in tenant_map if eligible(name)]
        if not candidates:
            break
        starving = [n for n in candidates if waiting[n] >= starvation_rounds]
        if starving:
            chosen = min(starving, key=lambda n: (-waiting[n], n))
        else:
            chosen = min(
                candidates,
                key=lambda n: (dispatched_count[n] / tenant_map[n].weight, n),
            )
        job = queues[chosen][cursors[chosen]]
        cursors[chosen] += 1
        dispatched_count[chosen] += 1
        picked.append(job.job_id)
        total_picks += 1
        for name in candidates:
            waiting[name] = 0 if name == chosen else waiting[name] + 1

    picked_set = set(picked)
    deferred = tuple(job.job_id for job in job_list if job.job_id not in picked_set)
    served = {name: count for name, count in dispatched_count.items() if count}
    return ScheduleResult(dispatched=tuple(picked), deferred=deferred, served=served)
