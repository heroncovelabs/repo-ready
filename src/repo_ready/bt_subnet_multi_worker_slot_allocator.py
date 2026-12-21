"""Allocate concurrent worker slots across a shared miner identity.

Several workers can run under one miner identity.  Each worker hosts a fixed
number of concurrent slots, the identity as a whole has a concurrency cap, and
every org whose public repo or private repo is being worked on has its own
concurrency cap.  :func:`allocate_slots` assigns pending :class:`SlotRequest`
items to workers without exceeding any of those limits, taking slots already
held by ``active`` assignments into account.

Allocation is deterministic.  Requests are served in order of descending
``priority``, then Graded jobs before ungraded ones, then by ``job_id``.  Each
admitted request goes to the worker with the most free slots, ties broken by
``worker_id``, which spreads load evenly.  A request that cannot be placed is
deferred with the first limit that blocked it, checked in the order identity
cap, org cap, worker capacity.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
VISIBILITIES = (PUBLIC_REPO, PRIVATE_REPO)

REASON_IDENTITY_CAP = "identity_cap"
REASON_ORG_CAP = "org_cap"
REASON_WORKER_CAPACITY = "worker_capacity"

SIGNATURE = "The Ormas team"


class SlotAllocationError(ValueError):
    """Raised for malformed workers, requests, caps or active assignments."""


def _require_id(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SlotAllocationError(f"{field} must be a non-empty string")
    return value


def _require_count(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SlotAllocationError(f"{field} must be an integer")
    if value < 0:
        raise SlotAllocationError(f"{field} must not be negative")
    return value


@dataclass(frozen=True)
class WorkerSpec:
    """A worker under the shared miner identity and its slot capacity."""

    worker_id: str
    capacity: int

    def __post_init__(self) -> None:
        _require_id(self.worker_id, "worker_id")
        _require_count(self.capacity, f"worker {self.worker_id!r} capacity")


@dataclass(frozen=True)
class SlotRequest:
    """A pending job that needs one concurrent slot."""

    job_id: str
    org: str
    visibility: str = PUBLIC_REPO
    priority: int = 0
    graded: bool = False

    def __post_init__(self) -> None:
        _require_id(self.job_id, "job_id")
        _require_id(self.org, f"job {self.job_id!r} org")
        if self.visibility not in VISIBILITIES:
            raise SlotAllocationError(
                f"job {self.job_id!r} visibility must be one of {VISIBILITIES!r}"
            )
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise SlotAllocationError(f"job {self.job_id!r} priority must be an integer")
        if not isinstance(self.graded, bool):
            raise SlotAllocationError(f"job {self.job_id!r} graded must be a bool")


@dataclass(frozen=True, order=True)
class SlotAssignment:
    """A job holding one slot on a worker."""

    job_id: str
    org: str
    worker_id: str

    def __post_init__(self) -> None:
        _require_id(self.job_id, "job_id")
        _require_id(self.org, f"job {self.job_id!r} org")
        _require_id(self.worker_id, f"job {self.job_id!r} worker_id")


@dataclass(frozen=True)
class DeferredRequest:
    """A request that could not be placed and the limit that blocked it."""

    request: SlotRequest
    reason: str


@dataclass(frozen=True)
class AllocationPlan:
    """Outcome of one allocation round.

    ``assignments`` holds only newly placed requests, in service order.
    ``org_usage`` and ``worker_usage`` include active and new slots.
    """

    assignments: tuple[SlotAssignment, ...]
    deferred: tuple[DeferredRequest, ...]
    org_usage: Mapping[str, int]
    worker_usage: Mapping[str, int]
    identity_usage: int
    identity_cap: int


def _service_key(request: SlotRequest) -> tuple[int, bool, str]:
    return (-request.priority, not request.graded, request.job_id)


def allocate_slots(
    workers: Iterable[WorkerSpec],
    requests: Iterable[SlotRequest],
    *,
    identity_cap: int,
    org_caps: Mapping[str, int],
    default_org_cap: int | None = None,
    active: Iterable[SlotAssignment] = (),
) -> AllocationPlan:
    """Place ``requests`` on ``workers`` within every concurrency limit.

    ``org_caps`` maps org name to its concurrency cap; orgs missing from it use
    ``default_org_cap``, and if that is ``None`` a request or active assignment
    for an unknown org raises :class:`SlotAllocationError`.  ``active``
    assignments already occupy slots and must themselves fit every limit.
    """
    _require_count(identity_cap, "identity_cap")
    if default_org_cap is not None:
        _require_count(default_org_cap, "default_org_cap")
    caps: dict[str, int] = {}
    for org, cap in org_caps.items():
        caps[_require_id(org, "org")] = _require_count(cap, f"org {org!r} cap")

    def org_cap(org: str) -> int:
        if org in caps:
            return caps[org]
        if default_org_cap is None:
            raise SlotAllocationError(f"no concurrency cap for org {org!r}")
        return default_org_cap

    capacity: dict[str, int] = {}
    for worker in workers:
        if not isinstance(worker, WorkerSpec):
            raise SlotAllocationError("workers must be WorkerSpec instances")
        if worker.worker_id in capacity:
            raise SlotAllocationError(f"duplicate worker_id {worker.worker_id!r}")
        capacity[worker.worker_id] = worker.capacity

    worker_usage = dict.fromkeys(capacity, 0)
    org_usage: dict[str, int] = {}
    seen_jobs: set[str] = set()
    identity_usage = 0

    for held in active:
        if not isinstance(held, SlotAssignment):
            raise SlotAllocationError("active entries must be SlotAssignment instances")
        if held.job_id in seen_jobs:
            raise SlotAllocationError(f"duplicate job_id {held.job_id!r}")
        if held.worker_id not in capacity:
            raise SlotAllocationError(
                f"active job {held.job_id!r} references unknown worker {held.worker_id!r}"
            )
        seen_jobs.add(held.job_id)
        worker_usage[held.worker_id] += 1
        org_usage[held.org] = org_usage.get(held.org, 0) + 1
        identity_usage += 1
        if worker_usage[held.worker_id] > capacity[held.worker_id]:
            raise SlotAllocationError(
                f"active assignments exceed capacity of worker {held.worker_id!r}"
            )
        if org_usage[held.org] > org_cap(held.org):
            raise SlotAllocationError(f"active assignments exceed cap of org {held.org!r}")
    if identity_usage > identity_cap:
        raise SlotAllocationError("active assignments exceed identity_cap")

    pending: list[SlotRequest] = []
    for request in requests:
        if not isinstance(request, SlotRequest):
            raise SlotAllocationError("requests must be SlotRequest instances")
        if request.job_id in seen_jobs:
            raise SlotAllocationError(f"duplicate job_id {request.job_id!r}")
        seen_jobs.add(request.job_id)
        org_cap(request.org)
        pending.append(request)

    assignments: list[SlotAssignment] = []
    deferred: list[DeferredRequest] = []
    for request in sorted(pending, key=_service_key):
        if identity_usage >= identity_cap:
            deferred.append(DeferredRequest(request, REASON_IDENTITY_CAP))
            continue
        if org_usage.get(request.org, 0) >= org_cap(request.org):
            deferred.append(DeferredRequest(request, REASON_ORG_CAP))
            continue
        free = [
            (capacity[worker_id] - used, worker_id)
            for worker_id, used in worker_usage.items()
            if capacity[worker_id] > used
        ]
        if not free:
            deferred.append(DeferredRequest(request, REASON_WORKER_CAPACITY))
            continue
        _, worker_id = min(free, key=lambda item: (-item[0], item[1]))
        assignments.append(SlotAssignment(request.job_id, request.org, worker_id))
        worker_usage[worker_id] += 1
        org_usage[request.org] = org_usage.get(request.org, 0) + 1
        identity_usage += 1

    return AllocationPlan(
        assignments=tuple(assignments),
        deferred=tuple(deferred),
        org_usage=dict(sorted(org_usage.items())),
        worker_usage=dict(sorted(worker_usage.items())),
        identity_usage=identity_usage,
        identity_cap=identity_cap,
    )


def format_plan(plan: AllocationPlan) -> str:
    """Render ``plan`` as a plain-text summary signed by the Ormas team."""
    lines = [
        f"Slot allocation: {plan.identity_usage}/{plan.identity_cap} identity slots in use",
        f"Placed {len(plan.assignments)} job(s), deferred {len(plan.deferred)}.",
    ]
    lines.extend(
        f"  placed {item.job_id} ({item.org}) on {item.worker_id}"
        for item in plan.assignments
    )
    for item in plan.deferred:
        request = item.request
        label = "Graded " if request.graded else ""
        lines.append(
            f"  deferred {label}{request.visibility} job {request.job_id} "
            f"({request.org}): {item.reason}"
        )
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)
