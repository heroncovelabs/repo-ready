"""Schedule multi-tenant work queues by weighted fair share (variant d28c-060).

Each :class:`Tenant` has a positive ``weight``, a ``max_inflight`` cap and the
number of items it already has ``inflight``.  Each :class:`WorkItem` belongs to
one tenant and records the tick it was ``enqueued_at``.

:func:`schedule_fair_share` fills up to ``capacity`` dispatch slots:

* Every tenant's queue is served FIFO by ``(enqueued_at, item_id)``.
* A tenant is eligible while it has queued work and
  ``inflight + dispatched < max_inflight``.
* Starvation prevention: if any eligible tenant's head item has waited at
  least ``starvation_age`` ticks, the oldest such item is dispatched first
  (ties broken by tenant name, then item id) with reason ``"starvation"``.
* Otherwise the eligible tenant with the lowest weighted share
  ``(inflight + dispatched) / weight`` is served with reason ``"fair"``
  (ties broken by higher weight, then tenant name).

Shares are compared as exact fractions, so the result depends only on the
inputs, never on their order.  :func:`parse_tenants` and
:func:`parse_work_items` build validated records from plain mappings (for
example decoded JSON).  Invalid input raises :class:`FairShareError`.  Only the
Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "Dispatch",
    "FairShareError",
    "SchedulePlan",
    "Tenant",
    "WorkItem",
    "parse_tenants",
    "parse_work_items",
    "schedule_fair_share",
]

REASON_FAIR = "fair"
REASON_STARVATION = "starvation"


class FairShareError(ValueError):
    """Raised for malformed tenants, work items or scheduling parameters."""


def _check_name(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise FairShareError(f"{field} must be a non-empty string without surrounding whitespace")


def _check_int(value: object, field: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FairShareError(f"{field} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise FairShareError(f"{field} must be >= {minimum}, got {value}")


@dataclass(frozen=True)
class Tenant:
    """A tenant sharing the work queue."""

    name: str
    weight: int
    max_inflight: int
    inflight: int = 0

    def __post_init__(self) -> None:
        _check_name(self.name, "tenant name")
        _check_int(self.weight, f"tenant {self.name!r}: weight", minimum=1)
        _check_int(self.max_inflight, f"tenant {self.name!r}: max_inflight", minimum=0)
        _check_int(self.inflight, f"tenant {self.name!r}: inflight", minimum=0)
        if self.inflight > self.max_inflight:
            raise FairShareError(
                f"tenant {self.name!r}: inflight {self.inflight} exceeds max_inflight {self.max_inflight}"
            )


@dataclass(frozen=True)
class WorkItem:
    """One queued unit of work owned by ``tenant``."""

    item_id: str
    tenant: str
    enqueued_at: int

    def __post_init__(self) -> None:
        _check_name(self.item_id, "item_id")
        _check_name(self.tenant, f"item {self.item_id!r}: tenant")
        _check_int(self.enqueued_at, f"item {self.item_id!r}: enqueued_at", minimum=0)


@dataclass(frozen=True)
class Dispatch:
    """An item chosen for dispatch, in slot order."""

    slot: int
    item_id: str
    tenant: str
    reason: str


@dataclass(frozen=True)
class SchedulePlan:
    """Result of :func:`schedule_fair_share`.

    ``deferred`` lists the item ids left queued, ordered by
    ``(tenant, enqueued_at, item_id)``.
    """

    dispatched: tuple[Dispatch, ...]
    deferred: tuple[str, ...]

    def counts_by_tenant(self) -> dict[str, int]:
        """Return the number of dispatched items per tenant, sorted by name."""
        counts: dict[str, int] = {}
        for dispatch in self.dispatched:
            counts[dispatch.tenant] = counts.get(dispatch.tenant, 0) + 1
        return dict(sorted(counts.items()))


def _from_mapping(
    record: object, index: int, kind: str, required: tuple[str, ...], optional: tuple[str, ...]
) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise FairShareError(f"{kind} record {index} must be a mapping, got {type(record).__name__}")
    keys = set(record)
    missing = sorted(set(required) - keys)
    if missing:
        raise FairShareError(f"{kind} record {index} is missing field(s): {', '.join(missing)}")
    unknown = sorted(str(key) for key in keys - set(required) - set(optional))
    if unknown:
        raise FairShareError(f"{kind} record {index} has unknown field(s): {', '.join(unknown)}")
    return dict(record)


def parse_tenants(records: Iterable[Mapping[str, Any]]) -> tuple[Tenant, ...]:
    """Build :class:`Tenant` records from mappings, sorted by name."""
    tenants = [
        Tenant(**_from_mapping(record, index, "tenant", ("name", "weight", "max_inflight"), ("inflight",)))
        for index, record in enumerate(records)
    ]
    return tuple(sorted(tenants, key=lambda tenant: tenant.name))


def parse_work_items(records: Iterable[Mapping[str, Any]]) -> tuple[WorkItem, ...]:
    """Build :class:`WorkItem` records from mappings, sorted by ``(enqueued_at, item_id)``."""
    items = [
        WorkItem(**_from_mapping(record, index, "work item", ("item_id", "tenant", "enqueued_at"), ()))
        for index, record in enumerate(records)
    ]
    return tuple(sorted(items, key=lambda item: (item.enqueued_at, item.item_id)))


def schedule_fair_share(
    tenants: Iterable[Tenant],
    items: Iterable[WorkItem],
    *,
    capacity: int,
    now: int,
    starvation_age: int | None = None,
) -> SchedulePlan:
    """Choose up to ``capacity`` items to dispatch at tick ``now``.

    ``starvation_age`` of ``None`` disables starvation prevention.
    """
    _check_int(capacity, "capacity", minimum=0)
    _check_int(now, "now", minimum=0)
    if starvation_age is not None:
        _check_int(starvation_age, "starvation_age", minimum=1)

    by_name: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise FairShareError(f"tenants must be Tenant instances, got {type(tenant).__name__}")
        if tenant.name in by_name:
            raise FairShareError(f"duplicate tenant {tenant.name!r}")
        by_name[tenant.name] = tenant

    queues: dict[str, list[WorkItem]] = {name: [] for name in by_name}
    seen_ids: set[str] = set()
    for item in items:
        if not isinstance(item, WorkItem):
            raise FairShareError(f"items must be WorkItem instances, got {type(item).__name__}")
        if item.item_id in seen_ids:
            raise FairShareError(f"duplicate item_id {item.item_id!r}")
        if item.tenant not in by_name:
            raise FairShareError(f"item {item.item_id!r} references unknown tenant {item.tenant!r}")
        if item.enqueued_at > now:
            raise FairShareError(f"item {item.item_id!r} is enqueued at {item.enqueued_at}, after now={now}")
        seen_ids.add(item.item_id)
        queues[item.tenant].append(item)
    for queue in queues.values():
        queue.sort(key=lambda item: (item.enqueued_at, item.item_id), reverse=True)

    running = {name: tenant.inflight for name, tenant in by_name.items()}
    dispatched: list[Dispatch] = []
    while len(dispatched) < capacity:
        eligible = sorted(
            name for name, queue in queues.items() if queue and running[name] < by_name[name].max_inflight
        )
        if not eligible:
            break
        reason = REASON_FAIR
        starving = []
        if starvation_age is not None:
            starving = [name for name in eligible if now - queues[name][-1].enqueued_at >= starvation_age]
        if starving:
            reason = REASON_STARVATION
            chosen = min(starving, key=lambda name: (queues[name][-1].enqueued_at, name, queues[name][-1].item_id))
        else:
            chosen = min(
                eligible,
                key=lambda name: (Fraction(running[name], by_name[name].weight), -by_name[name].weight, name),
            )
        item = queues[chosen].pop()
        running[chosen] += 1
        dispatched.append(Dispatch(slot=len(dispatched), item_id=item.item_id, tenant=chosen, reason=reason))

    deferred = tuple(item.item_id for name in sorted(queues) for item in reversed(queues[name]))
    return SchedulePlan(dispatched=tuple(dispatched), deferred=deferred)
