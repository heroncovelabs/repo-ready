"""Weighted fair-share scheduling for multi-tenant work queues (variant d28c-130).

Each :class:`Tenant` has a positive ``weight`` and a ``max_inflight`` cap.
:func:`schedule` fills up to ``capacity`` free worker slots from the queued
:class:`WorkItem` records and returns a :class:`SchedulePlan`.

Selection rules, applied once per slot:

* A tenant is *eligible* when it has queued work and its inflight count
  (already running plus dispatched in this round) is below ``max_inflight``.
* Starvation prevention: if any eligible tenant's oldest item has waited at
  least ``starvation_after`` time units (``now - enqueued_at``), the oldest
  such item is dispatched first, regardless of share.
* Otherwise the eligible tenant with the lowest ``inflight / weight`` ratio
  is served, so long-run throughput is proportional to weight.

Within a tenant items run FIFO by ``enqueued_at`` (input order breaks ties).
All remaining ties are broken by tenant name, so results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

DispatchReason = Literal["fair_share", "starvation"]


class FairShareError(ValueError):
    """Raised for malformed tenants, work items or scheduling parameters."""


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
    """A queue owner with a relative share ``weight`` and an inflight cap."""

    name: str
    weight: int = 1
    max_inflight: int = 1

    def __post_init__(self) -> None:
        _require_name(self.name, "tenant name")
        _require_int(self.weight, "weight", 1)
        _require_int(self.max_inflight, "max_inflight", 1)


@dataclass(frozen=True)
class WorkItem:
    """A queued unit of work owned by ``tenant``, enqueued at ``enqueued_at``."""

    item_id: str
    tenant: str
    enqueued_at: int = 0

    def __post_init__(self) -> None:
        _require_name(self.item_id, "item_id")
        _require_name(self.tenant, "tenant")
        _require_int(self.enqueued_at, "enqueued_at", 0)


@dataclass(frozen=True)
class Dispatch:
    """One work item assigned to a free slot, with the rule that chose it."""

    item_id: str
    tenant: str
    reason: DispatchReason


@dataclass(frozen=True)
class SchedulePlan:
    """Dispatches in slot order, plus the ids of items left queued (input order)."""

    dispatched: tuple[Dispatch, ...]
    deferred: tuple[str, ...]


def parse_work_items(records: Iterable[Mapping[str, Any]]) -> tuple[WorkItem, ...]:
    """Build :class:`WorkItem` objects from mapping records.

    Each record needs ``item_id`` and ``tenant`` keys and may carry
    ``enqueued_at``; unknown keys are rejected so typos fail loudly.
    """
    allowed = {"item_id", "tenant", "enqueued_at"}
    items = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise FairShareError(f"record {index} must be a mapping")
        unknown = sorted(set(record) - allowed, key=str)
        if unknown:
            raise FairShareError(f"record {index} has unknown keys: {unknown}")
        missing = [key for key in ("item_id", "tenant") if key not in record]
        if missing:
            raise FairShareError(f"record {index} is missing keys: {missing}")
        try:
            items.append(WorkItem(**record))
        except FairShareError as exc:
            raise FairShareError(f"record {index}: {exc}") from None
    return tuple(items)


def schedule(
    tenants: Iterable[Tenant],
    items: Iterable[WorkItem],
    *,
    capacity: int,
    now: int,
    inflight: Mapping[str, int] | None = None,
    starvation_after: int | None = None,
) -> SchedulePlan:
    """Assign up to ``capacity`` queued items to free slots.

    ``inflight`` gives the number of items each tenant already has running
    (missing tenants count as zero).  ``starvation_after`` of ``None``
    disables starvation prevention.  Raises :class:`FairShareError` on
    invalid input.
    """
    _require_int(capacity, "capacity", 0)
    _require_int(now, "now", 0)
    if starvation_after is not None:
        _require_int(starvation_after, "starvation_after", 1)

    by_name: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise FairShareError("tenants must be Tenant instances")
        if tenant.name in by_name:
            raise FairShareError(f"duplicate tenant: {tenant.name!r}")
        by_name[tenant.name] = tenant

    running: dict[str, int] = dict.fromkeys(by_name, 0)
    for name, count in (inflight or {}).items():
        if name not in by_name:
            raise FairShareError(f"inflight names unknown tenant: {name!r}")
        _require_int(count, f"inflight[{name!r}]", 0)
        running[name] = count

    queues: dict[str, list[WorkItem]] = {name: [] for name in by_name}
    order: list[WorkItem] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, WorkItem):
            raise FairShareError("items must be WorkItem instances")
        if item.item_id in seen:
            raise FairShareError(f"duplicate item_id: {item.item_id!r}")
        if item.tenant not in by_name:
            raise FairShareError(f"item {item.item_id!r} names unknown tenant: {item.tenant!r}")
        if item.enqueued_at > now:
            raise FairShareError(f"item {item.item_id!r} is enqueued after now")
        seen.add(item.item_id)
        order.append(item)
    for item in sorted(order, key=lambda item: item.enqueued_at):
        queues[item.tenant].append(item)

    dispatched: list[Dispatch] = []
    heads = dict.fromkeys(by_name, 0)
    while len(dispatched) < capacity:
        eligible = sorted(
            name
            for name, tenant in by_name.items()
            if heads[name] < len(queues[name]) and running[name] < tenant.max_inflight
        )
        if not eligible:
            break
        starved = []
        if starvation_after is not None:
            starved = [
                name
                for name in eligible
                if now - queues[name][heads[name]].enqueued_at >= starvation_after
            ]
        if starved:
            name = min(starved, key=lambda n: (queues[n][heads[n]].enqueued_at, n))
            reason: DispatchReason = "starvation"
        else:
            name = min(eligible, key=lambda n: (Fraction(running[n], by_name[n].weight), n))
            reason = "fair_share"
        item = queues[name][heads[name]]
        heads[name] += 1
        running[name] += 1
        dispatched.append(Dispatch(item.item_id, name, reason))

    taken = {dispatch.item_id for dispatch in dispatched}
    deferred = tuple(item.item_id for item in order if item.item_id not in taken)
    return SchedulePlan(tuple(dispatched), deferred)
