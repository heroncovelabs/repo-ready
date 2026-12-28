"""Weighted fair-share scheduling of multi-tenant work queues (variant d28c-230).

Each :class:`Tenant` has a positive ``weight``, a ``max_inflight`` cap and a
count of items already ``inflight``.  :func:`schedule` fills up to ``slots``
free worker slots from the pending :class:`WorkItem` queues:

* Within a tenant, items are dispatched FIFO by ``(enqueued_at, item_id)``.
* A tenant at its inflight cap receives nothing more in this round.
* Starvation prevention: an item that has waited at least
  ``starvation_after`` ticks is *starving*.  While any eligible tenant's head
  item is starving, the oldest starving head is dispatched first
  (ties broken by tenant name).
* Otherwise the eligible tenant with the lowest ``load / weight`` ratio is
  served, where ``load`` is its inflight count plus items dispatched so far
  this round (ties broken by tenant name).  Ratios are compared exactly with
  :class:`fractions.Fraction`.

The result is fully deterministic for a given input regardless of the order
in which tenants or items are supplied.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any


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
    """A queue owner with a fair-share weight and an inflight cap."""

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
                f"tenant {self.name!r} inflight exceeds max_inflight"
            )


@dataclass(frozen=True)
class WorkItem:
    """A pending unit of work owned by ``tenant``, enqueued at tick ``enqueued_at``."""

    item_id: str
    tenant: str
    enqueued_at: int

    def __post_init__(self) -> None:
        _require_name(self.item_id, "item_id")
        _require_name(self.tenant, "item tenant")
        _require_int(self.enqueued_at, "enqueued_at", 0)


@dataclass(frozen=True)
class Dispatch:
    """One scheduling decision; ``starved`` marks a starvation-priority pick."""

    item: WorkItem
    starved: bool


@dataclass(frozen=True)
class ScheduleResult:
    """Dispatches in decision order and the items left pending."""

    dispatched: tuple[Dispatch, ...]
    pending: tuple[WorkItem, ...]


def parse_item(record: Mapping[str, Any]) -> WorkItem:
    """Build a :class:`WorkItem` from a mapping with exactly its three fields."""
    if not isinstance(record, Mapping):
        raise FairShareError("work item record must be a mapping")
    expected = {"item_id", "tenant", "enqueued_at"}
    missing = expected - record.keys()
    if missing:
        raise FairShareError(f"work item record missing {sorted(missing)}")
    unknown = record.keys() - expected
    if unknown:
        raise FairShareError(
            f"work item record has unknown fields {sorted(map(str, unknown))}"
        )
    return WorkItem(record["item_id"], record["tenant"], record["enqueued_at"])


def _queue_key(item: WorkItem) -> tuple[int, str]:
    return (item.enqueued_at, item.item_id)


def schedule(
    tenants: Iterable[Tenant],
    items: Iterable[WorkItem],
    *,
    slots: int,
    now: int,
    starvation_after: int,
) -> ScheduleResult:
    """Choose up to ``slots`` items to dispatch at tick ``now``.

    Raises :class:`FairShareError` for duplicate tenants or item ids, items of
    unknown tenants, items enqueued after ``now`` and invalid parameters.
    """
    _require_int(slots, "slots", 0)
    _require_int(now, "now", 0)
    _require_int(starvation_after, "starvation_after", 1)

    by_name: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise FairShareError("tenants must be Tenant instances")
        if tenant.name in by_name:
            raise FairShareError(f"duplicate tenant {tenant.name!r}")
        by_name[tenant.name] = tenant

    seen_ids: set[str] = set()
    grouped: dict[str, list[WorkItem]] = {name: [] for name in by_name}
    for item in items:
        if not isinstance(item, WorkItem):
            raise FairShareError("items must be WorkItem instances")
        if item.item_id in seen_ids:
            raise FairShareError(f"duplicate item_id {item.item_id!r}")
        if item.tenant not in by_name:
            raise FairShareError(
                f"item {item.item_id!r} references unknown tenant {item.tenant!r}"
            )
        if item.enqueued_at > now:
            raise FairShareError(f"item {item.item_id!r} enqueued after now")
        seen_ids.add(item.item_id)
        grouped[item.tenant].append(item)

    queues = {name: deque(sorted(group, key=_queue_key)) for name, group in grouped.items()}
    load = {name: tenant.inflight for name, tenant in by_name.items()}
    starve_before = now - starvation_after

    dispatched: list[Dispatch] = []
    while len(dispatched) < slots:
        eligible = sorted(
            name
            for name, queue in queues.items()
            if queue and load[name] < by_name[name].max_inflight
        )
        if not eligible:
            break
        starving = [name for name in eligible if queues[name][0].enqueued_at <= starve_before]
        if starving:
            chosen = min(starving, key=lambda name: (queues[name][0].enqueued_at, name))
        else:
            chosen = min(
                eligible,
                key=lambda name: (Fraction(load[name], by_name[name].weight), name),
            )
        dispatched.append(Dispatch(queues[chosen].popleft(), bool(starving)))
        load[chosen] += 1

    pending = sorted(
        (item for queue in queues.values() for item in queue),
        key=lambda item: (item.enqueued_at, item.tenant, item.item_id),
    )
    return ScheduleResult(tuple(dispatched), tuple(pending))
