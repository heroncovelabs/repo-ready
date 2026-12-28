"""Weighted fair-share scheduling for multi-tenant work queues (variant d28c-240).

Each :class:`Tenant` has a positive ``weight`` and a ``max_inflight`` cap.
:func:`schedule` fills up to ``slots`` dispatch slots from the pending
:class:`WorkItem` queue one slot at a time:

* A tenant is *eligible* while it has pending work and its inflight count
  (already running plus dispatched in this round) is below its cap.
* Starvation prevention: if any eligible tenant's oldest pending item has
  waited at least ``starvation_age`` (``now - enqueued_at``), the tenant with
  the oldest such item is served first and the dispatch reason is
  ``"starved"``.
* Otherwise the eligible tenant with the smallest virtual finish time
  ``(served + 1) / weight`` is served (reason ``"fair"``), where ``served``
  starts at the tenant's current inflight count.

Ties are broken by tenant name and items within a tenant are served FIFO by
``(enqueued_at, item_id)``, so the output is fully deterministic.  Invalid
input raises :class:`FairShareError`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

REASON_FAIR = "fair"
REASON_STARVED = "starved"

_ITEM_FIELDS = frozenset({"item_id", "tenant", "enqueued_at"})


class FairShareError(ValueError):
    """Raised for malformed tenants, work items or scheduling parameters."""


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
    """A queue owner with a relative share ``weight`` and an inflight cap."""

    name: str
    weight: int = 1
    max_inflight: int = 1

    def __post_init__(self) -> None:
        _require_name(self.name, "tenant name")
        _require_int(self.weight, f"weight of tenant {self.name!r}", 1)
        _require_int(self.max_inflight, f"max_inflight of tenant {self.name!r}", 1)


@dataclass(frozen=True)
class WorkItem:
    """A pending unit of work owned by ``tenant``, enqueued at ``enqueued_at``."""

    item_id: str
    tenant: str
    enqueued_at: int = 0

    def __post_init__(self) -> None:
        _require_name(self.item_id, "item_id")
        _require_name(self.tenant, f"tenant of item {self.item_id!r}")
        _require_int(self.enqueued_at, f"enqueued_at of item {self.item_id!r}", 0)


@dataclass(frozen=True)
class Dispatch:
    """One scheduling decision: ``item_id`` runs in ``slot`` for ``reason``."""

    slot: int
    item_id: str
    tenant: str
    reason: str


def parse_work_items(records: Iterable[Mapping[str, Any]]) -> list[WorkItem]:
    """Build :class:`WorkItem` objects from mappings with exactly the known keys."""
    if isinstance(records, (str, bytes, Mapping)):
        raise FairShareError("records must be an iterable of mappings")
    items = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise FairShareError(f"record {index} must be a mapping")
        keys = set(record)
        unknown = sorted(map(str, keys - _ITEM_FIELDS))
        if unknown:
            raise FairShareError(f"record {index} has unknown field(s): {', '.join(unknown)}")
        missing = sorted({"item_id", "tenant"} - keys)
        if missing:
            raise FairShareError(f"record {index} is missing field(s): {', '.join(missing)}")
        items.append(WorkItem(**record))
    return items


def _index_tenants(tenants: Iterable[Tenant]) -> dict[str, Tenant]:
    by_name: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise FairShareError("tenants must contain Tenant instances")
        if tenant.name in by_name:
            raise FairShareError(f"duplicate tenant {tenant.name!r}")
        by_name[tenant.name] = tenant
    return by_name


def _build_queues(
    items: Iterable[WorkItem], tenants: Mapping[str, Tenant], now: int
) -> dict[str, deque[WorkItem]]:
    seen: set[str] = set()
    pending: dict[str, list[WorkItem]] = {name: [] for name in tenants}
    for item in items:
        if not isinstance(item, WorkItem):
            raise FairShareError("items must contain WorkItem instances")
        if item.item_id in seen:
            raise FairShareError(f"duplicate item_id {item.item_id!r}")
        if item.tenant not in tenants:
            raise FairShareError(f"item {item.item_id!r} names unknown tenant {item.tenant!r}")
        if item.enqueued_at > now:
            raise FairShareError(f"item {item.item_id!r} is enqueued after now ({item.enqueued_at} > {now})")
        seen.add(item.item_id)
        pending[item.tenant].append(item)
    return {
        name: deque(sorted(queue, key=lambda item: (item.enqueued_at, item.item_id)))
        for name, queue in pending.items()
    }


def _initial_inflight(inflight: Mapping[str, int] | None, tenants: Mapping[str, Tenant]) -> dict[str, int]:
    counts = dict.fromkeys(tenants, 0)
    if inflight is None:
        return counts
    if not isinstance(inflight, Mapping):
        raise FairShareError("inflight must be a mapping of tenant name to count")
    for name, count in inflight.items():
        if name not in tenants:
            raise FairShareError(f"inflight names unknown tenant {name!r}")
        _require_int(count, f"inflight count of tenant {name!r}", 0)
        if count > tenants[name].max_inflight:
            raise FairShareError(
                f"inflight count of tenant {name!r} exceeds max_inflight ({count} > {tenants[name].max_inflight})"
            )
        counts[name] = count
    return counts


def schedule(
    tenants: Iterable[Tenant],
    items: Iterable[WorkItem],
    *,
    slots: int,
    now: int = 0,
    inflight: Mapping[str, int] | None = None,
    starvation_age: int | None = None,
) -> list[Dispatch]:
    """Return up to ``slots`` dispatches in the order they should be started.

    ``inflight`` gives each tenant's already-running item count; omitted
    tenants have none.  ``starvation_age`` of ``None`` disables starvation
    prevention.  Fewer than ``slots`` dispatches are returned when no tenant
    is eligible.
    """
    _require_int(slots, "slots", 0)
    _require_int(now, "now", 0)
    if starvation_age is not None:
        _require_int(starvation_age, "starvation_age", 1)
    by_name = _index_tenants(tenants)
    queues = _build_queues(items, by_name, now)
    running = _initial_inflight(inflight, by_name)
    served = dict(running)

    dispatches: list[Dispatch] = []
    while len(dispatches) < slots:
        eligible = sorted(
            name for name, queue in queues.items() if queue and running[name] < by_name[name].max_inflight
        )
        if not eligible:
            break
        starved = []
        if starvation_age is not None:
            starved = [name for name in eligible if now - queues[name][0].enqueued_at >= starvation_age]
        if starved:
            chosen = min(starved, key=lambda name: (queues[name][0].enqueued_at, name))
            reason = REASON_STARVED
        else:
            chosen = min(eligible, key=lambda name: (Fraction(served[name] + 1, by_name[name].weight), name))
            reason = REASON_FAIR
        item = queues[chosen].popleft()
        running[chosen] += 1
        served[chosen] += 1
        dispatches.append(Dispatch(slot=len(dispatches), item_id=item.item_id, tenant=chosen, reason=reason))
    return dispatches
