"""Weighted fair-share scheduling for multi-tenant work queues (variant d28c-080).

Each :class:`TenantConfig` has a positive integer ``weight`` and a
``max_inflight`` cap.  :func:`plan_dispatch` fills up to ``capacity`` free
worker slots from the pending :class:`WorkItem` queue and returns the chosen
items in dispatch order as :class:`Dispatch` records.

Selection rules, applied once per slot:

1. A tenant is *eligible* when it has pending work and its inflight count
   (already running plus dispatched in this plan) is below ``max_inflight``.
2. Starvation prevention: if any eligible tenant's oldest pending item has
   waited at least ``starvation_after`` time units, the oldest such item is
   dispatched first (ties broken by tenant name).
3. Otherwise the eligible tenant with the lowest ``inflight / weight`` share
   is served (ties broken by higher weight, then tenant name).

Each tenant's queue is FIFO by ``(enqueued_at, item_id)``.  Shares are
compared as exact fractions, so the plan is fully deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

REASON_FAIR_SHARE = "fair_share"
REASON_STARVATION = "starvation"

_RECORD_KEYS = frozenset({"item_id", "tenant", "enqueued_at"})


class FairShareError(ValueError):
    """Raised for malformed tenants, work items or scheduling parameters."""


def _require_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise FairShareError(f"{field} must be a non-empty string without surrounding whitespace")
    return value


def _require_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FairShareError(f"{field} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise FairShareError(f"{field} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TenantConfig:
    """A tenant's fair-share weight and inflight cap (``0`` pauses the tenant)."""

    name: str
    weight: int
    max_inflight: int

    def __post_init__(self) -> None:
        _require_name(self.name, "tenant name")
        _require_int(self.weight, f"weight of tenant {self.name!r}", 1)
        _require_int(self.max_inflight, f"max_inflight of tenant {self.name!r}", 0)


@dataclass(frozen=True)
class WorkItem:
    """A pending unit of work owned by ``tenant``, enqueued at ``enqueued_at``."""

    item_id: str
    tenant: str
    enqueued_at: int

    def __post_init__(self) -> None:
        _require_name(self.item_id, "item_id")
        _require_name(self.tenant, f"tenant of item {self.item_id!r}")
        _require_int(self.enqueued_at, f"enqueued_at of item {self.item_id!r}", 0)


@dataclass(frozen=True)
class Dispatch:
    """One scheduling decision: which item runs and why it was chosen."""

    item_id: str
    tenant: str
    reason: str


def work_items_from_records(records: Iterable[Mapping[str, object]]) -> tuple[WorkItem, ...]:
    """Build :class:`WorkItem` objects from mappings with exactly the item fields."""
    if isinstance(records, (str, bytes, Mapping)):
        raise FairShareError("records must be an iterable of mappings")
    items = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise FairShareError(f"record {index} must be a mapping, got {type(record).__name__}")
        keys = set(record)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys, key=str)
            extra = sorted(keys - _RECORD_KEYS, key=str)
            raise FairShareError(f"record {index} has missing keys {missing} and unexpected keys {extra}")
        items.append(WorkItem(record["item_id"], record["tenant"], record["enqueued_at"]))  # type: ignore[arg-type]
    return tuple(items)


def _index_tenants(tenants: Iterable[TenantConfig]) -> dict[str, TenantConfig]:
    by_name: dict[str, TenantConfig] = {}
    for tenant in tenants:
        if not isinstance(tenant, TenantConfig):
            raise FairShareError(f"tenants must be TenantConfig instances, got {type(tenant).__name__}")
        if tenant.name in by_name:
            raise FairShareError(f"duplicate tenant {tenant.name!r}")
        by_name[tenant.name] = tenant
    return by_name


def _build_queues(
    items: Iterable[WorkItem], tenants: Mapping[str, TenantConfig], now: int
) -> dict[str, list[WorkItem]]:
    queues: dict[str, list[WorkItem]] = {name: [] for name in tenants}
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, WorkItem):
            raise FairShareError(f"items must be WorkItem instances, got {type(item).__name__}")
        if item.item_id in seen:
            raise FairShareError(f"duplicate item_id {item.item_id!r}")
        if item.tenant not in tenants:
            raise FairShareError(f"item {item.item_id!r} references unknown tenant {item.tenant!r}")
        if item.enqueued_at > now:
            raise FairShareError(f"item {item.item_id!r} is enqueued after now ({item.enqueued_at} > {now})")
        seen.add(item.item_id)
        queues[item.tenant].append(item)
    for queue in queues.values():
        # Reverse FIFO order so the head of the queue can be popped cheaply.
        queue.sort(key=lambda item: (item.enqueued_at, item.item_id), reverse=True)
    return queues


def _initial_inflight(inflight: Mapping[str, int] | None, tenants: Mapping[str, TenantConfig]) -> dict[str, int]:
    counts = dict.fromkeys(tenants, 0)
    if inflight is None:
        return counts
    if not isinstance(inflight, Mapping):
        raise FairShareError("inflight must be a mapping of tenant name to count")
    for name, count in inflight.items():
        if name not in tenants:
            raise FairShareError(f"inflight references unknown tenant {name!r}")
        counts[name] = _require_int(count, f"inflight count of tenant {name!r}", 0)
    return counts


def plan_dispatch(
    tenants: Iterable[TenantConfig],
    items: Iterable[WorkItem],
    *,
    capacity: int,
    now: int,
    starvation_after: int,
    inflight: Mapping[str, int] | None = None,
) -> tuple[Dispatch, ...]:
    """Return up to ``capacity`` dispatches in order; see the module docstring."""
    _require_int(capacity, "capacity", 0)
    _require_int(now, "now", 0)
    _require_int(starvation_after, "starvation_after", 1)
    by_name = _index_tenants(tenants)
    queues = _build_queues(items, by_name, now)
    running = _initial_inflight(inflight, by_name)

    plan: list[Dispatch] = []
    while len(plan) < capacity:
        eligible = [
            name for name in sorted(by_name) if queues[name] and running[name] < by_name[name].max_inflight
        ]
        if not eligible:
            break
        starving = [name for name in eligible if now - queues[name][-1].enqueued_at >= starvation_after]
        if starving:
            chosen = min(starving, key=lambda name: (queues[name][-1].enqueued_at, name))
            reason = REASON_STARVATION
        else:
            chosen = min(
                eligible,
                key=lambda name: (Fraction(running[name], by_name[name].weight), -by_name[name].weight, name),
            )
            reason = REASON_FAIR_SHARE
        item = queues[chosen].pop()
        running[chosen] += 1
        plan.append(Dispatch(item.item_id, chosen, reason))
    return tuple(plan)
