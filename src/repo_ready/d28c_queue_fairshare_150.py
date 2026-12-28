"""Weighted fair-share dispatch planning for multi-tenant work queues (d28c-150).

:func:`plan_dispatch` decides which pending :class:`WorkItem` objects to start
when ``capacity`` worker slots are free.  Each :class:`Tenant` has a positive
``weight`` and a ``max_inflight`` cap; items already running are given via the
``inflight`` mapping.

Planning happens in two deterministic phases:

1. **Starvation prevention.**  Items that have waited at least
   ``starvation_age`` (``now - enqueued_at``) are dispatched first, oldest
   first, as long as their tenant is below its cap.
2. **Weighted fair share.**  Remaining slots go one at a time to the eligible
   tenant with the smallest ``(inflight + 1) / weight`` ratio, so running work
   converges to the tenants' weight proportions.  Ties break by tenant name.

Within a tenant, items always start in FIFO order of ``(enqueued_at,
item_id)``.  Malformed input raises :class:`FairShareError`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

DispatchReason = Literal["starved", "fair"]


class FairShareError(ValueError):
    """Raised for malformed tenants, work items or scheduling parameters."""


def _require_name(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise FairShareError(f"{field} must be a non-empty string")


def _require_int(value: object, field: str, minimum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FairShareError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise FairShareError(f"{field} must be >= {minimum}")


@dataclass(frozen=True)
class Tenant:
    """A queue owner with a fair-share ``weight`` and an inflight cap.

    ``max_inflight`` may be ``0`` to pause the tenant.
    """

    name: str
    weight: int = 1
    max_inflight: int = 1

    def __post_init__(self) -> None:
        _require_name(self.name, "tenant name")
        _require_int(self.weight, "weight", minimum=1)
        _require_int(self.max_inflight, "max_inflight", minimum=0)


@dataclass(frozen=True)
class WorkItem:
    """A pending unit of work owned by ``tenant``."""

    tenant: str
    item_id: str
    enqueued_at: int

    def __post_init__(self) -> None:
        _require_name(self.tenant, "tenant")
        _require_name(self.item_id, "item_id")
        _require_int(self.enqueued_at, "enqueued_at", minimum=0)

    def sort_key(self) -> tuple[int, str, str]:
        return (self.enqueued_at, self.tenant, self.item_id)


@dataclass(frozen=True)
class Dispatch:
    """A work item chosen to start, and why it was chosen."""

    item: WorkItem
    reason: DispatchReason


@dataclass(frozen=True)
class DispatchPlan:
    """Result of :func:`plan_dispatch`.

    ``dispatched`` is in dispatch order; ``waiting`` holds the items left
    queued, sorted by ``(enqueued_at, tenant, item_id)``.
    """

    dispatched: tuple[Dispatch, ...]
    waiting: tuple[WorkItem, ...]

    @property
    def dispatched_ids(self) -> tuple[str, ...]:
        return tuple(dispatch.item.item_id for dispatch in self.dispatched)


def work_items_from_records(records: Iterable[Mapping[str, object]]) -> tuple[WorkItem, ...]:
    """Build work items from mappings with ``tenant``, ``item_id``, ``enqueued_at``."""
    items = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise FairShareError(f"record {index} must be a mapping")
        missing = [key for key in ("tenant", "item_id", "enqueued_at") if key not in record]
        if missing:
            raise FairShareError(f"record {index} is missing {', '.join(missing)}")
        try:
            items.append(
                WorkItem(record["tenant"], record["item_id"], record["enqueued_at"])  # type: ignore[arg-type]
            )
        except FairShareError as exc:
            raise FairShareError(f"record {index}: {exc}") from None
    return tuple(items)


def _index_tenants(tenants: Iterable[Tenant]) -> dict[str, Tenant]:
    by_name: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise FairShareError("tenants must be Tenant instances")
        if tenant.name in by_name:
            raise FairShareError(f"duplicate tenant {tenant.name!r}")
        by_name[tenant.name] = tenant
    return by_name


def _validate_items(items: Iterable[WorkItem], tenants: Mapping[str, Tenant], now: int) -> list[WorkItem]:
    validated: list[WorkItem] = []
    seen_ids: set[str] = set()
    for item in items:
        if not isinstance(item, WorkItem):
            raise FairShareError("items must be WorkItem instances")
        if item.tenant not in tenants:
            raise FairShareError(f"item {item.item_id!r} references unknown tenant {item.tenant!r}")
        if item.item_id in seen_ids:
            raise FairShareError(f"duplicate item_id {item.item_id!r}")
        if item.enqueued_at > now:
            raise FairShareError(f"item {item.item_id!r} is enqueued after now")
        seen_ids.add(item.item_id)
        validated.append(item)
    return validated


def _validate_inflight(inflight: Mapping[str, int], tenants: Mapping[str, Tenant]) -> dict[str, int]:
    counts = dict.fromkeys(tenants, 0)
    for name, count in inflight.items():
        if name not in tenants:
            raise FairShareError(f"inflight references unknown tenant {name!r}")
        _require_int(count, f"inflight[{name!r}]", minimum=0)
        counts[name] = count
    return counts


def plan_dispatch(
    tenants: Iterable[Tenant],
    items: Iterable[WorkItem],
    *,
    capacity: int,
    now: int,
    starvation_age: int,
    inflight: Mapping[str, int] | None = None,
) -> DispatchPlan:
    """Choose up to ``capacity`` items to start at time ``now``.

    ``inflight`` counts items already running per tenant (missing tenants
    count as zero).  A count above a tenant's ``max_inflight`` is accepted and
    simply makes the tenant ineligible.  The input order of ``tenants`` and
    ``items`` never affects the result.
    """
    _require_int(capacity, "capacity", minimum=0)
    _require_int(now, "now", minimum=0)
    _require_int(starvation_age, "starvation_age", minimum=1)
    by_name = _index_tenants(tenants)
    pending_items = _validate_items(items, by_name, now)
    running = _validate_inflight(inflight or {}, by_name)

    queues: dict[str, deque[WorkItem]] = {name: deque() for name in sorted(by_name)}
    for item in sorted(pending_items, key=WorkItem.sort_key):
        queues[item.tenant].append(item)

    dispatched: list[Dispatch] = []

    def has_room(name: str) -> bool:
        return running[name] < by_name[name].max_inflight

    def start(name: str, reason: DispatchReason) -> None:
        dispatched.append(Dispatch(queues[name].popleft(), reason))
        running[name] += 1

    starved = [item for item in pending_items if now - item.enqueued_at >= starvation_age]
    for item in sorted(starved, key=WorkItem.sort_key):
        if len(dispatched) == capacity:
            break
        # Starved items are the oldest in their tenant's FIFO queue, and once a
        # tenant hits its cap all its later items are skipped, so ``item`` is
        # always at the head of its queue here.
        if has_room(item.tenant):
            start(item.tenant, "starved")

    while len(dispatched) < capacity:
        eligible = [name for name, queue in queues.items() if queue and has_room(name)]
        if not eligible:
            break
        chosen = min(eligible, key=lambda name: (Fraction(running[name] + 1, by_name[name].weight), name))
        start(chosen, "fair")

    waiting = sorted((item for queue in queues.values() for item in queue), key=WorkItem.sort_key)
    return DispatchPlan(tuple(dispatched), tuple(waiting))
