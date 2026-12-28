"""Weighted fair-share scheduling for multi-tenant work queues (variant d28c-180).

Each tenant has a :class:`TenantPolicy` with a positive ``weight``, a hard
``max_inflight`` cap and the number of items it already has ``inflight``.
:func:`schedule` fills up to ``capacity`` free worker slots from the pending
:class:`WorkItem` queue and returns a :class:`SchedulePlan`.

Selection rules, applied one slot at a time:

* A tenant is eligible while it has pending items and its inflight count
  (existing plus dispatched in this plan) is below ``max_inflight``.
* If ``starvation_age`` is set and any eligible tenant's oldest item has waited
  at least that long (``now - enqueued_at``), the oldest such item wins, so
  low-weight tenants are never starved indefinitely.  Caps still apply.
* Otherwise the eligible tenant with the lowest ``inflight / weight`` share
  wins, ties broken by tenant name.

Within a tenant items are served FIFO by ``(enqueued_at, item_id)``.  The
result depends only on the inputs, never on their iteration order.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

_ITEM_KEYS = frozenset({"item_id", "tenant", "enqueued_at"})


class QueueFairshareError(ValueError):
    """Raised for malformed policies, work items or scheduling parameters."""


def _require_name(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise QueueFairshareError(f"{field} must be a non-empty string without surrounding whitespace")


def _require_int(value: object, field: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueFairshareError(f"{field} must be an integer")
    if value < minimum:
        raise QueueFairshareError(f"{field} must be >= {minimum}, got {value}")


@dataclass(frozen=True)
class TenantPolicy:
    """Share weight, inflight cap and current inflight count of one tenant."""

    tenant: str
    weight: int
    max_inflight: int
    inflight: int = 0

    def __post_init__(self) -> None:
        _require_name(self.tenant, "tenant")
        _require_int(self.weight, "weight", 1)
        _require_int(self.max_inflight, "max_inflight", 1)
        _require_int(self.inflight, "inflight", 0)
        if self.inflight > self.max_inflight:
            raise QueueFairshareError(
                f"tenant {self.tenant!r} inflight {self.inflight} exceeds max_inflight {self.max_inflight}"
            )


@dataclass(frozen=True)
class WorkItem:
    """A pending unit of work owned by ``tenant``, enqueued at ``enqueued_at``."""

    item_id: str
    tenant: str
    enqueued_at: int

    def __post_init__(self) -> None:
        _require_name(self.item_id, "item_id")
        _require_name(self.tenant, "tenant")
        _require_int(self.enqueued_at, "enqueued_at", 0)

    @property
    def sort_key(self) -> tuple[int, str]:
        return (self.enqueued_at, self.item_id)


@dataclass(frozen=True)
class Dispatch:
    """One item assigned to a worker slot; ``starved`` marks a starvation override."""

    slot: int
    item: WorkItem
    starved: bool


@dataclass(frozen=True)
class SchedulePlan:
    """Items dispatched in slot order and items left waiting in queue order."""

    dispatched: tuple[Dispatch, ...]
    waiting: tuple[WorkItem, ...]

    def inflight_by_tenant(self, policies: Iterable[TenantPolicy]) -> dict[str, int]:
        """Return each tenant's inflight count after applying this plan, sorted by tenant."""
        counts = {policy.tenant: policy.inflight for policy in policies}
        for dispatch in self.dispatched:
            counts[dispatch.item.tenant] = counts.get(dispatch.item.tenant, 0) + 1
        return dict(sorted(counts.items()))


def parse_work_item(record: Mapping[str, object]) -> WorkItem:
    """Build a :class:`WorkItem` from a mapping with exactly the item fields."""
    if not isinstance(record, Mapping):
        raise QueueFairshareError(f"work item record must be a mapping, got {type(record).__name__}")
    keys = set(record)
    missing = sorted(_ITEM_KEYS - keys)
    unknown = sorted(str(key) for key in keys - _ITEM_KEYS)
    if missing or unknown:
        raise QueueFairshareError(f"work item record has missing keys {missing} and unknown keys {unknown}")
    return WorkItem(
        item_id=record["item_id"],  # type: ignore[arg-type]
        tenant=record["tenant"],  # type: ignore[arg-type]
        enqueued_at=record["enqueued_at"],  # type: ignore[arg-type]
    )


def schedule(
    policies: Iterable[TenantPolicy],
    items: Iterable[WorkItem],
    *,
    capacity: int,
    now: int,
    starvation_age: int | None = None,
) -> SchedulePlan:
    """Assign up to ``capacity`` pending ``items`` to free slots by weighted fair share."""
    _require_int(capacity, "capacity", 0)
    _require_int(now, "now", 0)
    if starvation_age is not None:
        _require_int(starvation_age, "starvation_age", 1)

    by_tenant: dict[str, TenantPolicy] = {}
    for policy in policies:
        if not isinstance(policy, TenantPolicy):
            raise QueueFairshareError(f"policies must be TenantPolicy instances, got {type(policy).__name__}")
        if policy.tenant in by_tenant:
            raise QueueFairshareError(f"duplicate tenant {policy.tenant!r}")
        by_tenant[policy.tenant] = policy

    pending: list[WorkItem] = []
    seen_ids: set[str] = set()
    for item in items:
        if not isinstance(item, WorkItem):
            raise QueueFairshareError(f"items must be WorkItem instances, got {type(item).__name__}")
        if item.item_id in seen_ids:
            raise QueueFairshareError(f"duplicate item_id {item.item_id!r}")
        if item.tenant not in by_tenant:
            raise QueueFairshareError(f"item {item.item_id!r} references unknown tenant {item.tenant!r}")
        if item.enqueued_at > now:
            raise QueueFairshareError(f"item {item.item_id!r} enqueued_at {item.enqueued_at} is after now {now}")
        seen_ids.add(item.item_id)
        pending.append(item)
    pending.sort(key=lambda item: item.sort_key)

    queues: dict[str, deque[WorkItem]] = {tenant: deque() for tenant in sorted(by_tenant)}
    for item in pending:
        queues[item.tenant].append(item)
    inflight = {tenant: policy.inflight for tenant, policy in by_tenant.items()}

    dispatched: list[Dispatch] = []
    while len(dispatched) < capacity:
        eligible = [
            tenant for tenant, queue in queues.items() if queue and inflight[tenant] < by_tenant[tenant].max_inflight
        ]
        if not eligible:
            break
        starving = []
        if starvation_age is not None:
            starving = [tenant for tenant in eligible if now - queues[tenant][0].enqueued_at >= starvation_age]
        if starving:
            chosen = min(starving, key=lambda tenant: queues[tenant][0].sort_key)
        else:
            chosen = min(eligible, key=lambda tenant: (Fraction(inflight[tenant], by_tenant[tenant].weight), tenant))
        item = queues[chosen].popleft()
        inflight[chosen] += 1
        dispatched.append(Dispatch(slot=len(dispatched), item=item, starved=bool(starving)))

    waiting = sorted((item for queue in queues.values() for item in queue), key=lambda item: item.sort_key)
    return SchedulePlan(dispatched=tuple(dispatched), waiting=tuple(waiting))
