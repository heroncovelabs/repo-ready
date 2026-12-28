"""Weighted fair-share scheduling for multi-tenant work queues (variant d28c-250).

``schedule_fair_share`` fills up to ``slots`` dispatch slots from per-tenant
queues:

- each tenant's queue is served oldest first, ordered by ``enqueued_at`` and
  then ``item_id``;
- a tenant never holds more than ``max_inflight`` items, counting the items it
  already has running;
- the next slot goes to the eligible tenant with the lowest weighted load,
  ``(inflight + dispatched + 1) / weight``, ties broken by tenant name;
- starvation prevention: when ``starvation_age`` is set, an eligible tenant
  whose oldest queued item has waited at least that long is served first,
  oldest item first, regardless of weights.

All arithmetic is exact (``fractions.Fraction``) and every tie is broken by
name, so the same inputs always produce an identical ``SchedulePlan``.
Malformed records and inconsistent inputs raise ``FairShareError``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

REASON_FAIR_SHARE = "fair_share"
REASON_STARVATION = "starvation"


class FairShareError(ValueError):
    """Raised when scheduler inputs are malformed or inconsistent."""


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
    """A tenant's share weight, inflight cap, and currently running item count."""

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
            raise FairShareError(f"tenant {self.name!r} inflight exceeds max_inflight")


@dataclass(frozen=True)
class WorkItem:
    """One queued unit of work owned by a tenant."""

    item_id: str
    tenant: str
    enqueued_at: int

    def __post_init__(self) -> None:
        _require_name(self.item_id, "item_id")
        _require_name(self.tenant, "item tenant")
        _require_int(self.enqueued_at, "enqueued_at", 0)


@dataclass(frozen=True)
class Dispatch:
    """One item chosen for a slot and why (``fair_share`` or ``starvation``)."""

    item_id: str
    tenant: str
    reason: str


@dataclass(frozen=True)
class SchedulePlan:
    """Dispatches in slot order, plus the ids left queued in queue order."""

    dispatched: tuple[Dispatch, ...]
    deferred: tuple[str, ...]


def _sort_key(item: WorkItem) -> tuple[int, str]:
    return (item.enqueued_at, item.item_id)


def _validate(
    tenants: Sequence[Tenant], items: Sequence[WorkItem], now: int
) -> dict[str, Tenant]:
    by_name: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise FairShareError("tenants must contain only Tenant records")
        if tenant.name in by_name:
            raise FairShareError(f"duplicate tenant {tenant.name!r}")
        by_name[tenant.name] = tenant
    seen_ids: set[str] = set()
    for item in items:
        if not isinstance(item, WorkItem):
            raise FairShareError("items must contain only WorkItem records")
        if item.item_id in seen_ids:
            raise FairShareError(f"duplicate item_id {item.item_id!r}")
        if item.tenant not in by_name:
            raise FairShareError(f"item {item.item_id!r} references unknown tenant")
        if item.enqueued_at > now:
            raise FairShareError(f"item {item.item_id!r} is enqueued after now")
        seen_ids.add(item.item_id)
    return by_name


def schedule_fair_share(
    tenants: Sequence[Tenant],
    items: Sequence[WorkItem],
    *,
    slots: int,
    now: int,
    starvation_age: int | None = None,
) -> SchedulePlan:
    """Choose up to ``slots`` items to dispatch; see the module docstring."""
    _require_int(slots, "slots", 0)
    _require_int(now, "now", 0)
    if starvation_age is not None:
        _require_int(starvation_age, "starvation_age", 1)
    by_name = _validate(tenants, items, now)

    queues: dict[str, list[WorkItem]] = {name: [] for name in sorted(by_name)}
    for item in sorted(items, key=_sort_key):
        queues[item.tenant].append(item)
    load = {name: tenant.inflight for name, tenant in by_name.items()}
    heads = {name: 0 for name in queues}

    dispatched: list[Dispatch] = []
    while len(dispatched) < slots:
        eligible = [
            name
            for name, queue in queues.items()
            if heads[name] < len(queue) and load[name] < by_name[name].max_inflight
        ]
        if not eligible:
            break
        starving = []
        if starvation_age is not None:
            starving = [
                name
                for name in eligible
                if now - queues[name][heads[name]].enqueued_at >= starvation_age
            ]
        if starving:
            chosen = min(starving, key=lambda n: (_sort_key(queues[n][heads[n]]), n))
            reason = REASON_STARVATION
        else:
            chosen = min(
                eligible, key=lambda n: (Fraction(load[n] + 1, by_name[n].weight), n)
            )
            reason = REASON_FAIR_SHARE
        item = queues[chosen][heads[chosen]]
        dispatched.append(Dispatch(item.item_id, chosen, reason))
        heads[chosen] += 1
        load[chosen] += 1

    deferred = sorted(
        (item for name, queue in queues.items() for item in queue[heads[name] :]),
        key=_sort_key,
    )
    return SchedulePlan(tuple(dispatched), tuple(item.item_id for item in deferred))
