"""Weighted fair-share scheduling for multi-tenant work queues (variant d28c-090).

Each :class:`Tenant` has an integer ``weight`` and a ``max_inflight`` cap.
:func:`schedule_fair_share` fills up to ``slots`` dispatch slots from the
pending :class:`WorkItem` queue one item at a time:

1. Only tenants with pending work and fewer than ``max_inflight`` running
   items are eligible.
2. Starvation prevention: if any eligible tenant's oldest pending item has
   waited at least ``starvation_age`` ticks, the oldest such item is
   dispatched first (reason ``"starvation"``).
3. Otherwise the eligible tenant with the lowest ``running / weight`` share is
   served (reason ``"fair_share"``); ties go to the higher weight, then the
   lower ``tenant_id``.

Within a tenant, items are served FIFO by ``(enqueued_at, item_id)``.  Shares
are compared exactly with :class:`fractions.Fraction`, so the result is fully
deterministic for a given input regardless of input ordering.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

DispatchReason = Literal["fair_share", "starvation"]

_RECORD_KEYS = frozenset({"item_id", "tenant_id", "enqueued_at"})


class FairShareError(ValueError):
    """Raised for malformed tenants, work items, records or parameters."""


def _require_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FairShareError(f"{name} must be an integer")
    if value < minimum:
        raise FairShareError(f"{name} must be >= {minimum}")


def _require_id(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise FairShareError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class Tenant:
    """A queue owner with a relative ``weight`` and an inflight cap."""

    tenant_id: str
    weight: int = 1
    max_inflight: int = 1

    def __post_init__(self) -> None:
        _require_id("tenant_id", self.tenant_id)
        _require_int("weight", self.weight, 1)
        _require_int("max_inflight", self.max_inflight, 1)


@dataclass(frozen=True)
class WorkItem:
    """A pending unit of work enqueued by ``tenant_id`` at tick ``enqueued_at``."""

    item_id: str
    tenant_id: str
    enqueued_at: int = 0

    def __post_init__(self) -> None:
        _require_id("item_id", self.item_id)
        _require_id("tenant_id", self.tenant_id)
        _require_int("enqueued_at", self.enqueued_at, 0)


@dataclass(frozen=True)
class Dispatch:
    """One scheduling decision."""

    item_id: str
    tenant_id: str
    reason: DispatchReason


@dataclass(frozen=True)
class Schedule:
    """Result of :func:`schedule_fair_share`.

    ``dispatched`` is in dispatch order, ``remaining`` lists the item ids left
    queued (ordered by ``(enqueued_at, item_id)``) and ``inflight`` holds the
    running count per tenant after dispatch, sorted by tenant id.
    """

    dispatched: tuple[Dispatch, ...]
    remaining: tuple[str, ...]
    inflight: tuple[tuple[str, int], ...]


def parse_work_items(records: Iterable[Mapping[str, object]]) -> tuple[WorkItem, ...]:
    """Build work items from mapping records with exactly the WorkItem fields."""
    items = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise FairShareError(f"record {index} must be a mapping")
        keys = set(record)
        missing = sorted(_RECORD_KEYS - keys)
        if missing:
            raise FairShareError(f"record {index} is missing {', '.join(missing)}")
        unknown = sorted(str(key) for key in keys - _RECORD_KEYS)
        if unknown:
            raise FairShareError(f"record {index} has unknown field(s) {', '.join(unknown)}")
        try:
            items.append(WorkItem(**record))  # type: ignore[arg-type]
        except FairShareError as exc:
            raise FairShareError(f"record {index}: {exc}") from None
    return tuple(items)


def _index_tenants(tenants: Iterable[Tenant]) -> dict[str, Tenant]:
    by_id: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise FairShareError("tenants must contain only Tenant instances")
        if tenant.tenant_id in by_id:
            raise FairShareError(f"duplicate tenant_id {tenant.tenant_id!r}")
        by_id[tenant.tenant_id] = tenant
    return by_id


def _build_queues(
    items: Iterable[WorkItem], tenants: Mapping[str, Tenant], now: int
) -> dict[str, list[WorkItem]]:
    queues: dict[str, list[WorkItem]] = {tenant_id: [] for tenant_id in tenants}
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, WorkItem):
            raise FairShareError("items must contain only WorkItem instances")
        if item.item_id in seen:
            raise FairShareError(f"duplicate item_id {item.item_id!r}")
        if item.tenant_id not in tenants:
            raise FairShareError(f"item {item.item_id!r} has unknown tenant {item.tenant_id!r}")
        if item.enqueued_at > now:
            raise FairShareError(f"item {item.item_id!r} is enqueued after now")
        seen.add(item.item_id)
        queues[item.tenant_id].append(item)
    for queue in queues.values():
        # Reversed FIFO order so the next item is popped from the end.
        queue.sort(key=lambda item: (item.enqueued_at, item.item_id), reverse=True)
    return queues


def _initial_running(
    inflight: Mapping[str, int] | None, tenants: Mapping[str, Tenant]
) -> dict[str, int]:
    running = {tenant_id: 0 for tenant_id in tenants}
    if inflight is None:
        return running
    if not isinstance(inflight, Mapping):
        raise FairShareError("inflight must be a mapping of tenant_id to count")
    for tenant_id, count in inflight.items():
        if tenant_id not in tenants:
            raise FairShareError(f"inflight has unknown tenant {tenant_id!r}")
        _require_int(f"inflight[{tenant_id!r}]", count, 0)
        if count > tenants[tenant_id].max_inflight:
            raise FairShareError(f"inflight[{tenant_id!r}] exceeds max_inflight")
        running[tenant_id] = count
    return running


def schedule_fair_share(
    tenants: Iterable[Tenant],
    items: Iterable[WorkItem],
    *,
    slots: int,
    now: int,
    starvation_age: int,
    inflight: Mapping[str, int] | None = None,
) -> Schedule:
    """Dispatch up to ``slots`` items by weighted fair share; see module docs.

    ``inflight`` gives the number of items each tenant already has running
    (missing tenants count as zero).  Raises :class:`FairShareError` on any
    invalid input.
    """
    _require_int("slots", slots, 0)
    _require_int("now", now, 0)
    _require_int("starvation_age", starvation_age, 1)
    by_id = _index_tenants(tenants)
    queues = _build_queues(items, by_id, now)
    running = _initial_running(inflight, by_id)

    dispatched: list[Dispatch] = []
    while len(dispatched) < slots:
        eligible = [
            tenant
            for tenant in by_id.values()
            if queues[tenant.tenant_id] and running[tenant.tenant_id] < tenant.max_inflight
        ]
        if not eligible:
            break
        starving = [
            tenant
            for tenant in eligible
            if now - queues[tenant.tenant_id][-1].enqueued_at >= starvation_age
        ]
        reason: DispatchReason
        if starving:
            reason = "starvation"
            chosen = min(
                starving,
                key=lambda t: (queues[t.tenant_id][-1].enqueued_at, t.tenant_id),
            )
        else:
            reason = "fair_share"
            chosen = min(
                eligible,
                key=lambda t: (Fraction(running[t.tenant_id], t.weight), -t.weight, t.tenant_id),
            )
        item = queues[chosen.tenant_id].pop()
        running[chosen.tenant_id] += 1
        dispatched.append(Dispatch(item.item_id, item.tenant_id, reason))

    remaining = sorted(
        (item for queue in queues.values() for item in queue),
        key=lambda item: (item.enqueued_at, item.item_id),
    )
    return Schedule(
        dispatched=tuple(dispatched),
        remaining=tuple(item.item_id for item in remaining),
        inflight=tuple(sorted(running.items())),
    )
