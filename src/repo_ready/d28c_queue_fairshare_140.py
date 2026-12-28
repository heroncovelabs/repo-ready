"""Weighted fair-share scheduling for multi-tenant work queues (variant d28c-140).

Each :class:`Tenant` has an integer ``weight`` and a ``max_inflight`` cap.
:func:`schedule` fills up to ``capacity`` dispatch slots from per-tenant FIFO
queues of :class:`WorkItem` objects:

* A tenant is *eligible* while it has queued work and fewer than
  ``max_inflight`` items in flight (already running plus dispatched now).
* Normally the eligible tenant with the lowest share ``inflight / weight`` is
  served, so in-flight work converges to the weight ratio.
* Starvation prevention: every slot an eligible tenant is passed over raises
  its wait count.  Once it reaches ``max_wait`` the tenant is served first
  (``boosted=True``) regardless of share, and its wait count resets.

Ties are always broken by tenant name and queue order by ``(seq, item_id)``,
so the output is fully deterministic.  Shares are compared as exact
fractions.  Invalid input raises :class:`FairShareError`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

DEFAULT_MAX_WAIT = 8

_ITEM_FIELDS = frozenset({"item_id", "tenant", "seq"})


class FairShareError(ValueError):
    """Raised for malformed tenants, work items or scheduling parameters."""


def _require_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise FairShareError(f"{field} must be a non-empty string without surrounding whitespace")
    return value


def _require_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FairShareError(f"{field} must be an integer")
    if value < minimum:
        raise FairShareError(f"{field} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class Tenant:
    """A queue owner with a fair-share ``weight`` and an in-flight cap."""

    name: str
    weight: int = 1
    max_inflight: int = 1

    def __post_init__(self) -> None:
        _require_name(self.name, "tenant name")
        _require_int(self.weight, f"weight of tenant {self.name!r}", 1)
        _require_int(self.max_inflight, f"max_inflight of tenant {self.name!r}", 1)


@dataclass(frozen=True)
class WorkItem:
    """A queued unit of work; lower ``seq`` values were enqueued earlier."""

    item_id: str
    tenant: str
    seq: int = 0

    def __post_init__(self) -> None:
        _require_name(self.item_id, "item_id")
        _require_name(self.tenant, f"tenant of item {self.item_id!r}")
        _require_int(self.seq, f"seq of item {self.item_id!r}", 0)


@dataclass(frozen=True)
class Dispatch:
    """One scheduled item; ``slot`` is its 0-based dispatch position."""

    slot: int
    item_id: str
    tenant: str
    boosted: bool


@dataclass(frozen=True)
class Schedule:
    """Result of :func:`schedule`.

    ``pending`` lists undispatched item ids grouped by tenant name, each in
    queue order.  ``inflight`` holds ``(tenant, count)`` pairs sorted by name.
    """

    dispatched: tuple[Dispatch, ...]
    pending: tuple[str, ...]
    inflight: tuple[tuple[str, int], ...]


def parse_work_items(records: Iterable[Mapping[str, Any]]) -> tuple[WorkItem, ...]:
    """Build :class:`WorkItem` objects from mappings such as decoded JSON.

    Each record needs ``item_id`` and ``tenant`` and may set ``seq``; any
    other key, a non-mapping record or an invalid value raises
    :class:`FairShareError` naming the record index.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise FairShareError("records must be an iterable of mappings")
    items = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise FairShareError(f"record {index} must be a mapping")
        unknown = sorted(str(key) for key in record.keys() - _ITEM_FIELDS)
        if unknown:
            raise FairShareError(f"record {index} has unknown field(s): {', '.join(unknown)}")
        missing = sorted({"item_id", "tenant"} - record.keys())
        if missing:
            raise FairShareError(f"record {index} is missing field(s): {', '.join(missing)}")
        try:
            items.append(WorkItem(record["item_id"], record["tenant"], record.get("seq", 0)))
        except FairShareError as exc:
            raise FairShareError(f"record {index}: {exc}") from None
    return tuple(items)


def _index_tenants(tenants: Iterable[Tenant]) -> dict[str, Tenant]:
    by_name: dict[str, Tenant] = {}
    for tenant in tenants:
        if not isinstance(tenant, Tenant):
            raise FairShareError("tenants must contain only Tenant instances")
        if tenant.name in by_name:
            raise FairShareError(f"duplicate tenant {tenant.name!r}")
        by_name[tenant.name] = tenant
    return by_name


def _build_queues(items: Iterable[WorkItem], tenants: Mapping[str, Tenant]) -> dict[str, list[WorkItem]]:
    queues: dict[str, list[WorkItem]] = {name: [] for name in tenants}
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, WorkItem):
            raise FairShareError("items must contain only WorkItem instances")
        if item.item_id in seen:
            raise FairShareError(f"duplicate item_id {item.item_id!r}")
        if item.tenant not in queues:
            raise FairShareError(f"item {item.item_id!r} references unknown tenant {item.tenant!r}")
        seen.add(item.item_id)
        queues[item.tenant].append(item)
    for queue in queues.values():
        queue.sort(key=lambda item: (item.seq, item.item_id))
    return queues


def _initial_inflight(inflight: Mapping[str, int] | None, tenants: Mapping[str, Tenant]) -> dict[str, int]:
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


def schedule(
    tenants: Iterable[Tenant],
    items: Iterable[WorkItem],
    capacity: int,
    *,
    inflight: Mapping[str, int] | None = None,
    max_wait: int = DEFAULT_MAX_WAIT,
) -> Schedule:
    """Dispatch up to ``capacity`` items fairly across tenants.

    ``inflight`` gives items already running per tenant (default 0); they
    count toward both the share and the ``max_inflight`` cap, which may
    already be exceeded and simply blocks that tenant.  ``max_wait`` is the
    number of slots an eligible tenant may be passed over before it is
    boosted.
    """
    capacity = _require_int(capacity, "capacity", 0)
    max_wait = _require_int(max_wait, "max_wait", 1)
    by_name = _index_tenants(tenants)
    queues = _build_queues(items, by_name)
    counts = _initial_inflight(inflight, by_name)
    waits = dict.fromkeys(by_name, 0)
    heads = dict.fromkeys(by_name, 0)

    dispatched: list[Dispatch] = []
    while len(dispatched) < capacity:
        eligible = sorted(
            name
            for name, tenant in by_name.items()
            if heads[name] < len(queues[name]) and counts[name] < tenant.max_inflight
        )
        if not eligible:
            break
        starved = [name for name in eligible if waits[name] >= max_wait]
        if starved:
            chosen = min(starved, key=lambda name: (-waits[name], name))
        else:
            chosen = min(eligible, key=lambda name: (Fraction(counts[name], by_name[name].weight), name))
        item = queues[chosen][heads[chosen]]
        dispatched.append(Dispatch(len(dispatched), item.item_id, chosen, bool(starved)))
        heads[chosen] += 1
        counts[chosen] += 1
        for name in eligible:
            waits[name] = 0 if name == chosen else waits[name] + 1

    pending = tuple(item.item_id for name in sorted(queues) for item in queues[name][heads[name] :])
    return Schedule(tuple(dispatched), pending, tuple(sorted(counts.items())))
