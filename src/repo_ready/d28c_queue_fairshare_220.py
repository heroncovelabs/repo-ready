"""Weighted fair-share scheduling of multi-tenant work queues (variant d28c-220).

Stdlib only. Given tenants (weight, inflight cap), pending items and current
inflight counts, ``schedule`` picks which items to start, deterministically.
Items waiting at least ``starvation_after`` are started first (oldest first),
still honouring caps and capacity; remaining slots go to the tenant with the
lowest (inflight + 1) / weight, ties broken by tenant name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

__all__ = [
    "FairshareError",
    "TenantSpec",
    "WorkItem",
    "Assignment",
    "parse_tenants",
    "parse_items",
    "schedule",
]


class FairshareError(ValueError):
    """Raised for any invalid input."""


@dataclass(frozen=True)
class TenantSpec:
    name: str
    weight: int
    max_inflight: int


@dataclass(frozen=True)
class WorkItem:
    item_id: str
    tenant: str
    enqueued_at: int


@dataclass(frozen=True)
class Assignment:
    item_id: str
    tenant: str
    reason: str  # "starvation" or "fairshare"


def _int(value: Any, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FairshareError(f"{label} must be an integer")
    if value < minimum:
        raise FairshareError(f"{label} must be >= {minimum}")
    return value


def _name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise FairshareError(f"{label} must be a non-empty string without surrounding whitespace")
    return value


def _record(rec: Any, label: str, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(rec, Mapping):
        raise FairshareError(f"{label} must be a mapping")
    unknown = sorted(str(k) for k in rec if k not in keys)
    if unknown:
        raise FairshareError(f"{label} has unknown keys: {', '.join(unknown)}")
    missing = sorted(keys - set(rec))
    if missing:
        raise FairshareError(f"{label} is missing keys: {', '.join(missing)}")
    return rec


def _validate_tenant(t: Any) -> TenantSpec:
    if not isinstance(t, TenantSpec):
        raise FairshareError("tenant must be a TenantSpec")
    _name(t.name, "tenant name")
    _int(t.weight, "weight", 1)
    _int(t.max_inflight, "max_inflight", 0)
    return t


def _validate_item(i: Any) -> WorkItem:
    if not isinstance(i, WorkItem):
        raise FairshareError("item must be a WorkItem")
    _name(i.item_id, "item_id")
    _name(i.tenant, "item tenant")
    _int(i.enqueued_at, "enqueued_at", 0)
    return i


def parse_tenants(records: Sequence[Mapping[str, Any]]) -> list[TenantSpec]:
    """Build TenantSpecs from mappings with keys name, weight, max_inflight."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise FairshareError("tenant records must be a sequence")
    keys = frozenset({"name", "weight", "max_inflight"})
    out = []
    for n, rec in enumerate(records):
        r = _record(rec, f"tenant record {n}", keys)
        out.append(_validate_tenant(TenantSpec(r["name"], r["weight"], r["max_inflight"])))
    return out


def parse_items(records: Sequence[Mapping[str, Any]]) -> list[WorkItem]:
    """Build WorkItems from mappings with keys item_id, tenant, enqueued_at."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise FairshareError("item records must be a sequence")
    keys = frozenset({"item_id", "tenant", "enqueued_at"})
    out = []
    for n, rec in enumerate(records):
        r = _record(rec, f"item record {n}", keys)
        out.append(_validate_item(WorkItem(r["item_id"], r["tenant"], r["enqueued_at"])))
    return out


def schedule(
    tenants: Sequence[TenantSpec],
    items: Sequence[WorkItem],
    *,
    capacity: int,
    now: int,
    inflight: Mapping[str, int] | None = None,
    starvation_after: int | None = None,
) -> list[Assignment]:
    """Return the ordered assignments to start now.

    capacity: free global slots (>= 0). now: current time (>= 0).
    inflight: running count per known tenant (default 0).
    starvation_after: wait age (>= 1) at which an item is promoted; None disables.
    """
    _int(capacity, "capacity", 0)
    _int(now, "now", 0)
    if starvation_after is not None:
        _int(starvation_after, "starvation_after", 1)
    if isinstance(tenants, (str, bytes)) or not isinstance(tenants, Sequence):
        raise FairshareError("tenants must be a sequence")
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise FairshareError("items must be a sequence")

    specs: dict[str, TenantSpec] = {}
    for t in tenants:
        _validate_tenant(t)
        if t.name in specs:
            raise FairshareError(f"duplicate tenant: {t.name}")
        specs[t.name] = t

    running: dict[str, int] = {name: 0 for name in specs}
    if inflight is not None:
        if not isinstance(inflight, Mapping):
            raise FairshareError("inflight must be a mapping")
        for name, count in inflight.items():
            if name not in specs:
                raise FairshareError(f"inflight for unknown tenant: {name!r}")
            running[name] = _int(count, f"inflight[{name}]", 0)

    seen: set[str] = set()
    queues: dict[str, list[WorkItem]] = {name: [] for name in specs}
    for it in items:
        _validate_item(it)
        if it.item_id in seen:
            raise FairshareError(f"duplicate item_id: {it.item_id}")
        seen.add(it.item_id)
        if it.tenant not in specs:
            raise FairshareError(f"item {it.item_id} has unknown tenant: {it.tenant}")
        if it.enqueued_at > now:
            raise FairshareError(f"item {it.item_id} enqueued after now")
        queues[it.tenant].append(it)
    for q in queues.values():
        q.sort(key=lambda i: (i.enqueued_at, i.item_id))

    result: list[Assignment] = []

    def start(it: WorkItem, reason: str) -> None:
        queues[it.tenant].remove(it)
        running[it.tenant] += 1
        result.append(Assignment(it.item_id, it.tenant, reason))

    def has_room(name: str) -> bool:
        return running[name] < specs[name].max_inflight

    if starvation_after is not None:
        starved = sorted(
            (i for q in queues.values() for i in q if now - i.enqueued_at >= starvation_after),
            key=lambda i: (i.enqueued_at, i.tenant, i.item_id),
        )
        for it in starved:
            if len(result) >= capacity:
                break
            if has_room(it.tenant):
                start(it, "starvation")

    while len(result) < capacity:
        candidates = sorted(n for n in specs if queues[n] and has_room(n))
        if not candidates:
            break
        best = candidates[0]
        for n in candidates[1:]:
            # exact comparison by cross-multiplication; ties keep the earlier name
            if (running[n] + 1) * specs[best].weight < (running[best] + 1) * specs[n].weight:
                best = n
        start(queues[best][0], "fairshare")
    return result
