"""Weighted fair-share scheduling for multi-tenant work queues (variant d28c-020).

Stdlib only. Each tenant has a positive integer weight and an inflight cap.
Scheduling is deterministic: starved items (waiting at least
``starvation_after``) go first, oldest first; otherwise the eligible tenant
with the lowest virtual time (served cost / weight) wins, ties by name.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

VARIANT = "d28c-020"


class QueueFairshareError(ValueError):
    """Raised for any invalid input."""


@dataclass(frozen=True)
class TenantSpec:
    name: str
    weight: int
    max_inflight: int


@dataclass(frozen=True)
class WorkItem:
    id: str
    tenant: str
    cost: int = 1
    enqueued_at: int = 0


@dataclass(frozen=True)
class Assignment:
    order: int
    item_id: str
    tenant: str
    starved: bool


def _int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueFairshareError(f"{label} must be an integer")
    if value < minimum:
        raise QueueFairshareError(f"{label} must be >= {minimum}")
    return value


def _name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise QueueFairshareError(f"{label} must be a non-empty string without surrounding whitespace")
    return value


def _record(rec: object, label: str, required: set[str], optional: set[str]) -> Mapping[str, object]:
    if not isinstance(rec, Mapping):
        raise QueueFairshareError(f"{label} must be a mapping")
    keys = set(rec)
    for key in keys:
        if not isinstance(key, str) or key not in required | optional:
            raise QueueFairshareError(f"{label} has unknown key {key!r}")
    missing = required - keys
    if missing:
        raise QueueFairshareError(f"{label} missing keys: {sorted(missing)}")
    return rec


def parse_tenants(records: Iterable[object]) -> list[TenantSpec]:
    """Build TenantSpecs from mappings with keys name, weight, max_inflight."""
    if isinstance(records, (str, bytes, Mapping)):
        raise QueueFairshareError("tenant records must be an iterable of mappings")
    out = []
    for i, rec in enumerate(records):
        r = _record(rec, f"tenant[{i}]", {"name", "weight", "max_inflight"}, set())
        out.append(TenantSpec(r["name"], r["weight"], r["max_inflight"]))  # type: ignore[arg-type]
    return out


def parse_items(records: Iterable[object]) -> list[WorkItem]:
    """Build WorkItems from mappings with keys id, tenant and optional cost, enqueued_at."""
    if isinstance(records, (str, bytes, Mapping)):
        raise QueueFairshareError("item records must be an iterable of mappings")
    out = []
    for i, rec in enumerate(records):
        r = _record(rec, f"item[{i}]", {"id", "tenant"}, {"cost", "enqueued_at"})
        out.append(
            WorkItem(r["id"], r["tenant"], r.get("cost", 1), r.get("enqueued_at", 0))  # type: ignore[arg-type]
        )
    return out


def schedule(
    tenants: Iterable[TenantSpec],
    items: Iterable[WorkItem],
    *,
    slots: int,
    now: int = 0,
    starvation_after: int | None = None,
    inflight: Mapping[str, int] | None = None,
) -> list[Assignment]:
    """Pick up to ``slots`` items to start, honouring weights and inflight caps."""
    slots = _int(slots, "slots", 0)
    now = _int(now, "now", 0)
    if starvation_after is not None:
        starvation_after = _int(starvation_after, "starvation_after", 1)

    specs: dict[str, TenantSpec] = {}
    for t in tenants:
        if not isinstance(t, TenantSpec):
            raise QueueFairshareError("tenants must be TenantSpec instances")
        _name(t.name, "tenant name")
        _int(t.weight, f"weight of {t.name!r}", 1)
        _int(t.max_inflight, f"max_inflight of {t.name!r}", 0)
        if t.name in specs:
            raise QueueFairshareError(f"duplicate tenant {t.name!r}")
        specs[t.name] = t

    running: dict[str, int] = {n: 0 for n in specs}
    if inflight is not None:
        if not isinstance(inflight, Mapping):
            raise QueueFairshareError("inflight must be a mapping")
        for n, c in inflight.items():
            if n not in specs:
                raise QueueFairshareError(f"inflight for unknown tenant {n!r}")
            running[n] = _int(c, f"inflight of {n!r}", 0)

    queues: dict[str, list[WorkItem]] = {n: [] for n in specs}
    seen: set[str] = set()
    for it in items:
        if not isinstance(it, WorkItem):
            raise QueueFairshareError("items must be WorkItem instances")
        _name(it.id, "item id")
        _name(it.tenant, f"tenant of item {it.id!r}")
        _int(it.cost, f"cost of {it.id!r}", 1)
        _int(it.enqueued_at, f"enqueued_at of {it.id!r}", 0)
        if it.enqueued_at > now:
            raise QueueFairshareError(f"item {it.id!r} enqueued after now")
        if it.id in seen:
            raise QueueFairshareError(f"duplicate item id {it.id!r}")
        seen.add(it.id)
        if it.tenant not in specs:
            raise QueueFairshareError(f"item {it.id!r} has unknown tenant {it.tenant!r}")
        queues[it.tenant].append(it)
    for q in queues.values():
        q.sort(key=lambda x: (x.enqueued_at, x.id))

    vtime = {n: Fraction(0) for n in specs}
    result: list[Assignment] = []
    while len(result) < slots:
        eligible = [n for n in sorted(specs) if queues[n] and running[n] < specs[n].max_inflight]
        if not eligible:
            break
        pick = None
        starved = False
        if starvation_after is not None:
            old = [n for n in eligible if now - queues[n][0].enqueued_at >= starvation_after]
            if old:
                pick = min(old, key=lambda n: (queues[n][0].enqueued_at, queues[n][0].id))
                starved = True
        if pick is None:
            pick = min(eligible, key=lambda n: (vtime[n], n))
        item = queues[pick].pop(0)
        vtime[pick] += Fraction(item.cost, specs[pick].weight)
        running[pick] += 1
        result.append(Assignment(len(result), item.id, pick, starved))
    return result
