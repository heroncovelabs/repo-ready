"""Deterministic queue-depth simulation for bounded multi-tier worker queues.

A configuration is a set of :class:`QueueTier` objects (each with a priority
``weight``, a bounded ``capacity`` and a per-item ``service_seconds``) and a
sequence of :class:`QueueItem` records routed to tiers by name.  Given a fixed
pool of ``workers``, :func:`compute_queue_depth` reports:

* per-tier depth (items admitted, capped at capacity) and overflow (items that
  do not fit into the bounded queue);
* the worker share of each non-empty tier, split by weight with the
  largest-remainder method;
* starvation: a non-empty tier that receives no workers at all;
* drain-time estimates under that fixed allocation (``None`` for starved tiers).

Malformed configuration or records raise :class:`QueueDepthError` with a message
naming the offending field.  The module is pure: no I/O, no clocks, no global
state, and output is independent of input ordering.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "QueueDepthError",
    "QueueTier",
    "QueueItem",
    "TierReport",
    "QueueDepthReport",
    "parse_queue_item",
    "compute_queue_depth",
]


class QueueDepthError(ValueError):
    """Raised for invalid tiers, workers, or queue items."""


@dataclass(frozen=True)
class QueueTier:
    """A worker queue tier.

    ``weight`` is a positive integer priority share, ``capacity`` a positive
    integer bound on admitted items, and ``service_seconds`` a finite positive
    time one worker needs per item.
    """

    name: str
    weight: int
    capacity: int
    service_seconds: float

    def __post_init__(self) -> None:
        _check_name(self.name, "tier name")
        _check_positive_int(self.weight, "weight", f"tier {self.name!r}")
        _check_positive_int(self.capacity, "capacity", f"tier {self.name!r}")
        _check_positive_seconds(self.service_seconds, "service_seconds", f"tier {self.name!r}")


@dataclass(frozen=True)
class QueueItem:
    """A queued work item routed to the tier called ``tier``."""

    item_id: str
    tier: str

    def __post_init__(self) -> None:
        _check_name(self.item_id, "item id")
        _check_name(self.tier, "item tier")


@dataclass(frozen=True)
class TierReport:
    """Simulation result for one tier, in deterministic order by tier name."""

    name: str
    weight: int
    capacity: int
    offered: int
    depth: int
    overflow: int
    workers: int
    starved: bool
    drain_seconds: float | None


@dataclass(frozen=True)
class QueueDepthReport:
    """Whole-system simulation result.

    ``drain_seconds`` is the maximum per-tier drain estimate, or ``None`` when
    there is no pending work or any non-empty tier is starved.
    """

    workers: int
    total_depth: int
    total_overflow: int
    starved_tiers: tuple[str, ...]
    drain_seconds: float | None
    tiers: tuple[TierReport, ...]


def _check_name(value: Any, label: str) -> None:
    if not isinstance(value, str):
        raise QueueDepthError(f"{label} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise QueueDepthError(f"{label} must be a non-empty string")


def _check_positive_int(value: Any, field_name: str, where: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{where}: {field_name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise QueueDepthError(f"{where}: {field_name} must be >= 1, got {value}")


def _check_positive_seconds(value: Any, field_name: str, where: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QueueDepthError(f"{where}: {field_name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0:
        raise QueueDepthError(f"{where}: {field_name} must be a finite number > 0, got {value}")


def parse_queue_item(record: Any) -> QueueItem:
    """Build a :class:`QueueItem` from a ``QueueItem`` or a mapping.

    A mapping must contain exactly the keys ``item_id`` and ``tier``.
    """

    if isinstance(record, QueueItem):
        return record
    if not isinstance(record, Mapping):
        raise QueueDepthError(f"queue item must be a QueueItem or mapping, got {type(record).__name__}")
    keys = set(record.keys())
    if keys != {"item_id", "tier"}:
        missing = sorted({"item_id", "tier"} - keys)
        extra = sorted(str(k) for k in keys - {"item_id", "tier"})
        detail = []
        if missing:
            detail.append(f"missing {', '.join(missing)}")
        if extra:
            detail.append(f"unexpected {', '.join(extra)}")
        raise QueueDepthError("queue item mapping: " + "; ".join(detail))
    return QueueItem(item_id=record["item_id"], tier=record["tier"])


def _allocate_workers(workers: int, active: Sequence[QueueTier]) -> dict[str, int]:
    """Split ``workers`` across ``active`` tiers by weight (largest remainder).

    Ties on fractional remainders go to heavier tiers, then to the lower name,
    so the result is deterministic.
    """

    total_weight = sum(t.weight for t in active)
    quotas = {t.name: workers * t.weight / total_weight for t in active}
    alloc = {name: math.floor(q) for name, q in quotas.items()}
    leftover = workers - sum(alloc.values())
    order = sorted(active, key=lambda t: (-(quotas[t.name] - alloc[t.name]), -t.weight, t.name))
    for tier in order[:leftover]:
        alloc[tier.name] += 1
    return alloc


def compute_queue_depth(
    tiers: Iterable[QueueTier],
    items: Iterable[Any],
    workers: int,
) -> QueueDepthReport:
    """Simulate admission, worker allocation, starvation and drain times.

    ``items`` may contain :class:`QueueItem` objects or mappings accepted by
    :func:`parse_queue_item`.  Empty ``items`` yields an empty, drained report.
    """

    tier_list = list(tiers)
    for t in tier_list:
        if not isinstance(t, QueueTier):
            raise QueueDepthError(f"tiers must be QueueTier instances, got {type(t).__name__}")
    names = [t.name for t in tier_list]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise QueueDepthError(f"duplicate tier names: {', '.join(dupes)}")
    _check_positive_int(workers, "workers", "simulation")

    known = set(names)
    offered: Counter[str] = Counter()
    for index, record in enumerate(items):
        item = parse_queue_item(record)
        if item.tier not in known:
            raise QueueDepthError(f"item {index}: unknown tier {item.tier!r}")
        offered[item.tier] += 1

    ordered = sorted(tier_list, key=lambda t: t.name)
    depth = {t.name: min(offered[t.name], t.capacity) for t in ordered}
    active = [t for t in ordered if depth[t.name] > 0]
    alloc = _allocate_workers(workers, active) if active else {}

    reports: list[TierReport] = []
    for t in ordered:
        d = depth[t.name]
        w = alloc.get(t.name, 0)
        starved = d > 0 and w == 0
        drain: float | None
        if d == 0:
            drain = 0.0
        elif w == 0:
            drain = None
        else:
            drain = math.ceil(d / w) * t.service_seconds
        reports.append(
            TierReport(
                name=t.name,
                weight=t.weight,
                capacity=t.capacity,
                offered=offered[t.name],
                depth=d,
                overflow=offered[t.name] - d,
                workers=w,
                starved=starved,
                drain_seconds=drain,
            )
        )

    starved_names = tuple(r.name for r in reports if r.starved)
    drains = [r.drain_seconds for r in reports if r.depth > 0]
    overall: float | None
    if not drains or any(v is None for v in drains):
        overall = None
    else:
        overall = max(v for v in drains if v is not None)

    return QueueDepthReport(
        workers=workers,
        total_depth=sum(depth.values()),
        total_overflow=sum(r.overflow for r in reports),
        starved_tiers=starved_names,
        drain_seconds=overall,
        tiers=tuple(reports),
    )
