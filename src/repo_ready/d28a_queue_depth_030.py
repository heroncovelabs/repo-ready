"""Deterministic simulation of bounded multi-tier worker queues (d28a-030).

A queue set is a collection of tiers.  Each tier has a unique non-empty
``name``, an integer ``weight`` (>= 1, its priority share), an integer
``capacity`` (>= 0, the bound on its queue) and an integer ``depth`` (0 <=
depth <= capacity, the number of items currently queued)::

    {"name": "high", "weight": 3, "capacity": 10, "depth": 7}

``estimate_queue_depth`` drains the tiers with a fixed number of workers.
Every tick the workers are handed out one at a time by smooth weighted
round-robin over the tiers that still have items, so every tick serves at
least one item and the simulation always terminates.  The result reports, per
tier, how many items were processed, the tick on which the tier emptied, the
longest run of consecutive ticks it waited without service, and whether that
run reached the starvation threshold.  The overall drain-time estimate is the
tick on which the last item is processed.

Inputs are validated strictly and malformed records raise
``QueueDepthError`` naming the offending field or index; input values are not
echoed into messages.  Output is sorted by tier name, so it does not depend on
input order.  The module is stdlib-only and has no side effects.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_STARVATION_TICKS = 10


class QueueDepthError(ValueError):
    """Raised when queue-depth input is malformed or out of bounds."""


@dataclass(frozen=True)
class QueueTier:
    """One priority tier of a bounded worker queue."""

    name: str
    weight: int
    capacity: int
    depth: int


@dataclass(frozen=True)
class TierReport:
    """Simulated drain outcome for one tier."""

    name: str
    weight: int
    initial_depth: int
    processed: int
    finish_tick: int
    max_wait_ticks: int
    starved: bool


@dataclass(frozen=True)
class QueueDepthReport:
    """Drain simulation result for a set of tiers."""

    workers: int
    starvation_ticks: int
    total_depth: int
    drain_ticks: int
    tiers: tuple[TierReport, ...]
    starved_tiers: tuple[str, ...]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int(value: object, field: str, minimum: int) -> int:
    if not _is_int(value):
        raise QueueDepthError(f"{field} must be an integer")
    assert isinstance(value, int)
    if value < minimum:
        raise QueueDepthError(f"{field} must be >= {minimum}")
    return value


def _coerce_tier(record: object, index: int) -> QueueTier:
    if isinstance(record, QueueTier):
        fields: Mapping[str, Any] = {
            "name": record.name,
            "weight": record.weight,
            "capacity": record.capacity,
            "depth": record.depth,
        }
    elif isinstance(record, Mapping):
        fields = record
    else:
        raise QueueDepthError(f"tier at index {index} must be a mapping or QueueTier")

    missing = [key for key in ("name", "weight", "capacity", "depth") if key not in fields]
    if missing:
        raise QueueDepthError(f"tier at index {index} is missing field(s): {', '.join(missing)}")

    name = fields["name"]
    if not isinstance(name, str) or not name.strip():
        raise QueueDepthError(f"tier at index {index} name must be a non-empty string")

    where = f"tier {name!r}"
    weight = _require_int(fields["weight"], f"{where} weight", 1)
    capacity = _require_int(fields["capacity"], f"{where} capacity", 0)
    depth = _require_int(fields["depth"], f"{where} depth", 0)
    if depth > capacity:
        raise QueueDepthError(f"{where} depth exceeds capacity")
    return QueueTier(name=name, weight=weight, capacity=capacity, depth=depth)


def _validate_tiers(tiers: object) -> list[QueueTier]:
    if isinstance(tiers, (str, bytes)) or not isinstance(tiers, Sequence):
        raise QueueDepthError("tiers must be a sequence of tier records")
    coerced = [_coerce_tier(record, index) for index, record in enumerate(tiers)]
    seen: set[str] = set()
    for tier in coerced:
        if tier.name in seen:
            raise QueueDepthError(f"duplicate tier name {tier.name!r}")
        seen.add(tier.name)
    return sorted(coerced, key=lambda tier: tier.name)


def estimate_queue_depth(
    tiers: Sequence[Mapping[str, Any] | QueueTier],
    workers: int,
    starvation_ticks: int = DEFAULT_STARVATION_TICKS,
) -> QueueDepthReport:
    """Simulate draining ``tiers`` with ``workers`` workers per tick.

    A tier is reported as starved when it waits, with items still queued, for
    ``starvation_ticks`` or more consecutive ticks without being served.
    Empty ``tiers`` yield an empty report with ``drain_ticks == 0``.
    """
    worker_count = _require_int(workers, "workers", 1)
    threshold = _require_int(starvation_ticks, "starvation_ticks", 1)
    ordered = _validate_tiers(tiers)

    remaining = {tier.name: tier.depth for tier in ordered}
    weights = {tier.name: tier.weight for tier in ordered}
    processed = {tier.name: 0 for tier in ordered}
    finish = {tier.name: 0 for tier in ordered}
    wait = {tier.name: 0 for tier in ordered}
    max_wait = {tier.name: 0 for tier in ordered}
    credit = {tier.name: 0 for tier in ordered}

    tick = 0
    while any(remaining.values()):
        tick += 1
        served = {name: 0 for name in remaining}
        for _ in range(worker_count):
            open_names = [name for name in remaining if remaining[name] - served[name] > 0]
            if not open_names:
                break
            open_weight = sum(weights[name] for name in open_names)
            for name in open_names:
                credit[name] += weights[name]
            # Highest credit wins; ties go to the lexicographically smallest name.
            chosen = min(open_names, key=lambda name: (-credit[name], name))
            credit[chosen] -= open_weight
            served[chosen] += 1

        for name in list(remaining):
            if remaining[name] == 0:
                continue
            if served[name]:
                remaining[name] -= served[name]
                processed[name] += served[name]
                wait[name] = 0
                if remaining[name] == 0:
                    finish[name] = tick
                    credit[name] = 0
            else:
                wait[name] += 1
                max_wait[name] = max(max_wait[name], wait[name])

    reports = tuple(
        TierReport(
            name=tier.name,
            weight=tier.weight,
            initial_depth=tier.depth,
            processed=processed[tier.name],
            finish_tick=finish[tier.name],
            max_wait_ticks=max_wait[tier.name],
            starved=max_wait[tier.name] >= threshold,
        )
        for tier in ordered
    )
    return QueueDepthReport(
        workers=worker_count,
        starvation_ticks=threshold,
        total_depth=sum(tier.depth for tier in ordered),
        drain_ticks=max((report.finish_tick for report in reports), default=0),
        tiers=reports,
        starved_tiers=tuple(report.name for report in reports if report.starved),
    )


__all__ = [
    "DEFAULT_STARVATION_TICKS",
    "QueueDepthError",
    "QueueDepthReport",
    "QueueTier",
    "TierReport",
    "estimate_queue_depth",
]
