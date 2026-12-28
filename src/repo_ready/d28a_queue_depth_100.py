"""Deterministic simulation of bounded multi-tier worker queues (variant d28a-100).

Each tier is a mapping (or :class:`QueueTier`) with these keys::

    {"name": "high", "weight": 4, "capacity": 10, "depth": 3, "waiting_rounds": 0}

* ``name`` - non-empty string, unique across tiers.
* ``weight`` - integer >= 1, the tier's priority weight.
* ``capacity`` - integer >= 1, the bound on the tier's queue.
* ``depth`` - integer in ``[0, capacity]``, the number of queued items.
* ``waiting_rounds`` - optional integer >= 0 (default ``0``), the number of
  consecutive scheduling rounds the tier has had pending work without being
  served.

:func:`queue_depth` combines the tiers with a total ``service_rate`` (items per
second).  While several tiers are backlogged, the rate is split in proportion
to weight among the non-empty tiers; a tier's drain time is its depth divided
by that share.  A tier is *starved* when it has pending work and has waited at
least ``starvation_rounds`` rounds.

The module is pure: no I/O, no clocks, no randomness, no global state.  Output
is independent of input order; tiers are reported sorted by name.  Error
messages name the offending field and position but never echo input values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

DEFAULT_STARVATION_ROUNDS = 3
_TIER_KEYS = frozenset({"name", "weight", "capacity", "depth", "waiting_rounds"})


@dataclass(frozen=True)
class QueueTier:
    """One bounded priority tier."""

    name: str
    weight: int
    capacity: int
    depth: int
    waiting_rounds: int = 0


@dataclass(frozen=True)
class TierReport:
    """Per-tier result of :func:`queue_depth`.

    ``utilization`` is ``depth / capacity``.  ``weight_share`` is the tier's
    fraction of the total weight of all non-empty tiers (``0.0`` when the tier
    is empty).  ``drain_seconds`` is the estimated time to empty the tier at its
    weight-proportional service share (``0.0`` when empty).
    """

    name: str
    weight: int
    capacity: int
    depth: int
    waiting_rounds: int
    utilization: float
    weight_share: float
    drain_seconds: float
    starved: bool


@dataclass(frozen=True)
class QueueReport:
    """Result of :func:`queue_depth`.

    ``tiers`` is sorted by name.  ``starved_tiers`` lists starved tier names in
    the same order.  ``total_drain_seconds`` is the time to drain every queued
    item at the full ``service_rate``.
    """

    tiers: tuple[TierReport, ...]
    total_depth: int
    total_capacity: int
    starved_tiers: tuple[str, ...]
    total_drain_seconds: float


TierInput = Union[QueueTier, Mapping[str, Any]]


def queue_depth(
    tiers: Sequence[TierInput],
    *,
    service_rate: float,
    starvation_rounds: int = DEFAULT_STARVATION_ROUNDS,
) -> QueueReport:
    """Analyse bounded tiers and estimate drain times.

    Raises ``TypeError`` for wrong container or field types (including
    ``bool`` where an integer or number is expected) and ``ValueError`` for
    out-of-range values, unknown or missing keys, duplicate tier names, or a
    non-finite / non-positive ``service_rate``.
    """
    parsed = _parse_tiers(tiers)
    rate = _check_service_rate(service_rate)
    rounds = _check_starvation_rounds(starvation_rounds)

    active_weight = sum(tier.weight for tier in parsed if tier.depth > 0)
    total_depth = sum(tier.depth for tier in parsed)

    reports = []
    for tier in sorted(parsed, key=lambda t: t.name):
        if tier.depth > 0:
            share = tier.weight / active_weight
            drain = tier.depth / (rate * share)
        else:
            share = 0.0
            drain = 0.0
        reports.append(
            TierReport(
                name=tier.name,
                weight=tier.weight,
                capacity=tier.capacity,
                depth=tier.depth,
                waiting_rounds=tier.waiting_rounds,
                utilization=tier.depth / tier.capacity,
                weight_share=share,
                drain_seconds=drain,
                starved=tier.depth > 0 and tier.waiting_rounds >= rounds,
            )
        )

    return QueueReport(
        tiers=tuple(reports),
        total_depth=total_depth,
        total_capacity=sum(tier.capacity for tier in parsed),
        starved_tiers=tuple(report.name for report in reports if report.starved),
        total_drain_seconds=total_depth / rate,
    )


def _parse_tiers(tiers: object) -> list[QueueTier]:
    if isinstance(tiers, (str, bytes)) or not isinstance(tiers, Sequence):
        raise TypeError("tiers must be a sequence of mappings or QueueTier instances")
    result: list[QueueTier] = []
    seen: set[str] = set()
    for index, record in enumerate(tiers):
        tier = _parse_tier(record, index)
        if tier.name in seen:
            raise ValueError(f"tiers[{index}]: duplicate tier name {tier.name!r}")
        seen.add(tier.name)
        result.append(tier)
    return result


def _parse_tier(record: object, index: int) -> QueueTier:
    if isinstance(record, QueueTier):
        return _validate_tier(record.name, record.weight, record.capacity, record.depth,
                              record.waiting_rounds, index)
    if not isinstance(record, Mapping):
        raise TypeError(f"tiers[{index}] must be a mapping or QueueTier")
    unknown = set(record) - _TIER_KEYS
    if unknown:
        raise ValueError(f"tiers[{index}]: unknown keys {sorted(map(str, unknown))}")
    for key in ("name", "weight", "capacity", "depth"):
        if key not in record:
            raise ValueError(f"tiers[{index}]: missing required key {key!r}")
    return _validate_tier(
        record["name"],
        record["weight"],
        record["capacity"],
        record["depth"],
        record.get("waiting_rounds", 0),
        index,
    )


def _validate_tier(name: object, weight: object, capacity: object, depth: object,
                   waiting: object, index: int) -> QueueTier:
    where = f"tiers[{index}]"
    if not isinstance(name, str):
        raise TypeError(f"{where}.name must be a string")
    if not name.strip():
        raise ValueError(f"{where}.name must be non-empty")
    weight = _int_field(weight, f"{where}.weight")
    if weight < 1:
        raise ValueError(f"{where}.weight must be at least 1")
    capacity = _int_field(capacity, f"{where}.capacity")
    if capacity < 1:
        raise ValueError(f"{where}.capacity must be at least 1")
    depth = _int_field(depth, f"{where}.depth")
    if depth < 0:
        raise ValueError(f"{where}.depth must be non-negative")
    if depth > capacity:
        raise ValueError(f"{where}.depth exceeds capacity {capacity}")
    waiting = _int_field(waiting, f"{where}.waiting_rounds")
    if waiting < 0:
        raise ValueError(f"{where}.waiting_rounds must be non-negative")
    return QueueTier(name=name, weight=weight, capacity=capacity, depth=depth,
                     waiting_rounds=waiting)


def _int_field(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return value


def _check_service_rate(rate: object) -> float:
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise TypeError("service_rate must be a number")
    value = float(rate)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("service_rate must be a finite positive number")
    return value


def _check_starvation_rounds(rounds: object) -> int:
    value = _int_field(rounds, "starvation_rounds")
    if value < 1:
        raise ValueError("starvation_rounds must be at least 1")
    return value
