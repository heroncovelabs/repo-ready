"""Deterministic simulation of bounded multi-tier worker queues (d28a-070).

``queue_depth`` drains a set of bounded tiers through a shared worker budget
of ``throughput`` items per tick.  Each tick the budget is split across the
non-empty tiers in proportion to their ``weight``; any share a tier cannot
use (because it has fewer items left) is redistributed to the others, so the
budget is never wasted while work remains.  Ties in the integer split go to
the heavier tier, then to the lexicographically smaller name.

The result reports, per tier, the tick on which it drained, the longest run
of consecutive ticks in which it was non-empty but received no service, a
starvation flag derived from that run, and a closed-form drain estimate based
on initial weight shares.

The module is pure: it performs no I/O, keeps no global state, and has no
dependencies outside the standard library.  Invalid inputs raise
``QueueDepthError`` (a ``ValueError``) with a message naming the offending
field.  Output ordering is fixed: tiers are reported sorted by name.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_STARVATION_THRESHOLD = 3


class QueueDepthError(ValueError):
    """Raised when a tier specification or simulation parameter is invalid."""


@dataclass(frozen=True)
class QueueTier:
    """One bounded queue tier.

    ``weight`` (>= 1) sets the tier's share of the worker budget, ``capacity``
    (>= 0) is the most items the tier may hold, and ``depth`` (0..capacity) is
    the number of items queued at the start of the simulation.
    """

    name: str
    weight: int
    capacity: int
    depth: int


@dataclass(frozen=True)
class TierResult:
    """Simulation outcome for one tier.

    ``drain_ticks`` is the tick on which the tier became empty (0 if it started
    empty).  ``max_idle_ticks`` is the longest streak of ticks during which the
    tier held items but received no service.  ``starved`` is true when that
    streak reached the starvation threshold.  ``estimated_drain_ticks`` is
    ``ceil(depth / share)`` where ``share`` is the tier's initial weight share
    of the throughput; it ignores redistribution and is an estimate only.
    """

    name: str
    depth: int
    drain_ticks: int
    max_idle_ticks: int
    starved: bool
    estimated_drain_ticks: int


@dataclass(frozen=True)
class QueueReport:
    """Full result of ``queue_depth``.

    ``tiers`` is sorted by name.  ``total_ticks`` is the tick on which the last
    item was served (0 when nothing was queued).  ``starved_tiers`` lists the
    names of starved tiers in sorted order.
    """

    throughput: int
    starvation_threshold: int
    total_ticks: int
    tiers: tuple[TierResult, ...]
    starved_tiers: tuple[str, ...]


def _check_int(value: object, field: str, minimum: int) -> int:
    # bool is a subclass of int; reject it explicitly so True is not a weight.
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{field} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise QueueDepthError(f"{field} must be >= {minimum}, got {value}")
    return value


def _validate_tier(tier: object, index: int) -> QueueTier:
    if not isinstance(tier, QueueTier):
        raise QueueDepthError(
            f"tiers[{index}] must be a QueueTier, got {type(tier).__name__}"
        )
    if not isinstance(tier.name, str) or not tier.name:
        raise QueueDepthError(f"tiers[{index}].name must be a non-empty str")
    weight = _check_int(tier.weight, f"tier {tier.name!r} weight", 1)
    capacity = _check_int(tier.capacity, f"tier {tier.name!r} capacity", 0)
    depth = _check_int(tier.depth, f"tier {tier.name!r} depth", 0)
    if depth > capacity:
        raise QueueDepthError(
            f"tier {tier.name!r} depth {depth} exceeds capacity {capacity}"
        )
    return tier


def _allocate(budget: int, active: list[QueueTier], remaining: dict[str, int]) -> dict[str, int]:
    """Split ``budget`` across ``active`` tiers, redistributing unused shares."""
    served = {tier.name: 0 for tier in active}
    pool = list(active)
    while budget > 0 and pool:
        total_weight = sum(t.weight for t in pool)
        shares = {t.name: budget * t.weight // total_weight for t in pool}
        leftover = budget - sum(shares.values())
        for t in sorted(pool, key=lambda t: (-t.weight, t.name)):
            if leftover <= 0:
                break
            shares[t.name] += 1
            leftover -= 1
        given = 0
        for t in pool:
            take = min(shares[t.name], remaining[t.name])
            remaining[t.name] -= take
            served[t.name] += take
            given += take
        budget -= given
        pool = [t for t in pool if remaining[t.name] > 0]
    return served


def queue_depth(
    tiers: Iterable[QueueTier],
    throughput: int,
    starvation_threshold: int = DEFAULT_STARVATION_THRESHOLD,
) -> QueueReport:
    """Simulate draining ``tiers`` with ``throughput`` items served per tick.

    An empty ``tiers`` iterable yields an empty report with ``total_ticks`` 0.
    Tier names must be unique.  ``starvation_threshold`` is the number of
    consecutive zero-service ticks, while a tier is non-empty, that marks it
    as starved.

    Raises ``QueueDepthError`` for malformed tiers, duplicate names, a
    non-integer or non-positive ``throughput``, or an invalid threshold.
    """
    if isinstance(tiers, (str, bytes)) or not isinstance(tiers, Iterable):
        raise QueueDepthError("tiers must be an iterable of QueueTier")
    _check_int(throughput, "throughput", 1)
    _check_int(starvation_threshold, "starvation_threshold", 1)

    validated = [_validate_tier(t, i) for i, t in enumerate(tiers)]
    seen: set[str] = set()
    for tier in validated:
        if tier.name in seen:
            raise QueueDepthError(f"duplicate tier name {tier.name!r}")
        seen.add(tier.name)

    ordered = sorted(validated, key=lambda t: t.name)
    remaining = {t.name: t.depth for t in ordered}

    initial_active = [t for t in ordered if t.depth > 0]
    initial_weight = sum(t.weight for t in initial_active)
    estimates = {
        t.name: math.ceil(t.depth * initial_weight / (throughput * t.weight))
        for t in initial_active
    }

    drain_ticks = {t.name: 0 for t in ordered}
    idle_run = {t.name: 0 for t in ordered}
    max_idle = {t.name: 0 for t in ordered}

    tick = 0
    while True:
        active = [t for t in ordered if remaining[t.name] > 0]
        if not active:
            break
        tick += 1
        served = _allocate(throughput, active, remaining)
        for t in active:
            if served[t.name] == 0:
                idle_run[t.name] += 1
                max_idle[t.name] = max(max_idle[t.name], idle_run[t.name])
            else:
                idle_run[t.name] = 0
            if remaining[t.name] == 0:
                drain_ticks[t.name] = tick

    results = tuple(
        TierResult(
            name=t.name,
            depth=t.depth,
            drain_ticks=drain_ticks[t.name],
            max_idle_ticks=max_idle[t.name],
            starved=max_idle[t.name] >= starvation_threshold,
            estimated_drain_ticks=estimates.get(t.name, 0),
        )
        for t in ordered
    )
    return QueueReport(
        throughput=throughput,
        starvation_threshold=starvation_threshold,
        total_ticks=tick,
        tiers=results,
        starved_tiers=tuple(r.name for r in results if r.starved),
    )
