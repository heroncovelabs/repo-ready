"""Bounded multi-tier worker queue simulation (variant d28a-160).

A :class:`TierSpec` describes one queue tier: its capacity, its priority
weight and the backlog it starts with.  :func:`simulate` replays a sequence of
per-tick arrival records against those tiers.  Each tick, arrivals are
enqueued first (anything beyond a tier's capacity is dropped), then a fixed
pool of workers serves one item per worker.  Worker slots are shared among the
non-empty tiers by smooth weighted round-robin, so a tier with weight 3 gets
three slots for every one given to a tier with weight 1.

A tier is *starving* on a tick when it has queued work after service but
received no worker that tick; a run of ``starvation_threshold`` such ticks in
a row marks the tier as starved.  :func:`estimate_drain_ticks` reports how many
ticks each tier needs to empty if no more work arrives.

Tiers are always processed and reported in canonical order: highest weight
first, then by name.  Ties in the scheduler are broken in the same order, so
results never depend on the order tiers were passed in.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "QueueDepthError",
    "SimulationReport",
    "TierReport",
    "TierSpec",
    "estimate_drain_ticks",
    "simulate",
]


class QueueDepthError(ValueError):
    """Raised for malformed tier specs, arrival records or parameters."""


def _check_int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{label} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise QueueDepthError(f"{label} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TierSpec:
    """One bounded queue tier; invalid values raise :class:`QueueDepthError`."""

    name: str
    capacity: int
    weight: int
    initial_depth: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise QueueDepthError("tier name must be a non-empty string")
        _check_int(self.capacity, f"tier {self.name!r} capacity", 1)
        _check_int(self.weight, f"tier {self.name!r} weight", 1)
        _check_int(self.initial_depth, f"tier {self.name!r} initial_depth", 0)
        if self.initial_depth > self.capacity:
            raise QueueDepthError(
                f"tier {self.name!r} initial_depth {self.initial_depth} exceeds capacity {self.capacity}"
            )


@dataclass(frozen=True)
class TierReport:
    """Per-tier outcome of a simulation."""

    name: str
    arrived: int
    dropped: int
    served: int
    remaining: int
    longest_starvation: int
    starved: bool
    drain_ticks: int


@dataclass(frozen=True)
class SimulationReport:
    """Outcome of :func:`simulate`; ``tiers`` is in canonical order."""

    ticks: int
    workers: int
    tiers: tuple[TierReport, ...]
    starved: tuple[str, ...]
    drain_ticks: int


def _canonical_tiers(tiers: Sequence[TierSpec]) -> tuple[TierSpec, ...]:
    if isinstance(tiers, (str, bytes)) or not isinstance(tiers, Sequence):
        raise QueueDepthError(f"tiers must be a sequence of TierSpec, got {type(tiers).__name__}")
    if not tiers:
        raise QueueDepthError("at least one tier is required")
    seen: set[str] = set()
    for index, tier in enumerate(tiers):
        if not isinstance(tier, TierSpec):
            raise QueueDepthError(f"tiers[{index}] must be a TierSpec, got {type(tier).__name__}")
        if tier.name in seen:
            raise QueueDepthError(f"duplicate tier name {tier.name!r}")
        seen.add(tier.name)
    return tuple(sorted(tiers, key=lambda tier: (-tier.weight, tier.name)))


def _validate_arrivals(arrivals: Sequence[Mapping[str, int]], names: set[str]) -> tuple[Mapping[str, int], ...]:
    if isinstance(arrivals, (str, bytes)) or not isinstance(arrivals, Sequence):
        raise QueueDepthError(f"arrivals must be a sequence of mappings, got {type(arrivals).__name__}")
    for tick, record in enumerate(arrivals):
        if not isinstance(record, Mapping):
            raise QueueDepthError(f"arrivals[{tick}] must be a mapping, got {type(record).__name__}")
        for name, count in record.items():
            if name not in names:
                raise QueueDepthError(f"arrivals[{tick}] names unknown tier {name!r}")
            _check_int(count, f"arrivals[{tick}][{name!r}]", 0)
    return tuple(arrivals)


def _serve_tick(weights: list[int], depths: list[int], credits: list[int], workers: int) -> list[int]:
    """Assign ``workers`` slots by smooth weighted round-robin, updating state in place."""
    served = [0] * len(depths)
    for _ in range(workers):
        eligible = [i for i, depth in enumerate(depths) if depth > 0]
        if not eligible:
            break
        for i in eligible:
            credits[i] += weights[i]
        # max() keeps the first maximum, so ties fall back to canonical order.
        chosen = max(eligible, key=lambda i: credits[i])
        credits[chosen] -= sum(weights[i] for i in eligible)
        depths[chosen] -= 1
        served[chosen] += 1
    return served


def _drain_ticks(weights: list[int], depths: list[int], workers: int) -> list[int]:
    remaining = list(depths)
    credits = [0] * len(remaining)
    result = [0] * len(remaining)
    tick = 0
    while any(remaining):
        tick += 1
        _serve_tick(weights, remaining, credits, workers)
        for i, depth in enumerate(remaining):
            if depth == 0 and result[i] == 0 and depths[i] > 0:
                result[i] = tick
    return result


def estimate_drain_ticks(tiers: Sequence[TierSpec], workers: int) -> dict[str, int]:
    """Return ticks until each tier's ``initial_depth`` drains with no new arrivals.

    Keys follow canonical tier order; an already empty tier maps to ``0``.
    """
    order = _canonical_tiers(tiers)
    _check_int(workers, "workers", 1)
    ticks = _drain_ticks([tier.weight for tier in order], [tier.initial_depth for tier in order], workers)
    return {tier.name: tick for tier, tick in zip(order, ticks)}


def simulate(
    tiers: Sequence[TierSpec],
    arrivals: Sequence[Mapping[str, int]],
    *,
    workers: int,
    starvation_threshold: int = 3,
) -> SimulationReport:
    """Replay ``arrivals`` (one mapping of tier name to count per tick) against ``tiers``."""
    order = _canonical_tiers(tiers)
    _check_int(workers, "workers", 1)
    _check_int(starvation_threshold, "starvation_threshold", 1)
    records = _validate_arrivals(arrivals, {tier.name for tier in order})

    count = len(order)
    index = {tier.name: i for i, tier in enumerate(order)}
    weights = [tier.weight for tier in order]
    depths = [tier.initial_depth for tier in order]
    credits = [0] * count
    arrived = [0] * count
    dropped = [0] * count
    served = [0] * count
    streak = [0] * count
    longest = [0] * count

    for record in records:
        for name, amount in record.items():
            i = index[name]
            accepted = min(amount, order[i].capacity - depths[i])
            depths[i] += accepted
            arrived[i] += amount
            dropped[i] += amount - accepted
        tick_served = _serve_tick(weights, depths, credits, workers)
        for i in range(count):
            served[i] += tick_served[i]
            if tick_served[i] == 0 and depths[i] > 0:
                streak[i] += 1
                longest[i] = max(longest[i], streak[i])
            else:
                streak[i] = 0

    drain = _drain_ticks(weights, depths, workers)
    reports = tuple(
        TierReport(
            name=tier.name,
            arrived=arrived[i],
            dropped=dropped[i],
            served=served[i],
            remaining=depths[i],
            longest_starvation=longest[i],
            starved=longest[i] >= starvation_threshold,
            drain_ticks=drain[i],
        )
        for i, tier in enumerate(order)
    )
    return SimulationReport(
        ticks=len(records),
        workers=workers,
        tiers=reports,
        starved=tuple(report.name for report in reports if report.starved),
        drain_ticks=max(drain),
    )
