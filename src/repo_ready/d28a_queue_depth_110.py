"""Bounded multi-tier worker queue simulation (variant d28a-110).

A :class:`Tier` is a bounded queue with a priority ``weight`` and an initial
``depth``.  :func:`simulate` replays per-tick arrival records against a pool
of workers: each tick, arrivals are admitted up to the tier ``capacity``
(overflow is dropped), then every worker serves one item.  Worker slots are
shared between non-empty tiers by smooth weighted round-robin, so over time
each busy tier is served in proportion to its weight.  A tier that has work
pending but receives no service for ``starvation_ticks`` consecutive ticks is
reported as starved.  :func:`estimate_drain` runs the same scheduler with no
arrivals and reports how many ticks each tier needs to empty.

Tiers are always reported in priority order: descending weight, then name.
All functions are pure and deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


class QueueDepthError(ValueError):
    """Raised for malformed tiers, arrival records or parameters."""


def _check_int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{label} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise QueueDepthError(f"{label} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class Tier:
    """A bounded queue tier; ``depth`` is the backlog at tick zero."""

    name: str
    capacity: int
    weight: int = 1
    depth: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise QueueDepthError("tier name must be a non-empty string")
        _check_int(self.capacity, f"tier {self.name!r}: capacity", 1)
        _check_int(self.weight, f"tier {self.name!r}: weight", 1)
        _check_int(self.depth, f"tier {self.name!r}: depth", 0)
        if self.depth > self.capacity:
            raise QueueDepthError(
                f"tier {self.name!r}: depth {self.depth} exceeds capacity {self.capacity}"
            )


@dataclass(frozen=True)
class TierReport:
    """Per-tier outcome of :func:`simulate`.

    ``longest_wait`` is the most consecutive ticks the tier had work pending
    without being served.
    """

    name: str
    depth: int
    served: int
    dropped: int
    longest_wait: int
    starved: bool


@dataclass(frozen=True)
class SimulationResult:
    """Outcome of :func:`simulate`; ``tiers`` are in priority order."""

    ticks: int
    tiers: tuple[TierReport, ...]

    @property
    def starved(self) -> tuple[str, ...]:
        return tuple(report.name for report in self.tiers if report.starved)

    @property
    def total_depth(self) -> int:
        return sum(report.depth for report in self.tiers)

    @property
    def total_served(self) -> int:
        return sum(report.served for report in self.tiers)

    @property
    def total_dropped(self) -> int:
        return sum(report.dropped for report in self.tiers)


@dataclass(frozen=True)
class DrainEstimate:
    """Ticks until each tier (``per_tier``, priority order) and all tiers are empty."""

    ticks: int
    per_tier: tuple[tuple[str, int], ...]


class _Scheduler:
    """Mutable queue state used internally by one simulation run."""

    def __init__(self, tiers: tuple[Tier, ...], workers: int) -> None:
        self.weights = [tier.weight for tier in tiers]
        self.depths = [tier.depth for tier in tiers]
        self.credits = [0] * len(tiers)
        self.workers = workers

    def serve(self) -> list[int]:
        served = [0] * len(self.depths)
        for _ in range(self.workers):
            eligible = [i for i, depth in enumerate(self.depths) if depth > 0]
            if not eligible:
                break
            for i in eligible:
                self.credits[i] += self.weights[i]
            # Highest credit wins; ties go to the higher-priority tier.
            pick = max(eligible, key=lambda i: (self.credits[i], -i))
            self.credits[pick] -= sum(self.weights[i] for i in eligible)
            self.depths[pick] -= 1
            served[pick] += 1
        return served


def _ordered_tiers(tiers: Iterable[Tier]) -> tuple[Tier, ...]:
    tiers = list(tiers)
    seen: set[str] = set()
    for tier in tiers:
        if not isinstance(tier, Tier):
            raise QueueDepthError(f"expected Tier, got {type(tier).__name__}")
        if tier.name in seen:
            raise QueueDepthError(f"duplicate tier name: {tier.name!r}")
        seen.add(tier.name)
    return tuple(sorted(tiers, key=lambda tier: (-tier.weight, tier.name)))


def _parse_arrivals(
    arrivals: Iterable[Mapping[str, int]], index_of: Mapping[str, int]
) -> list[list[int]]:
    if isinstance(arrivals, (str, bytes, Mapping)):
        raise QueueDepthError("arrivals must be a sequence of per-tick mappings")
    rows = []
    for tick, record in enumerate(arrivals):
        if not isinstance(record, Mapping):
            raise QueueDepthError(
                f"arrivals[{tick}] must be a mapping, got {type(record).__name__}"
            )
        row = [0] * len(index_of)
        for name, count in record.items():
            if name not in index_of:
                raise QueueDepthError(f"arrivals[{tick}]: unknown tier {name!r}")
            row[index_of[name]] = _check_int(count, f"arrivals[{tick}][{name!r}]", 0)
        rows.append(row)
    return rows


def simulate(
    tiers: Iterable[Tier],
    arrivals: Iterable[Mapping[str, int]],
    workers: int,
    starvation_ticks: int = 3,
) -> SimulationResult:
    """Run one tick per arrival record and report per-tier queue outcomes.

    Raises :class:`QueueDepthError` for invalid tiers, malformed arrival
    records (non-mappings, unknown tier names, negative or non-integer
    counts), ``workers < 1`` or ``starvation_ticks < 1``.
    """
    ordered = _ordered_tiers(tiers)
    _check_int(workers, "workers", 1)
    _check_int(starvation_ticks, "starvation_ticks", 1)
    rows = _parse_arrivals(arrivals, {tier.name: i for i, tier in enumerate(ordered)})

    scheduler = _Scheduler(ordered, workers)
    count = len(ordered)
    served = [0] * count
    dropped = [0] * count
    waits = [0] * count
    longest = [0] * count
    for row in rows:
        for i, incoming in enumerate(row):
            admitted = min(incoming, ordered[i].capacity - scheduler.depths[i])
            scheduler.depths[i] += admitted
            dropped[i] += incoming - admitted
        pending = [depth > 0 for depth in scheduler.depths]
        for i, done in enumerate(scheduler.serve()):
            served[i] += done
            waits[i] = waits[i] + 1 if pending[i] and not done else 0
            longest[i] = max(longest[i], waits[i])

    reports = tuple(
        TierReport(
            name=tier.name,
            depth=scheduler.depths[i],
            served=served[i],
            dropped=dropped[i],
            longest_wait=longest[i],
            starved=longest[i] >= starvation_ticks,
        )
        for i, tier in enumerate(ordered)
    )
    return SimulationResult(ticks=len(rows), tiers=reports)


def estimate_drain(tiers: Iterable[Tier], workers: int) -> DrainEstimate:
    """Return the ticks needed to empty every tier with no further arrivals.

    A tier that starts empty drains at tick ``0``.  Raises
    :class:`QueueDepthError` for invalid tiers or ``workers < 1``.
    """
    ordered = _ordered_tiers(tiers)
    _check_int(workers, "workers", 1)

    scheduler = _Scheduler(ordered, workers)
    drained_at = [0] * len(ordered)
    tick = 0
    while any(scheduler.depths):
        tick += 1
        scheduler.serve()
        for i, depth in enumerate(scheduler.depths):
            if depth == 0 and drained_at[i] == 0 and ordered[i].depth > 0:
                drained_at[i] = tick
    per_tier = tuple((tier.name, drained_at[i]) for i, tier in enumerate(ordered))
    return DrainEstimate(ticks=tick, per_tier=per_tier)
