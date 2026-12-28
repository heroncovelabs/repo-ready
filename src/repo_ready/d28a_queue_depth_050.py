"""Simulate bounded multi-tier worker queues (variant d28a-050).

A shared worker pool serves ``service_rate`` items per tick across several
queue tiers.  Each tier has a bounded ``capacity`` and a priority ``weight``;
service units are handed out with smooth weighted round-robin among the tiers
that currently hold work, so heavier tiers get proportionally more service
while lighter tiers still make progress.

Every tick of ``simulate_queues`` first enqueues that tick's arrivals
(anything beyond a tier's free capacity is dropped), then serves.  A tier is
*starved* once it holds work yet receives no service for ``starvation_ticks``
consecutive ticks.  After the run, ``estimate_drain_ticks`` reports how many
further ticks each tier needs to empty if no new work arrives.

Arrivals may be ``Arrival`` instances or mappings with ``tick``, ``tier`` and
``count`` keys.  Invalid input raises ``QueueDepthError``.  Reports always list
tiers in declaration order, so identical inputs give identical results.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

_ARRIVAL_KEYS = frozenset({"tick", "tier", "count"})


class QueueDepthError(ValueError):
    """Raised when tiers, arrivals or simulation parameters are invalid."""


@dataclass(frozen=True)
class Tier:
    """One bounded queue tier with its priority weight."""

    name: str
    capacity: int
    weight: int = 1


@dataclass(frozen=True)
class Arrival:
    """``count`` items arriving on tier ``tier`` at tick ``tick``."""

    tick: int
    tier: str
    count: int


@dataclass(frozen=True)
class TierReport:
    """Per-tier outcome of a simulation run.

    ``max_idle_streak`` is the longest run of consecutive ticks in which the
    tier held work but received no service.  ``drain_ticks`` is the estimated
    number of extra ticks needed to empty the tier, or ``None`` if it never
    drains (no service capacity).
    """

    name: str
    accepted: int
    dropped: int
    served: int
    final_depth: int
    max_depth: int
    max_idle_streak: int
    starved: bool
    drain_ticks: int | None


@dataclass(frozen=True)
class SimulationResult:
    """Outcome of ``simulate_queues``; ``tiers`` follow declaration order."""

    ticks: int
    tiers: tuple[TierReport, ...]

    @property
    def total_dropped(self) -> int:
        return sum(report.dropped for report in self.tiers)

    @property
    def starved_tiers(self) -> tuple[str, ...]:
        return tuple(report.name for report in self.tiers if report.starved)

    @property
    def drain_ticks(self) -> int | None:
        """Ticks until every tier is empty, or ``None`` if that never happens."""
        estimates = [report.drain_ticks for report in self.tiers]
        if any(estimate is None for estimate in estimates):
            return None
        return max((estimate or 0 for estimate in estimates), default=0)


def _check_int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{label} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise QueueDepthError(f"{label} must be >= {minimum}, got {value}")
    return value


def _validate_tiers(tiers: Sequence[Tier]) -> tuple[Tier, ...]:
    if not tiers:
        raise QueueDepthError("tiers must not be empty")
    seen: set[str] = set()
    for index, tier in enumerate(tiers):
        if not isinstance(tier, Tier):
            raise QueueDepthError(f"tiers[{index}] must be a Tier, got {type(tier).__name__}")
        if not isinstance(tier.name, str) or not tier.name.strip():
            raise QueueDepthError(f"tiers[{index}].name must be a non-empty string")
        if tier.name in seen:
            raise QueueDepthError(f"duplicate tier name {tier.name!r}")
        seen.add(tier.name)
        _check_int(tier.capacity, f"tier {tier.name!r} capacity", 0)
        _check_int(tier.weight, f"tier {tier.name!r} weight", 1)
    return tuple(tiers)


def parse_arrival(record: Arrival | Mapping[str, object], index: int = 0) -> Arrival:
    """Return a validated ``Arrival`` from an instance or a mapping record."""
    label = f"arrivals[{index}]"
    if isinstance(record, Mapping):
        missing = sorted(_ARRIVAL_KEYS - record.keys())
        if missing:
            raise QueueDepthError(f"{label} is missing keys: {', '.join(missing)}")
        unknown = sorted(str(key) for key in record.keys() - _ARRIVAL_KEYS)
        if unknown:
            raise QueueDepthError(f"{label} has unknown keys: {', '.join(unknown)}")
        tick, tier, count = record["tick"], record["tier"], record["count"]
    elif isinstance(record, Arrival):
        tick, tier, count = record.tick, record.tier, record.count
    else:
        raise QueueDepthError(
            f"{label} must be an Arrival or mapping, got {type(record).__name__}"
        )
    if not isinstance(tier, str) or not tier:
        raise QueueDepthError(f"{label}.tier must be a non-empty string")
    return Arrival(
        tick=_check_int(tick, f"{label}.tick", 0),
        tier=tier,
        count=_check_int(count, f"{label}.count", 0),
    )


class _Scheduler:
    """Smooth weighted round-robin over the tiers that currently hold work."""

    def __init__(self, tiers: tuple[Tier, ...]) -> None:
        self._tiers = tiers
        self._credits = [0] * len(tiers)

    def serve(self, depths: list[int], budget: int) -> list[int]:
        served = [0] * len(self._tiers)
        for _ in range(budget):
            active = [i for i, depth in enumerate(depths) if depth > 0]
            if not active:
                break
            for i in active:
                self._credits[i] += self._tiers[i].weight
            # max() keeps the first maximum, so ties go to the earlier tier.
            chosen = max(active, key=lambda i: self._credits[i])
            self._credits[chosen] -= sum(self._tiers[i].weight for i in active)
            depths[chosen] -= 1
            served[chosen] += 1
        return served


def estimate_drain_ticks(
    tiers: Sequence[Tier], depths: Mapping[str, int], service_rate: int
) -> dict[str, int | None]:
    """Estimate ticks until each tier empties with no further arrivals.

    ``depths`` maps tier names to current depth; omitted tiers count as empty.
    A tier that is already empty needs 0 ticks; with ``service_rate`` 0 a
    non-empty tier never drains and maps to ``None``.  Keys follow tier order.
    """
    tiers = _validate_tiers(tiers)
    _check_int(service_rate, "service_rate", 0)
    names = {tier.name for tier in tiers}
    unknown = sorted(set(depths) - names)
    if unknown:
        raise QueueDepthError(f"depths reference unknown tiers: {', '.join(unknown)}")
    current = []
    for tier in tiers:
        depth = _check_int(depths.get(tier.name, 0), f"depth of tier {tier.name!r}", 0)
        if depth > tier.capacity:
            raise QueueDepthError(
                f"depth of tier {tier.name!r} ({depth}) exceeds capacity {tier.capacity}"
            )
        current.append(depth)

    result: dict[str, int | None] = {
        tier.name: (0 if depth == 0 else None) for tier, depth in zip(tiers, current)
    }
    if service_rate == 0:
        return result
    scheduler = _Scheduler(tiers)
    tick = 0
    while any(current):
        tick += 1
        scheduler.serve(current, service_rate)
        for tier, depth in zip(tiers, current):
            if depth == 0 and result[tier.name] is None:
                result[tier.name] = tick
    return result


def simulate_queues(
    tiers: Sequence[Tier],
    arrivals: Iterable[Arrival | Mapping[str, object]],
    *,
    ticks: int,
    service_rate: int,
    starvation_ticks: int = 3,
) -> SimulationResult:
    """Run the queue simulation for ``ticks`` ticks and report per-tier stats."""
    tiers = _validate_tiers(tiers)
    _check_int(ticks, "ticks", 0)
    _check_int(service_rate, "service_rate", 0)
    _check_int(starvation_ticks, "starvation_ticks", 1)

    index_of = {tier.name: i for i, tier in enumerate(tiers)}
    incoming = [[0] * len(tiers) for _ in range(ticks)]
    for position, record in enumerate(arrivals):
        arrival = parse_arrival(record, position)
        if arrival.tier not in index_of:
            raise QueueDepthError(f"arrivals[{position}] references unknown tier {arrival.tier!r}")
        if arrival.tick >= ticks:
            raise QueueDepthError(
                f"arrivals[{position}].tick must be < ticks ({ticks}), got {arrival.tick}"
            )
        incoming[arrival.tick][index_of[arrival.tier]] += arrival.count

    count = len(tiers)
    depths = [0] * count
    accepted = [0] * count
    dropped = [0] * count
    served = [0] * count
    max_depth = [0] * count
    streak = [0] * count
    max_streak = [0] * count
    scheduler = _Scheduler(tiers)

    for tick_arrivals in incoming:
        for i, tier in enumerate(tiers):
            taken = min(tick_arrivals[i], tier.capacity - depths[i])
            accepted[i] += taken
            dropped[i] += tick_arrivals[i] - taken
            depths[i] += taken
            max_depth[i] = max(max_depth[i], depths[i])
        waiting = [depth > 0 for depth in depths]
        for i, units in enumerate(scheduler.serve(depths, service_rate)):
            served[i] += units
            streak[i] = streak[i] + 1 if waiting[i] and units == 0 else 0
            max_streak[i] = max(max_streak[i], streak[i])

    drain = estimate_drain_ticks(
        tiers, {tier.name: depth for tier, depth in zip(tiers, depths)}, service_rate
    )
    reports = tuple(
        TierReport(
            name=tier.name,
            accepted=accepted[i],
            dropped=dropped[i],
            served=served[i],
            final_depth=depths[i],
            max_depth=max_depth[i],
            max_idle_streak=max_streak[i],
            starved=max_streak[i] >= starvation_ticks,
            drain_ticks=drain[tier.name],
        )
        for i, tier in enumerate(tiers)
    )
    return SimulationResult(ticks=ticks, tiers=reports)
