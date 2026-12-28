"""Bounded multi-tier worker queue simulation (variant d28a-170).

A fixed pool of workers serves several bounded queues ("tiers") in discrete
ticks.  Each tick first enqueues that tick's arrivals, dropping whatever does
not fit in a tier's capacity, and then hands out one job per worker using
smooth weighted round-robin across the tiers that still hold work.  Ties go
to the tier listed first in the deterministic tier order: descending weight,
then name.

A tier is *starved* when it holds work but receives no service for at least
``starvation_ticks`` consecutive ticks inside the simulated window.  After the
window, the remaining backlog is drained with no further arrivals under the
same policy to estimate how many extra ticks each tier needs to empty.

The module is pure: it performs no I/O and never mutates its inputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

_RECORD_KEYS = frozenset({"tier", "tick", "count"})


class QueueDepthError(ValueError):
    """Raised when a tier, arrival record or simulation parameter is invalid."""


def _require_int(value: object, label: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{label} must be an integer")
    if value < minimum:
        raise QueueDepthError(f"{label} must be >= {minimum}, got {value}")


def _require_name(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise QueueDepthError(f"{label} must be a non-empty string")


@dataclass(frozen=True)
class Tier:
    """A bounded queue served with relative priority ``weight``."""

    name: str
    weight: int
    capacity: int

    def __post_init__(self) -> None:
        _require_name(self.name, "tier name")
        _require_int(self.weight, f"tier {self.name!r} weight", minimum=1)
        _require_int(self.capacity, f"tier {self.name!r} capacity", minimum=0)


@dataclass(frozen=True)
class Arrival:
    """``count`` jobs arriving at ``tier`` at the start of ``tick``."""

    tier: str
    tick: int
    count: int

    def __post_init__(self) -> None:
        _require_name(self.tier, "arrival tier")
        _require_int(self.tick, "arrival tick", minimum=0)
        _require_int(self.count, "arrival count", minimum=0)


@dataclass(frozen=True)
class TierReport:
    """Per-tier outcome of a simulation."""

    name: str
    weight: int
    capacity: int
    enqueued: int
    dropped: int
    served: int
    backlog: int
    max_depth: int
    longest_unserved_ticks: int
    starved: bool
    drain_ticks: int


@dataclass(frozen=True)
class SimulationResult:
    """Outcome of :func:`simulate`, with tiers in deterministic tier order."""

    ticks: int
    workers: int
    tiers: tuple[TierReport, ...]

    @property
    def total_backlog(self) -> int:
        return sum(report.backlog for report in self.tiers)

    @property
    def drain_ticks(self) -> int:
        """Extra ticks needed after the window until every tier is empty."""
        return max((report.drain_ticks for report in self.tiers), default=0)

    @property
    def starved_tiers(self) -> tuple[str, ...]:
        return tuple(report.name for report in self.tiers if report.starved)


def parse_arrivals(records: Iterable[Mapping[str, object]]) -> tuple[Arrival, ...]:
    """Convert mappings with exactly ``tier``, ``tick`` and ``count`` keys.

    Raises :class:`QueueDepthError` naming the zero-based index of the first
    malformed record.
    """
    arrivals = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise QueueDepthError(f"record {index}: must be a mapping")
        keys = set(record)
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(str(key) for key in keys - _RECORD_KEYS)
        if missing:
            raise QueueDepthError(f"record {index}: missing keys {missing}")
        if unknown:
            raise QueueDepthError(f"record {index}: unknown keys {unknown}")
        try:
            arrivals.append(
                Arrival(tier=record["tier"], tick=record["tick"], count=record["count"])  # type: ignore[arg-type]
            )
        except QueueDepthError as exc:
            raise QueueDepthError(f"record {index}: {exc}") from None
    return tuple(arrivals)


def order_tiers(tiers: Sequence[Tier]) -> tuple[Tier, ...]:
    """Return ``tiers`` sorted by descending weight, then name.

    Raises :class:`QueueDepthError` for non-:class:`Tier` items or duplicate
    names.
    """
    seen: set[str] = set()
    for index, tier in enumerate(tiers):
        if not isinstance(tier, Tier):
            raise QueueDepthError(f"tiers[{index}] must be a Tier")
        if tier.name in seen:
            raise QueueDepthError(f"duplicate tier name {tier.name!r}")
        seen.add(tier.name)
    return tuple(sorted(tiers, key=lambda tier: (-tier.weight, tier.name)))


def simulate(
    tiers: Sequence[Tier],
    arrivals: Iterable[Arrival],
    *,
    workers: int,
    ticks: int,
    starvation_ticks: int,
) -> SimulationResult:
    """Simulate ``ticks`` ticks of ``workers`` workers serving ``tiers``.

    Every arrival must target a known tier and a tick in ``[0, ticks)``.
    Raises :class:`QueueDepthError` for any invalid parameter or arrival.
    """
    _require_int(workers, "workers", minimum=1)
    _require_int(ticks, "ticks", minimum=0)
    _require_int(starvation_ticks, "starvation_ticks", minimum=1)
    ordered = order_tiers(tiers)
    names = tuple(tier.name for tier in ordered)

    incoming: dict[int, dict[str, int]] = {}
    for index, arrival in enumerate(arrivals):
        if not isinstance(arrival, Arrival):
            raise QueueDepthError(f"arrivals[{index}] must be an Arrival")
        if arrival.tier not in names:
            raise QueueDepthError(f"arrivals[{index}]: unknown tier {arrival.tier!r}")
        if arrival.tick >= ticks:
            raise QueueDepthError(
                f"arrivals[{index}]: tick {arrival.tick} is outside the window of {ticks} ticks"
            )
        per_tier = incoming.setdefault(arrival.tick, {})
        per_tier[arrival.tier] = per_tier.get(arrival.tier, 0) + arrival.count

    depth = dict.fromkeys(names, 0)
    credit = dict.fromkeys(names, 0)
    enqueued = dict.fromkeys(names, 0)
    dropped = dict.fromkeys(names, 0)
    served = dict.fromkeys(names, 0)
    max_depth = dict.fromkeys(names, 0)
    streak = dict.fromkeys(names, 0)
    longest = dict.fromkeys(names, 0)

    for tick in range(ticks):
        for tier in ordered:
            count = incoming.get(tick, {}).get(tier.name, 0)
            accepted = min(count, tier.capacity - depth[tier.name])
            depth[tier.name] += accepted
            enqueued[tier.name] += accepted
            dropped[tier.name] += count - accepted
            max_depth[tier.name] = max(max_depth[tier.name], depth[tier.name])
        waiting = {name for name, size in depth.items() if size > 0}
        tick_served = _serve_tick(ordered, depth, credit, workers)
        for name in names:
            served[name] += tick_served[name]
            if name in waiting and tick_served[name] == 0:
                streak[name] += 1
                longest[name] = max(longest[name], streak[name])
            else:
                streak[name] = 0

    backlog = dict(depth)
    drain = dict.fromkeys(names, 0)
    extra = 0
    while any(depth.values()):
        extra += 1
        _serve_tick(ordered, depth, credit, workers)
        for name, size in depth.items():
            if size == 0 and backlog[name] > 0 and drain[name] == 0:
                drain[name] = extra

    reports = tuple(
        TierReport(
            name=tier.name,
            weight=tier.weight,
            capacity=tier.capacity,
            enqueued=enqueued[tier.name],
            dropped=dropped[tier.name],
            served=served[tier.name],
            backlog=backlog[tier.name],
            max_depth=max_depth[tier.name],
            longest_unserved_ticks=longest[tier.name],
            starved=longest[tier.name] >= starvation_ticks,
            drain_ticks=drain[tier.name],
        )
        for tier in ordered
    )
    return SimulationResult(ticks=ticks, workers=workers, tiers=reports)


def _serve_tick(
    ordered: tuple[Tier, ...], depth: dict[str, int], credit: dict[str, int], workers: int
) -> dict[str, int]:
    """Assign up to ``workers`` jobs by smooth weighted round-robin, in place."""
    served = {tier.name: 0 for tier in ordered}
    for _ in range(workers):
        active = [tier for tier in ordered if depth[tier.name] > 0]
        if not active:
            break
        for tier in active:
            credit[tier.name] += tier.weight
        # max() keeps the first maximum, so ties go to the earlier tier.
        chosen = max(active, key=lambda tier: credit[tier.name])
        credit[chosen.name] -= sum(tier.weight for tier in active)
        depth[chosen.name] -= 1
        served[chosen.name] += 1
    return served
