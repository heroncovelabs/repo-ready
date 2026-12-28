"""Bounded multi-tier worker queue simulation (variant d28a-140).

A :class:`Tier` is a bounded FIFO queue with a priority ``weight``.  A shared
pool of ``workers`` processes one item each per tick.  Every tick of
:func:`simulate_queues` runs in two phases:

1. Arrivals are enqueued in tier order; items beyond a tier's ``capacity`` are
   dropped and counted.
2. Worker slots are handed out one at a time by smooth weighted round-robin
   over the tiers that still hold unallocated items, so a tier with weight 3
   receives three slots for every one given to a tier with weight 1.  Ties go
   to the tier listed first, which keeps every result deterministic.

A tier is *starved* when it holds work but receives no worker slot for at
least ``starvation_threshold`` consecutive ticks within the simulated horizon.
After the horizon the scheduler keeps running with no further arrivals to
report how many ticks each tier, and the system as a whole, needs to drain.

The module is pure: it performs no I/O and never mutates its inputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

_ARRIVAL_FIELDS = ("tick", "tier", "count")


class QueueDepthError(ValueError):
    """Raised for malformed tiers, arrival records or simulation parameters."""


def _require_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise QueueDepthError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_name(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise QueueDepthError(f"{name} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class Tier:
    """A bounded queue holding at most ``capacity`` items, served by ``weight``."""

    name: str
    capacity: int
    weight: int = 1

    def __post_init__(self) -> None:
        _require_name(self.name, "tier name")
        _require_int(self.capacity, f"tier {self.name!r} capacity", 1)
        _require_int(self.weight, f"tier {self.name!r} weight", 1)


@dataclass(frozen=True)
class Arrival:
    """``count`` items arriving at tier ``tier`` at the start of tick ``tick``."""

    tick: int
    tier: str
    count: int

    def __post_init__(self) -> None:
        _require_int(self.tick, "arrival tick", 0)
        _require_name(self.tier, "arrival tier")
        _require_int(self.count, "arrival count", 0)

    @classmethod
    def from_record(cls, record: object) -> Arrival:
        """Build an arrival from a mapping with exactly ``tick``, ``tier`` and ``count``."""
        if not isinstance(record, Mapping):
            raise QueueDepthError(f"arrival record must be a mapping, got {type(record).__name__}")
        missing = [field for field in _ARRIVAL_FIELDS if field not in record]
        if missing:
            raise QueueDepthError(f"arrival record is missing field(s): {', '.join(missing)}")
        unknown = sorted(str(key) for key in record if key not in _ARRIVAL_FIELDS)
        if unknown:
            raise QueueDepthError(f"arrival record has unknown field(s): {', '.join(unknown)}")
        return cls(tick=record["tick"], tier=record["tier"], count=record["count"])


@dataclass(frozen=True)
class TierReport:
    """Per-tier outcome of a simulation."""

    name: str
    arrived: int
    accepted: int
    dropped: int
    served: int
    peak_depth: int
    final_depth: int
    longest_unserved_streak: int
    starved: bool
    drain_ticks: int


@dataclass(frozen=True)
class QueueReport:
    """Outcome of :func:`simulate_queues`; ``tiers`` follow the configured order.

    ``depth_history[t]`` holds every tier's depth at the end of tick ``t``.
    ``drain_ticks`` is the number of extra ticks needed to empty all queues.
    """

    ticks: int
    workers: int
    tiers: tuple[TierReport, ...]
    depth_history: tuple[tuple[int, ...], ...]
    drain_ticks: int

    @property
    def starved_tiers(self) -> tuple[str, ...]:
        """Names of starved tiers, in configured order."""
        return tuple(tier.name for tier in self.tiers if tier.starved)


def _allocate(weights: Sequence[int], current: list[int], depths: Sequence[int], workers: int) -> list[int]:
    """Assign up to ``workers`` slots by smooth weighted round-robin.

    ``current`` carries the round-robin state between ticks and is updated in
    place.  Returns the number of items served per tier.
    """
    served = [0] * len(depths)
    for _ in range(workers):
        eligible = [index for index, depth in enumerate(depths) if depth > served[index]]
        if not eligible:
            break
        for index in eligible:
            current[index] += weights[index]
        chosen = max(eligible, key=lambda index: (current[index], -index))
        current[chosen] -= sum(weights[index] for index in eligible)
        served[chosen] += 1
    return served


def _validate_tiers(tiers: object) -> tuple[Tier, ...]:
    if isinstance(tiers, (str, bytes)) or not isinstance(tiers, Sequence):
        raise QueueDepthError(f"tiers must be a sequence of Tier, got {type(tiers).__name__}")
    if not tiers:
        raise QueueDepthError("at least one tier is required")
    seen: set[str] = set()
    for tier in tiers:
        if not isinstance(tier, Tier):
            raise QueueDepthError(f"tiers must contain Tier instances, got {type(tier).__name__}")
        if tier.name in seen:
            raise QueueDepthError(f"duplicate tier name: {tier.name!r}")
        seen.add(tier.name)
    return tuple(tiers)


def _collect_arrivals(
    arrivals: object, index_by_name: Mapping[str, int], ticks: int | None
) -> tuple[dict[tuple[int, int], int], int]:
    """Sum arrivals per ``(tick, tier index)`` and return them with the horizon."""
    if isinstance(arrivals, (str, bytes, Mapping)) or not isinstance(arrivals, Iterable):
        raise QueueDepthError(f"arrivals must be an iterable of records, got {type(arrivals).__name__}")
    totals: dict[tuple[int, int], int] = {}
    horizon = 0
    for item in arrivals:
        arrival = item if isinstance(item, Arrival) else Arrival.from_record(item)
        if arrival.tier not in index_by_name:
            raise QueueDepthError(f"arrival references unknown tier: {arrival.tier!r}")
        if ticks is not None and arrival.tick >= ticks:
            raise QueueDepthError(f"arrival tick {arrival.tick} is outside the {ticks}-tick horizon")
        key = (arrival.tick, index_by_name[arrival.tier])
        totals[key] = totals.get(key, 0) + arrival.count
        horizon = max(horizon, arrival.tick + 1)
    return totals, horizon if ticks is None else ticks


def simulate_queues(
    tiers: Sequence[Tier],
    arrivals: Iterable[Arrival | Mapping[str, object]],
    *,
    workers: int,
    ticks: int | None = None,
    starvation_threshold: int = 3,
) -> QueueReport:
    """Simulate ``tiers`` fed by ``arrivals`` and served by ``workers``.

    ``arrivals`` may mix :class:`Arrival` objects and mappings accepted by
    :meth:`Arrival.from_record`; several arrivals for the same tick and tier
    are summed.  ``ticks`` defaults to one past the last arrival tick.
    """
    tier_list = _validate_tiers(tiers)
    _require_int(workers, "workers", 1)
    if ticks is not None:
        _require_int(ticks, "ticks", 0)
    _require_int(starvation_threshold, "starvation_threshold", 1)

    index_by_name = {tier.name: index for index, tier in enumerate(tier_list)}
    incoming, horizon = _collect_arrivals(arrivals, index_by_name, ticks)

    count = len(tier_list)
    weights = [tier.weight for tier in tier_list]
    current = [0] * count
    depths = [0] * count
    arrived = [0] * count
    accepted = [0] * count
    served_total = [0] * count
    peak = [0] * count
    streak = [0] * count
    longest = [0] * count
    history: list[tuple[int, ...]] = []

    for tick in range(horizon):
        for index, tier in enumerate(tier_list):
            new = incoming.get((tick, index), 0)
            taken = min(new, tier.capacity - depths[index])
            arrived[index] += new
            accepted[index] += taken
            depths[index] += taken
            peak[index] = max(peak[index], depths[index])
        served = _allocate(weights, current, depths, workers)
        for index in range(count):
            if depths[index] and not served[index]:
                streak[index] += 1
                longest[index] = max(longest[index], streak[index])
            else:
                streak[index] = 0
            depths[index] -= served[index]
            served_total[index] += served[index]
        history.append(tuple(depths))

    final_depths = tuple(depths)
    drain = [0] * count
    elapsed = 0
    while any(depths):
        elapsed += 1
        served = _allocate(weights, current, depths, workers)
        for index in range(count):
            if depths[index]:
                depths[index] -= served[index]
                if not depths[index]:
                    drain[index] = elapsed

    reports = tuple(
        TierReport(
            name=tier.name,
            arrived=arrived[index],
            accepted=accepted[index],
            dropped=arrived[index] - accepted[index],
            served=served_total[index],
            peak_depth=peak[index],
            final_depth=final_depths[index],
            longest_unserved_streak=longest[index],
            starved=longest[index] >= starvation_threshold,
            drain_ticks=drain[index],
        )
        for index, tier in enumerate(tier_list)
    )
    return QueueReport(
        ticks=horizon,
        workers=workers,
        tiers=reports,
        depth_history=tuple(history),
        drain_ticks=elapsed,
    )
