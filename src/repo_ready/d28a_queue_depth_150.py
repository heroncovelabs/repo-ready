"""Simulate bounded multi-tier worker queues (variant d28a-150).

Time advances in whole ticks.  On every tick the arrivals scheduled for that
tick are enqueued into their tier; items beyond a tier's ``capacity`` are
dropped.  Then ``workers`` service slots are handed out one at a time with
smooth weighted round-robin over the tiers that still hold a backlog, so a tier
with weight 3 receives three times the slots of a tier with weight 1 while
both are busy.  Ties go to the tier declared first.

A tier *waits* on a tick when it had a backlog but received no slot.  Its
longest run of consecutive waiting ticks is reported, and the tier counts as
starved once that run reaches ``starvation_threshold``.  After the last tick,
the remaining backlog is drained with the same scheduler and no arrivals to
estimate how many more ticks each tier needs to empty.

Everything is pure and deterministic: tiers are reported in declaration order
and invalid input raises ``QueueDepthError`` with a message naming the field.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass


class QueueDepthError(ValueError):
    """Raised when a tier, arrival, or simulation parameter is invalid."""


def _check_int(value: object, label: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{label} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise QueueDepthError(f"{label} must be >= {minimum}, got {value}")


def _check_name(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise QueueDepthError(f"{label} must be a non-empty string")


@dataclass(frozen=True)
class Tier:
    """One bounded queue: at most ``capacity`` items, served with ``weight``."""

    name: str
    capacity: int
    weight: int

    def __post_init__(self) -> None:
        _check_name(self.name, "tier name")
        _check_int(self.capacity, f"tier {self.name!r} capacity", 1)
        _check_int(self.weight, f"tier {self.name!r} weight", 1)


@dataclass(frozen=True)
class Arrival:
    """``count`` items entering tier ``tier`` at tick ``tick``."""

    tick: int
    tier: str
    count: int = 1

    def __post_init__(self) -> None:
        _check_int(self.tick, "arrival tick", 0)
        _check_name(self.tier, "arrival tier")
        _check_int(self.count, "arrival count", 1)


@dataclass(frozen=True)
class TierReport:
    """Outcome of the simulation for a single tier."""

    name: str
    accepted: int
    dropped: int
    served: int
    final_depth: int
    peak_depth: int
    max_wait_ticks: int
    starved: bool
    drain_ticks: int


@dataclass(frozen=True)
class QueueReport:
    """Outcome of the simulation; ``tiers`` follow declaration order."""

    ticks: int
    tiers: tuple[TierReport, ...]
    drain_ticks: int

    @property
    def starved_tiers(self) -> tuple[str, ...]:
        return tuple(report.name for report in self.tiers if report.starved)


def parse_arrivals(records: Iterable[Mapping[str, object]]) -> tuple[Arrival, ...]:
    """Build arrivals from mappings with ``tick``, ``tier`` and optional ``count``."""
    arrivals = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise QueueDepthError(f"record {index}: must be a mapping")
        missing = [key for key in ("tick", "tier") if key not in record]
        if missing:
            raise QueueDepthError(f"record {index}: missing field {missing[0]!r}")
        unknown = sorted(set(record) - {"tick", "tier", "count"}, key=str)
        if unknown:
            raise QueueDepthError(f"record {index}: unknown field {unknown[0]!r}")
        try:
            arrivals.append(
                Arrival(record["tick"], record["tier"], record.get("count", 1))  # type: ignore[arg-type]
            )
        except QueueDepthError as exc:
            raise QueueDepthError(f"record {index}: {exc}") from None
    return tuple(arrivals)


def _validate_tiers(tiers: Sequence[Tier]) -> tuple[Tier, ...]:
    tiers = tuple(tiers)
    if not tiers:
        raise QueueDepthError("at least one tier is required")
    seen: set[str] = set()
    for tier in tiers:
        if not isinstance(tier, Tier):
            raise QueueDepthError("tiers must be Tier instances")
        if tier.name in seen:
            raise QueueDepthError(f"duplicate tier name {tier.name!r}")
        seen.add(tier.name)
    return tiers


class _Scheduler:
    """Smooth weighted round-robin over tiers that currently hold a backlog."""

    def __init__(self, tiers: tuple[Tier, ...]) -> None:
        self._tiers = tiers
        self._current = [0] * len(tiers)

    def serve(self, depths: list[int], workers: int) -> list[int]:
        """Hand out ``workers`` slots, decrementing ``depths``; return slots per tier."""
        served = [0] * len(self._tiers)
        for _ in range(workers):
            busy = [i for i, depth in enumerate(depths) if depth > 0]
            if not busy:
                break
            for i in busy:
                self._current[i] += self._tiers[i].weight
            chosen = max(busy, key=lambda i: (self._current[i], -i))
            self._current[chosen] -= sum(self._tiers[i].weight for i in busy)
            depths[chosen] -= 1
            served[chosen] += 1
        for i, depth in enumerate(depths):
            if depth == 0:
                self._current[i] = 0
        return served


def _drain(scheduler: _Scheduler, depths: list[int], workers: int) -> list[int]:
    """Return, per tier, the number of arrival-free ticks until it is empty."""
    drain = [0] * len(depths)
    pending = {i for i, depth in enumerate(depths) if depth > 0}
    tick = 0
    while pending:
        tick += 1
        scheduler.serve(depths, workers)
        for i in sorted(pending):
            if depths[i] == 0:
                drain[i] = tick
                pending.discard(i)
    return drain


def estimate_drain_ticks(
    tiers: Sequence[Tier], depths: Mapping[str, int], *, workers: int
) -> dict[str, int]:
    """Ticks each tier needs to empty from ``depths`` with no further arrivals.

    Tiers absent from ``depths`` start empty and report 0.  Keys follow tier
    declaration order.
    """
    tiers = _validate_tiers(tiers)
    _check_int(workers, "workers", 1)
    by_name = {tier.name: tier for tier in tiers}
    for name in depths:
        if name not in by_name:
            raise QueueDepthError(f"unknown tier {name!r} in depths")
    start = []
    for tier in tiers:
        depth = depths.get(tier.name, 0)
        _check_int(depth, f"depth of tier {tier.name!r}", 0)
        if depth > tier.capacity:
            raise QueueDepthError(
                f"depth of tier {tier.name!r} exceeds capacity {tier.capacity}, got {depth}"
            )
        start.append(depth)
    drain = _drain(_Scheduler(tiers), start, workers)
    return {tier.name: ticks for tier, ticks in zip(tiers, drain)}


def simulate(
    tiers: Sequence[Tier],
    arrivals: Iterable[Arrival],
    *,
    workers: int,
    starvation_threshold: int,
    ticks: int | None = None,
) -> QueueReport:
    """Run the queues for ``ticks`` ticks (default: through the last arrival).

    Arrivals must name a declared tier and fall before ``ticks``.  The report's
    ``drain_ticks`` is the extra time needed to empty every tier afterwards.
    """
    tiers = _validate_tiers(tiers)
    _check_int(workers, "workers", 1)
    _check_int(starvation_threshold, "starvation_threshold", 1)
    index = {tier.name: i for i, tier in enumerate(tiers)}
    arrivals = tuple(arrivals)
    for arrival in arrivals:
        if not isinstance(arrival, Arrival):
            raise QueueDepthError("arrivals must be Arrival instances")
        if arrival.tier not in index:
            raise QueueDepthError(
                f"arrival at tick {arrival.tick} names unknown tier {arrival.tier!r}"
            )
    last_tick = max((arrival.tick for arrival in arrivals), default=-1)
    if ticks is None:
        ticks = last_tick + 1
    else:
        _check_int(ticks, "ticks", 0)
        if last_tick >= ticks:
            raise QueueDepthError(f"arrival at tick {last_tick} is outside the {ticks}-tick window")

    per_tick: dict[int, list[Arrival]] = {}
    for arrival in arrivals:
        per_tick.setdefault(arrival.tick, []).append(arrival)

    count = len(tiers)
    depths = [0] * count
    accepted = [0] * count
    dropped = [0] * count
    served = [0] * count
    peak = [0] * count
    wait = [0] * count
    max_wait = [0] * count
    scheduler = _Scheduler(tiers)

    for tick in range(ticks):
        for arrival in per_tick.get(tick, ()):
            i = index[arrival.tier]
            room = tiers[i].capacity - depths[i]
            taken = min(room, arrival.count)
            depths[i] += taken
            accepted[i] += taken
            dropped[i] += arrival.count - taken
        backlogged = [depth > 0 for depth in depths]
        for i in range(count):
            peak[i] = max(peak[i], depths[i])
        slots = scheduler.serve(depths, workers)
        for i in range(count):
            served[i] += slots[i]
            wait[i] = wait[i] + 1 if backlogged[i] and slots[i] == 0 else 0
            max_wait[i] = max(max_wait[i], wait[i])

    final = list(depths)
    drain = _drain(scheduler, depths, workers)
    reports = tuple(
        TierReport(
            name=tier.name,
            accepted=accepted[i],
            dropped=dropped[i],
            served=served[i],
            final_depth=final[i],
            peak_depth=peak[i],
            max_wait_ticks=max_wait[i],
            starved=max_wait[i] >= starvation_threshold,
            drain_ticks=drain[i],
        )
        for i, tier in enumerate(tiers)
    )
    return QueueReport(ticks=ticks, tiers=reports, drain_ticks=max(drain))
