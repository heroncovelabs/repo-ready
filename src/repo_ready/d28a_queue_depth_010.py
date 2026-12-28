"""Deterministic simulation of bounded multi-tier worker queues (variant d28a-010).

A pool of ``workers`` serves several bounded queues ("tiers").  Time advances
in integer ticks.  On every tick the arrivals scheduled for that tick are
enqueued (jobs beyond a tier's ``capacity`` are dropped), then each worker
completes one job.  Worker slots are handed out by smooth weighted round-robin
over the tiers that still hold jobs, so a tier with weight 3 receives three
times the service of a tier with weight 1 while both are backlogged.

The simulation runs for the arrival ``horizon`` and then keeps serving, with
no further arrivals, until every queue is empty.  The extra ticks a tier needs
to empty after the horizon is its drain-time estimate.  A tier is *starved*
when it holds jobs yet goes ``starvation_threshold`` or more consecutive ticks
without being served.

Raw arrival records can be validated with :func:`parse_arrivals`; malformed
records raise :class:`QueueDepthError` naming the record index and field, and
never echo input values.  Results are independent of arrival ordering and
tiers are always reported in declaration order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_STARVATION_THRESHOLD = 3


class QueueDepthError(ValueError):
    """Raised when queue tiers, arrivals or simulation settings are invalid."""


@dataclass(frozen=True)
class Tier:
    """A bounded queue holding at most ``capacity`` jobs, served by ``weight``."""

    name: str
    capacity: int
    weight: int = 1


@dataclass(frozen=True)
class Arrival:
    """``count`` jobs entering the queue of tier ``tier`` at tick ``tick``."""

    tick: int
    tier: str
    count: int


@dataclass(frozen=True)
class TierReport:
    """Per-tier outcome of :func:`simulate_queues`.

    ``drain_ticks`` counts ticks after the horizon until the tier is empty;
    ``longest_unserved`` is the longest run of consecutive ticks in which the
    tier held jobs but received no worker.
    """

    name: str
    accepted: int
    dropped: int
    served: int
    max_depth: int
    depth_at_horizon: int
    drain_ticks: int
    longest_unserved: int
    starved: bool


@dataclass(frozen=True)
class QueueReport:
    """Result of :func:`simulate_queues`; ``tiers`` follows declaration order."""

    horizon: int
    workers: int
    tiers: tuple[TierReport, ...]
    drain_ticks: int

    @property
    def starved_tiers(self) -> tuple[str, ...]:
        """Names of starved tiers, in declaration order."""
        return tuple(tier.name for tier in self.tiers if tier.starved)

    @property
    def total_dropped(self) -> int:
        return sum(tier.dropped for tier in self.tiers)


def _require_int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{label} must be an integer")
    if value < minimum:
        raise QueueDepthError(f"{label} must be >= {minimum}")
    return value


def _require_sequence(value: object, label: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise QueueDepthError(f"{label} must be a sequence")
    return value


def _validate_tiers(tiers: Sequence[Tier]) -> None:
    seen: set[str] = set()
    for index, tier in enumerate(_require_sequence(tiers, "tiers")):
        label = f"tiers[{index}]"
        if not isinstance(tier, Tier):
            raise QueueDepthError(f"{label} must be a Tier")
        if not isinstance(tier.name, str) or not tier.name.strip():
            raise QueueDepthError(f"{label}.name must be a non-empty string")
        if tier.name in seen:
            raise QueueDepthError(f"{label}.name is a duplicate tier name")
        seen.add(tier.name)
        _require_int(tier.capacity, f"{label}.capacity", 1)
        _require_int(tier.weight, f"{label}.weight", 1)


def _validate_arrivals(arrivals: Sequence[Arrival], names: set[str]) -> None:
    for index, arrival in enumerate(_require_sequence(arrivals, "arrivals")):
        label = f"arrivals[{index}]"
        if not isinstance(arrival, Arrival):
            raise QueueDepthError(f"{label} must be an Arrival")
        _require_int(arrival.tick, f"{label}.tick", 0)
        _require_int(arrival.count, f"{label}.count", 0)
        if not isinstance(arrival.tier, str) or arrival.tier not in names:
            raise QueueDepthError(f"{label}.tier is not a declared tier")


def parse_arrivals(records: Sequence[Mapping[str, Any]]) -> tuple[Arrival, ...]:
    """Convert raw ``{"tick", "tier", "count"}`` mappings into :class:`Arrival` objects.

    Raises :class:`QueueDepthError` for the first malformed record.  Tier names
    are only checked for shape here; :func:`simulate_queues` checks that they
    refer to declared tiers.
    """
    parsed = []
    for index, record in enumerate(_require_sequence(records, "records")):
        label = f"records[{index}]"
        if not isinstance(record, Mapping):
            raise QueueDepthError(f"{label} must be a mapping")
        for key in ("tick", "tier", "count"):
            if key not in record:
                raise QueueDepthError(f"{label} is missing '{key}'")
        tier = record["tier"]
        if not isinstance(tier, str) or not tier.strip():
            raise QueueDepthError(f"{label}.tier must be a non-empty string")
        tick = _require_int(record["tick"], f"{label}.tick", 0)
        count = _require_int(record["count"], f"{label}.count", 0)
        parsed.append(Arrival(tick=tick, tier=tier, count=count))
    return tuple(parsed)


def simulate_queues(
    tiers: Sequence[Tier],
    arrivals: Sequence[Arrival],
    *,
    workers: int,
    horizon: int | None = None,
    starvation_threshold: int = DEFAULT_STARVATION_THRESHOLD,
) -> QueueReport:
    """Simulate ``tiers`` under ``arrivals`` served by ``workers`` per tick.

    ``horizon`` defaults to one past the latest arrival tick (``0`` without
    arrivals); every arrival must fall before it.  Smooth weighted round-robin
    ties go to the tier declared first.
    """
    _validate_tiers(tiers)
    names = {tier.name for tier in tiers}
    _validate_arrivals(arrivals, names)
    _require_int(workers, "workers", 1)
    _require_int(starvation_threshold, "starvation_threshold", 1)
    latest = max((arrival.tick for arrival in arrivals), default=-1)
    if horizon is None:
        horizon = latest + 1
    _require_int(horizon, "horizon", 0)
    if latest >= horizon:
        raise QueueDepthError("horizon must be greater than every arrival tick")

    incoming: dict[int, dict[str, int]] = {}
    for arrival in arrivals:
        per_tick = incoming.setdefault(arrival.tick, {})
        per_tick[arrival.tier] = per_tick.get(arrival.tier, 0) + arrival.count

    order = [tier.name for tier in tiers]
    capacity = {tier.name: tier.capacity for tier in tiers}
    weight = {tier.name: tier.weight for tier in tiers}
    depth = dict.fromkeys(order, 0)
    accepted = dict.fromkeys(order, 0)
    dropped = dict.fromkeys(order, 0)
    served = dict.fromkeys(order, 0)
    max_depth = dict.fromkeys(order, 0)
    depth_at_horizon = dict.fromkeys(order, 0)
    emptied_at = dict.fromkeys(order, 0)
    unserved_run = dict.fromkeys(order, 0)
    longest_unserved = dict.fromkeys(order, 0)
    credit = dict.fromkeys(order, 0)

    tick = 0
    while tick < horizon or any(depth.values()):
        if tick == horizon:
            depth_at_horizon = dict(depth)
        for name, count in incoming.get(tick, {}).items():
            taken = min(count, capacity[name] - depth[name])
            depth[name] += taken
            accepted[name] += taken
            dropped[name] += count - taken
            max_depth[name] = max(max_depth[name], depth[name])

        waiting = {name for name in order if depth[name]}
        served_now: set[str] = set()
        for _ in range(workers):
            eligible = [name for name in order if depth[name]]
            if not eligible:
                break
            for name in eligible:
                credit[name] += weight[name]
            chosen = max(eligible, key=lambda name: credit[name])
            credit[chosen] -= sum(weight[name] for name in eligible)
            depth[chosen] -= 1
            served[chosen] += 1
            served_now.add(chosen)

        for name in order:
            if name in waiting and name not in served_now:
                unserved_run[name] += 1
                longest_unserved[name] = max(longest_unserved[name], unserved_run[name])
            else:
                unserved_run[name] = 0
            if name in waiting and not depth[name]:
                emptied_at[name] = tick + 1
        tick += 1

    reports = tuple(
        TierReport(
            name=name,
            accepted=accepted[name],
            dropped=dropped[name],
            served=served[name],
            max_depth=max_depth[name],
            depth_at_horizon=depth_at_horizon[name],
            drain_ticks=max(0, emptied_at[name] - horizon),
            longest_unserved=longest_unserved[name],
            starved=longest_unserved[name] >= starvation_threshold,
        )
        for name in order
    )
    return QueueReport(
        horizon=horizon,
        workers=workers,
        tiers=reports,
        drain_ticks=max((report.drain_ticks for report in reports), default=0),
    )
