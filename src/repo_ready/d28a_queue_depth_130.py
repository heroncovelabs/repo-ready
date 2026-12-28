"""Bounded multi-tier worker queue simulation (variant d28a-130).

Public entry point: ``queue_depth``. Stdlib-only and side-effect free. Each simulated tick:

1. Arrivals for that tick are admitted into their tier's bounded queue;
   anything beyond the tier capacity is counted as rejected.
2. ``workers`` service slots are handed out by smooth weighted round robin
   across non-empty tiers, so higher-weight tiers receive proportionally more
   slots. Ties are broken by tier name, keeping output deterministic.
3. Each tier that still has pending work but received no slot this tick
   extends its starvation streak; tiers whose streak reaches
   ``starvation_ticks`` are reported as starved.

Drain-time estimates use integer ceiling arithmetic on the same weighted
share model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "Arrival",
    "QueueSimulationError",
    "SimulationResult",
    "TierReport",
    "TierSpec",
    "estimate_drain_ticks",
    "queue_depth",
]


class QueueSimulationError(ValueError):
    """Raised for invalid tier specs, arrivals, or simulation parameters."""


@dataclass(frozen=True, slots=True)
class TierSpec:
    """A bounded queue tier with a scheduling weight."""

    name: str
    weight: int
    capacity: int


@dataclass(frozen=True, slots=True)
class Arrival:
    """``count`` items offered to tier ``tier`` at simulation tick ``tick``."""

    tick: int
    tier: str
    count: int


@dataclass(frozen=True, slots=True)
class TierReport:
    """Per-tier outcome of a simulation, reported in tier-name order."""

    name: str
    admitted: int
    rejected: int
    served: int
    final_depth: int
    max_depth: int
    max_idle_streak: int
    starved: bool


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Outcome of :func:`queue_depth`.

    ``drained`` is True when every queue is empty at the end of the run.
    ``starved_tiers`` lists starved tier names in sorted order.
    """

    ticks_run: int
    drained: bool
    tiers: tuple[TierReport, ...]
    starved_tiers: tuple[str, ...]


def _require_int(value: Any, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueSimulationError(f"{field} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise QueueSimulationError(f"{field} must be >= {minimum}, got {value}")
    return value


def _require_name(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise QueueSimulationError(f"{field} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise QueueSimulationError(f"{field} must be a non-empty string")
    return value


def _validate_tiers(tiers: Sequence[TierSpec]) -> tuple[TierSpec, ...]:
    if isinstance(tiers, (str, bytes)) or not isinstance(tiers, Sequence):
        raise QueueSimulationError("tiers must be a sequence of TierSpec")
    if not tiers:
        raise QueueSimulationError("at least one tier is required")
    seen: set[str] = set()
    checked: list[TierSpec] = []
    for index, spec in enumerate(tiers):
        if not isinstance(spec, TierSpec):
            raise QueueSimulationError(
                f"tiers[{index}] must be a TierSpec, got {type(spec).__name__}"
            )
        name = _require_name(spec.name, f"tiers[{index}].name")
        if name in seen:
            raise QueueSimulationError(f"duplicate tier name: {name!r}")
        seen.add(name)
        _require_int(spec.weight, f"tier {name!r} weight", 1)
        _require_int(spec.capacity, f"tier {name!r} capacity", 1)
        checked.append(spec)
    return tuple(checked)


def _validate_arrivals(
    arrivals: Sequence[Arrival], known: Mapping[str, TierSpec]
) -> tuple[Arrival, ...]:
    if isinstance(arrivals, (str, bytes)) or not isinstance(arrivals, Sequence):
        raise QueueSimulationError("arrivals must be a sequence of Arrival")
    checked: list[Arrival] = []
    for index, arrival in enumerate(arrivals):
        if not isinstance(arrival, Arrival):
            raise QueueSimulationError(
                f"arrivals[{index}] must be an Arrival, got {type(arrival).__name__}"
            )
        _require_int(arrival.tick, f"arrivals[{index}].tick", 0)
        _require_int(arrival.count, f"arrivals[{index}].count", 0)
        tier = _require_name(arrival.tier, f"arrivals[{index}].tier")
        if tier not in known:
            raise QueueSimulationError(f"arrivals[{index}] references unknown tier {tier!r}")
        checked.append(arrival)
    return tuple(checked)


def queue_depth(
    tiers: Sequence[TierSpec],
    arrivals: Sequence[Arrival] = (),
    *,
    workers: int,
    starvation_ticks: int,
) -> SimulationResult:
    """Simulate bounded weighted multi-tier queues served by ``workers`` slots.

    The run lasts until all arrivals have been offered and every queue is
    empty. Because each tick with pending work serves at least one item, the
    run always terminates.
    """
    specs = _validate_tiers(tiers)
    _require_int(workers, "workers", 1)
    _require_int(starvation_ticks, "starvation_ticks", 1)
    by_name = {spec.name: spec for spec in specs}
    events = _validate_arrivals(arrivals, by_name)

    names = sorted(by_name)
    offered: dict[int, dict[str, int]] = {}
    for event in events:
        per_tick = offered.setdefault(event.tick, {})
        per_tick[event.tier] = per_tick.get(event.tier, 0) + event.count
    last_arrival_tick = max(offered) if offered else -1

    depth = {name: 0 for name in names}
    admitted = dict.fromkeys(names, 0)
    rejected = dict.fromkeys(names, 0)
    served = dict.fromkeys(names, 0)
    max_depth = dict.fromkeys(names, 0)
    idle_streak = dict.fromkeys(names, 0)
    max_streak = dict.fromkeys(names, 0)
    credit = dict.fromkeys(names, 0)

    tick = 0
    while tick <= last_arrival_tick or any(depth.values()):
        for name, count in offered.get(tick, {}).items():
            accepted = min(count, by_name[name].capacity - depth[name])
            depth[name] += accepted
            admitted[name] += accepted
            rejected[name] += count - accepted
            max_depth[name] = max(max_depth[name], depth[name])

        served_this_tick = dict.fromkeys(names, 0)
        for _ in range(workers):
            active = [n for n in names if depth[n] > 0]
            if not active:
                break
            total = sum(by_name[n].weight for n in active)
            for n in active:
                credit[n] += by_name[n].weight
            chosen = max(active, key=lambda n: (credit[n], -names.index(n)))
            credit[chosen] -= total
            depth[chosen] -= 1
            served[chosen] += 1
            served_this_tick[chosen] += 1

        for n in names:
            if depth[n] > 0 and served_this_tick[n] == 0:
                idle_streak[n] += 1
                max_streak[n] = max(max_streak[n], idle_streak[n])
            else:
                idle_streak[n] = 0
        tick += 1

    reports = tuple(
        TierReport(
            name=n,
            admitted=admitted[n],
            rejected=rejected[n],
            served=served[n],
            final_depth=depth[n],
            max_depth=max_depth[n],
            max_idle_streak=max_streak[n],
            starved=max_streak[n] >= starvation_ticks,
        )
        for n in names
    )
    return SimulationResult(
        ticks_run=tick,
        drained=not any(depth.values()),
        tiers=reports,
        starved_tiers=tuple(r.name for r in reports if r.starved),
    )


def estimate_drain_ticks(depth: int, weight: int, total_weight: int, workers: int) -> int:
    """Ticks needed to drain ``depth`` items for a tier of ``weight``.

    The tier's long-run service share is ``workers * weight / total_weight``
    slots per tick. The result is the exact ceiling of
    ``depth * total_weight / (workers * weight)`` using integer arithmetic.
    """
    _require_int(depth, "depth", 0)
    _require_int(weight, "weight", 1)
    _require_int(total_weight, "total_weight", 1)
    _require_int(workers, "workers", 1)
    if weight > total_weight:
        raise QueueSimulationError(
            f"weight ({weight}) must not exceed total_weight ({total_weight})"
        )
    if depth == 0:
        return 0
    numerator = depth * total_weight
    denominator = workers * weight
    return -(-numerator // denominator)
