"""Bounded multi-tier worker queue simulation (variant d28a-200).

:func:`queue_depth` reports, for each tier, how many items were enqueued, how
many fit within the tier's capacity, and how many overflowed.
:func:`simulate_drain` drains those queues tick by tick under a fixed service
budget shared by weight, and reports per-tier drain ticks, the longest wait
while work was pending, and whether the tier was starved.

Allocation rule (per tick, integer arithmetic only): the budget is split
across tiers that still have pending work in proportion to their weights
(floor shares), and any leftover units are handed out one at a time in
priority order (highest weight first, then name).  Shares are capped by each
tier's pending work and unused budget is redistributed until it runs out or
no work remains.  Because every tick serves at least one item while work is
pending, a simulation always terminates.

The module is pure: it uses only the standard library and has no side effects.
Results are ordered deterministically by ``(-weight, name)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_STARVATION_TICKS",
    "QueueDepthError",
    "SimulationReport",
    "TierDepth",
    "TierReport",
    "TierSpec",
    "queue_depth",
    "simulate_drain",
]

DEFAULT_STARVATION_TICKS = 3


class QueueDepthError(ValueError):
    """Raised when queue specs, enqueue counts or simulation parameters are invalid."""


@dataclass(frozen=True)
class TierSpec:
    """A bounded queue tier.

    ``weight`` is the priority weight (>= 1); ``capacity`` is the maximum number
    of items the tier can hold (>= 1).
    """

    name: str
    weight: int
    capacity: int

    def __post_init__(self) -> None:
        _check_name(self.name, "tier name")
        _check_int(self.weight, f"weight of tier {self.name!r}", minimum=1)
        _check_int(self.capacity, f"capacity of tier {self.name!r}", minimum=1)


@dataclass(frozen=True)
class TierDepth:
    """Depth snapshot for one tier: items accepted, items dropped on overflow."""

    name: str
    weight: int
    capacity: int
    enqueued: int
    depth: int
    dropped: int


@dataclass(frozen=True)
class TierReport:
    """Drain simulation outcome for one tier.

    ``drain_tick`` is the 1-based tick on which the tier's last item was served
    (``0`` when the tier started empty).  ``max_wait_ticks`` is the longest run
    of consecutive ticks during which the tier had pending work but was served
    nothing.  ``starved`` is true when that run reaches the starvation threshold.
    """

    name: str
    weight: int
    depth: int
    dropped: int
    served: int
    drain_tick: int
    max_wait_ticks: int
    starved: bool


@dataclass(frozen=True)
class SimulationReport:
    """Result of :func:`simulate_drain`."""

    tiers: tuple[TierReport, ...]
    total_ticks: int
    starved: tuple[str, ...]


def _check_name(value: object, what: str) -> None:
    if not isinstance(value, str):
        raise QueueDepthError(f"{what} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise QueueDepthError(f"{what} must be a non-empty string")


def _check_int(value: object, what: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{what} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise QueueDepthError(f"{what} must be >= {minimum}, got {value}")


def _sort_key(spec: TierSpec) -> tuple[int, str]:
    return (-spec.weight, spec.name)


def _validate_specs(specs: Sequence[TierSpec]) -> tuple[TierSpec, ...]:
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence):
        raise QueueDepthError("specs must be a sequence of TierSpec")
    seen: set[str] = set()
    for spec in specs:
        if not isinstance(spec, TierSpec):
            raise QueueDepthError(f"every spec must be a TierSpec, got {type(spec).__name__}")
        if spec.name in seen:
            raise QueueDepthError(f"duplicate tier name {spec.name!r}")
        seen.add(spec.name)
    return tuple(sorted(specs, key=_sort_key))


def _validate_enqueued(enqueued: Mapping[str, int], known: set[str]) -> dict[str, int]:
    if not isinstance(enqueued, Mapping):
        raise QueueDepthError("enqueued must be a mapping of tier name to count")
    out: dict[str, int] = {}
    for key, count in enqueued.items():
        _check_name(key, "enqueued tier name")
        if key not in known:
            raise QueueDepthError(f"enqueued refers to unknown tier {key!r}")
        _check_int(count, f"enqueued count for tier {key!r}", minimum=0)
        out[key] = count
    return out


def queue_depth(
    specs: Sequence[TierSpec], enqueued: Mapping[str, int]
) -> tuple[TierDepth, ...]:
    """Return the depth snapshot of every tier, ordered by ``(-weight, name)``.

    ``enqueued`` maps tier names to the number of items offered to that tier;
    tiers absent from it are empty.  Items beyond ``capacity`` are counted as
    ``dropped``.  Unknown tier names, non-int or negative counts raise
    :class:`QueueDepthError`.
    """
    ordered = _validate_specs(specs)
    counts = _validate_enqueued(enqueued, {s.name for s in ordered})
    result = []
    for spec in ordered:
        offered = counts.get(spec.name, 0)
        depth = min(offered, spec.capacity)
        result.append(
            TierDepth(
                name=spec.name,
                weight=spec.weight,
                capacity=spec.capacity,
                enqueued=offered,
                depth=depth,
                dropped=offered - depth,
            )
        )
    return tuple(result)


def _allocate(pending: list[int], weights: list[int], budget: int) -> list[int]:
    """Split ``budget`` across tiers by weight, capped by pending work.

    ``pending`` and ``weights`` are in priority order.  Returns served counts.
    """
    served = [0] * len(pending)
    remaining = budget
    while remaining > 0:
        active = [i for i, p in enumerate(pending) if p - served[i] > 0]
        if not active:
            break
        total_weight = sum(weights[i] for i in active)
        progressed = False
        # Proportional floor shares first.
        for i in active:
            share = remaining * weights[i] // total_weight
            take = min(share, pending[i] - served[i])
            if take:
                served[i] += take
                progressed = True
        remaining = budget - sum(served)
        if remaining <= 0:
            break
        # Leftover units go one at a time in priority order.
        for i in active:
            if remaining <= 0:
                break
            if pending[i] - served[i] > 0:
                served[i] += 1
                remaining -= 1
                progressed = True
        if not progressed:  # pragma: no cover - defensive, cannot happen
            break
    return served


def simulate_drain(
    specs: Sequence[TierSpec],
    enqueued: Mapping[str, int],
    service_per_tick: int,
    *,
    starvation_ticks: int = DEFAULT_STARVATION_TICKS,
) -> SimulationReport:
    """Drain the bounded tiers with ``service_per_tick`` items served per tick.

    A tier is reported ``starved`` when it had pending work for at least
    ``starvation_ticks`` consecutive ticks without being served.
    """
    _check_int(service_per_tick, "service_per_tick", minimum=1)
    _check_int(starvation_ticks, "starvation_ticks", minimum=1)
    snapshot = queue_depth(specs, enqueued)

    names = [t.name for t in snapshot]
    pending = [t.depth for t in snapshot]
    weights = [t.weight for t in snapshot]
    served_total = [0] * len(snapshot)
    drain_tick = [0] * len(snapshot)
    wait_run = [0] * len(snapshot)
    max_wait = [0] * len(snapshot)

    tick = 0
    while any(pending):
        tick += 1
        served = _allocate(pending, weights, service_per_tick)
        for i, count in enumerate(served):
            if pending[i] > 0 and count == 0:
                wait_run[i] += 1
                max_wait[i] = max(max_wait[i], wait_run[i])
            else:
                wait_run[i] = 0
            pending[i] -= count
            served_total[i] += count
            if count and pending[i] == 0:
                drain_tick[i] = tick

    reports = []
    for i, t in enumerate(snapshot):
        reports.append(
            TierReport(
                name=names[i],
                weight=t.weight,
                depth=t.depth,
                dropped=t.dropped,
                served=served_total[i],
                drain_tick=drain_tick[i],
                max_wait_ticks=max_wait[i],
                starved=max_wait[i] >= starvation_ticks,
            )
        )
    return SimulationReport(
        tiers=tuple(reports),
        total_ticks=tick,
        starved=tuple(r.name for r in reports if r.starved),
    )
