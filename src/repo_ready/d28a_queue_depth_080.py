"""Bounded multi-tier worker queue utilities (variant d28a-080).

Model
-----
Work is split into named *tiers*.  Each :class:`TierSpec` has a bounded
``capacity`` (maximum pending jobs) and an integer ``weight`` (priority share).
A pool of ``workers`` serves one unit of work per worker per tick.

Service uses deterministic stride scheduling: every tier carries a virtual
``pass`` value that advances by ``1 / weight`` each time the tier is served,
and the non-empty tier with the lowest ``(pass, name)`` is served next.  Over
time tier ``i`` therefore receives a share of service proportional to
``weight_i``.  Exact :class:`fractions.Fraction` arithmetic keeps the result
reproducible.

Public API
----------
* :func:`queue_depth` - per-tier depth snapshot with utilisation.
* :func:`estimate_drain_ticks` - ticks needed to empty given pending depths.
* :func:`simulate_queues` - run arrivals through bounded queues and report
  drops, completions and starvation.

Every input is validated; malformed input raises :class:`QueueModelError`
(a :class:`ValueError`).  Output sequences are sorted by tier name.  The
module uses only the Python standard library and has no side effects.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Arrival",
    "DrainEstimate",
    "QueueDepth",
    "QueueModelError",
    "SimulationResult",
    "TierReport",
    "TierSpec",
    "estimate_drain_ticks",
    "queue_depth",
    "simulate_queues",
]


class QueueModelError(ValueError):
    """Raised when queue inputs are malformed or inconsistent."""


@dataclass(frozen=True)
class TierSpec:
    """A bounded priority tier.

    ``capacity`` is the maximum number of pending jobs; ``weight`` is the
    relative priority share (higher means more service).
    """

    name: str
    capacity: int
    weight: int = 1


@dataclass(frozen=True)
class Arrival:
    """One unit of work entering ``tier`` at ``tick`` (tick >= 0)."""

    tier: str
    tick: int


@dataclass(frozen=True)
class QueueDepth:
    """Depth snapshot for one tier."""

    tier: str
    depth: int
    capacity: int
    utilization: Fraction
    full: bool


@dataclass(frozen=True)
class DrainEstimate:
    """Estimated ticks for one tier to drain at its weighted service share."""

    tier: str
    pending: int
    estimated_ticks: int


@dataclass(frozen=True)
class TierReport:
    """Outcome of :func:`simulate_queues` for one tier.

    ``max_starvation_streak`` is the longest run of consecutive ticks in which
    the tier had pending work but received no service.  ``starved`` is true
    when that streak reached the configured threshold.
    """

    tier: str
    accepted: int
    dropped: int
    completed: int
    max_depth: int
    max_starvation_streak: int
    starved: bool


@dataclass(frozen=True)
class SimulationResult:
    """Full simulation outcome; tier reports are sorted by tier name."""

    ticks: int
    tiers: tuple[TierReport, ...]

    @property
    def starved_tiers(self) -> tuple[str, ...]:
        return tuple(report.tier for report in self.tiers if report.starved)


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _check_int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueModelError(f"{label} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise QueueModelError(f"{label} must be >= {minimum}, got {value}")
    return value


def _check_name(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise QueueModelError(f"{label} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise QueueModelError(f"{label} must be a non-empty string")
    return value


def _validate_tiers(tiers: Sequence[TierSpec]) -> dict[str, TierSpec]:
    if isinstance(tiers, (str, bytes)) or not isinstance(tiers, Sequence):
        raise QueueModelError("tiers must be a sequence of TierSpec")
    if not tiers:
        raise QueueModelError("at least one tier is required")
    by_name: dict[str, TierSpec] = {}
    for spec in tiers:
        if not isinstance(spec, TierSpec):
            raise QueueModelError(f"tier entries must be TierSpec, got {type(spec).__name__}")
        name = _check_name(spec.name, "tier name")
        if name in by_name:
            raise QueueModelError(f"duplicate tier name: {name!r}")
        _check_int(spec.capacity, f"capacity of tier {name!r}", 1)
        _check_int(spec.weight, f"weight of tier {name!r}", 1)
        by_name[name] = spec
    return by_name


def _sorted_specs(by_name: Mapping[str, TierSpec]) -> list[TierSpec]:
    return [by_name[name] for name in sorted(by_name)]


# ---------------------------------------------------------------------------
# public functions
# ---------------------------------------------------------------------------


def queue_depth(tiers: Sequence[TierSpec], pending: Mapping[str, int]) -> tuple[QueueDepth, ...]:
    """Snapshot per-tier depth and utilisation.

    ``pending`` maps tier name to current depth; tiers absent from it have
    depth 0.  Unknown tier names and depths above capacity are rejected.
    """
    by_name = _validate_tiers(tiers)
    if not isinstance(pending, Mapping):
        raise QueueModelError("pending must be a mapping of tier name to depth")
    for name, depth in pending.items():
        _check_name(name, "pending tier name")
        if name not in by_name:
            raise QueueModelError(f"pending refers to unknown tier: {name!r}")
        _check_int(depth, f"depth of tier {name!r}", 0)
        if depth > by_name[name].capacity:
            raise QueueModelError(
                f"depth {depth} exceeds capacity {by_name[name].capacity} of tier {name!r}"
            )
    snapshots = []
    for spec in _sorted_specs(by_name):
        depth = pending.get(spec.name, 0)
        snapshots.append(
            QueueDepth(
                tier=spec.name,
                depth=depth,
                capacity=spec.capacity,
                utilization=Fraction(depth, spec.capacity),
                full=depth == spec.capacity,
            )
        )
    return tuple(snapshots)


def estimate_drain_ticks(
    tiers: Sequence[TierSpec], pending: Mapping[str, int], workers: int
) -> tuple[DrainEstimate, ...]:
    """Estimate ticks for each tier to drain under weighted sharing.

    Only tiers with pending work share the workers.  A tier with weight ``w``
    among total active weight ``W`` receives ``workers * w / W`` units per tick,
    so its estimate is ``ceil(pending * W / (workers * w))``.  Empty tiers
    estimate 0 ticks.
    """
    by_name = _validate_tiers(tiers)
    _check_int(workers, "workers", 1)
    snapshot = queue_depth(tiers, pending)
    active_weight = sum(by_name[s.tier].weight for s in snapshot if s.depth > 0)
    estimates = []
    for item in snapshot:
        weight = by_name[item.tier].weight
        if item.depth == 0:
            ticks = 0
        else:
            numerator = item.depth * active_weight
            denominator = workers * weight
            ticks = -(-numerator // denominator)
        estimates.append(DrainEstimate(tier=item.tier, pending=item.depth, estimated_ticks=ticks))
    return tuple(estimates)


def _validate_arrivals(arrivals: Sequence[Arrival], by_name: Mapping[str, TierSpec]) -> list[Arrival]:
    if isinstance(arrivals, (str, bytes)) or not isinstance(arrivals, Sequence):
        raise QueueModelError("arrivals must be a sequence of Arrival")
    checked = []
    for item in arrivals:
        if not isinstance(item, Arrival):
            raise QueueModelError(f"arrival entries must be Arrival, got {type(item).__name__}")
        _check_name(item.tier, "arrival tier")
        if item.tier not in by_name:
            raise QueueModelError(f"arrival refers to unknown tier: {item.tier!r}")
        _check_int(item.tick, f"arrival tick for tier {item.tier!r}", 0)
        checked.append(item)
    # Stable sort: arrivals at the same tick keep their submitted order.
    checked.sort(key=lambda a: a.tick)
    return checked


def simulate_queues(
    tiers: Sequence[TierSpec],
    arrivals: Sequence[Arrival],
    workers: int = 1,
    starvation_threshold: int = 3,
) -> SimulationResult:
    """Run arrivals through bounded weighted queues.

    Each tick: arrivals scheduled for that tick are admitted (dropped if the
    tier is at capacity), then up to ``workers`` units of service are given by
    stride scheduling over non-empty tiers.  The simulation ends once every
    arrival has been processed and all queues are empty.

    A tier is starved on a tick when it has pending work but receives no
    service; it is flagged ``starved`` once such a streak reaches
    ``starvation_threshold`` ticks.
    """
    by_name = _validate_tiers(tiers)
    _check_int(workers, "workers", 1)
    _check_int(starvation_threshold, "starvation_threshold", 1)
    ordered = _validate_arrivals(arrivals, by_name)

    names = sorted(by_name)
    depth = {n: 0 for n in names}
    passes = {n: Fraction(0) for n in names}
    virtual_time = Fraction(0)
    accepted = {n: 0 for n in names}
    dropped = {n: 0 for n in names}
    completed = {n: 0 for n in names}
    max_depth = {n: 0 for n in names}
    streak = {n: 0 for n in names}
    max_streak = {n: 0 for n in names}

    cursor = 0
    tick = 0
    total = len(ordered)
    while cursor < total or any(depth.values()):
        # 1. admit arrivals due at this tick
        while cursor < total and ordered[cursor].tick <= tick:
            name = ordered[cursor].tier
            cursor += 1
            if depth[name] >= by_name[name].capacity:
                dropped[name] += 1
                continue
            if depth[name] == 0:
                # A tier re-entering service must not bank unused share.
                passes[name] = max(passes[name], virtual_time)
            depth[name] += 1
            accepted[name] += 1
            max_depth[name] = max(max_depth[name], depth[name])

        # 2. serve up to `workers` units by stride scheduling
        waiting = {n: depth[n] > 0 for n in names}
        served = {n: 0 for n in names}
        for _ in range(workers):
            active = [n for n in names if depth[n] > 0]
            if not active:
                break
            chosen = min(active, key=lambda n: (passes[n], n))
            virtual_time = passes[chosen]
            passes[chosen] += Fraction(1, by_name[chosen].weight)
            depth[chosen] -= 1
            completed[chosen] += 1
            served[chosen] += 1

        # 3. starvation accounting for this tick
        for n in names:
            if waiting[n] and served[n] == 0:
                streak[n] += 1
                max_streak[n] = max(max_streak[n], streak[n])
            else:
                streak[n] = 0
        tick += 1

    reports = tuple(
        TierReport(
            tier=n,
            accepted=accepted[n],
            dropped=dropped[n],
            completed=completed[n],
            max_depth=max_depth[n],
            max_starvation_streak=max_streak[n],
            starved=max_streak[n] >= starvation_threshold,
        )
        for n in names
    )
    return SimulationResult(ticks=tick, tiers=reports)
