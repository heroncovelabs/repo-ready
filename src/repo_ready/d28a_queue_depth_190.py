"""Bounded multi-tier worker queue simulation (variant d28a-190).

Pure, stdlib-only and deterministic: no I/O, no clocks, no randomness.

Model
-----
* A ``QueueTier`` is one bounded queue with a current ``depth``, a
  ``capacity`` it can never exceed, and a priority ``weight``.
* ``simulate`` runs discrete ticks. On every tick the available workers are
  split across the tiers that still hold work, in proportion to their weights
  (largest-remainder rounding, ties broken by higher weight then name). A
  worker processes ``rate`` items per tick. Workers a tier cannot use are
  handed to the remaining tiers, so no worker idles while work is waiting.
* A tier is *starved* when it holds work but receives no worker for
  ``starvation_threshold`` or more consecutive ticks.
* ``estimate_drain_ticks`` gives the closed-form lower bound for one tier.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "QueueDepthError",
    "QueueTier",
    "TierReport",
    "SimulationReport",
    "parse_tier",
    "estimate_drain_ticks",
    "simulate",
]

_TIER_KEYS = frozenset({"name", "depth", "weight", "capacity"})


class QueueDepthError(ValueError):
    """Raised for invalid queue descriptions or simulation parameters."""


@dataclass(frozen=True)
class QueueTier:
    """One bounded queue tier.

    name: non-empty identifier, unique within a simulation.
    depth: items currently queued (>= 0).
    weight: priority weight (>= 1); larger means a bigger share of workers.
    capacity: maximum items the queue may hold (>= 1, >= depth).
    """

    name: str
    depth: int
    weight: int
    capacity: int

    def __post_init__(self) -> None:
        _validate_name(self.name)
        _require_int("depth", self.depth, minimum=0, owner=self.name)
        _require_int("weight", self.weight, minimum=1, owner=self.name)
        _require_int("capacity", self.capacity, minimum=1, owner=self.name)
        if self.depth > self.capacity:
            raise QueueDepthError(
                f"tier {self.name!r}: depth {self.depth} exceeds capacity {self.capacity}"
            )


@dataclass(frozen=True)
class TierReport:
    """Outcome of a simulation for one tier."""

    name: str
    weight: int
    initial_depth: int
    processed: int
    remaining: int
    drain_tick: int | None  # tick on which the tier emptied; 0 if empty at start; None if not drained
    max_wait_ticks: int  # longest run of consecutive ticks holding work with no worker
    starved: bool


@dataclass(frozen=True)
class SimulationReport:
    """Outcome of a full simulation. ``tiers`` is ordered by (-weight, name)."""

    tiers: tuple[TierReport, ...]
    workers: int
    rate: int
    total_ticks: int
    drained: bool
    starved_tiers: tuple[str, ...]


def _validate_name(name: Any) -> None:
    if not isinstance(name, str):
        raise QueueDepthError(f"tier name must be a str, got {type(name).__name__}")
    if not name.strip():
        raise QueueDepthError("tier name must be a non-empty string")


def _require_int(field: str, value: Any, *, minimum: int, owner: str | None = None) -> None:
    where = f"tier {owner!r}: " if owner is not None else ""
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{where}{field} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise QueueDepthError(f"{where}{field} must be >= {minimum}, got {value}")


def parse_tier(record: Mapping[str, Any]) -> QueueTier:
    """Build a ``QueueTier`` from a mapping, rejecting missing or unknown keys."""
    if not isinstance(record, Mapping):
        raise QueueDepthError(f"tier record must be a mapping, got {type(record).__name__}")
    keys = set(record.keys())
    missing = sorted(_TIER_KEYS - keys)
    if missing:
        raise QueueDepthError(f"tier record missing keys: {', '.join(missing)}")
    unknown = sorted(str(k) for k in keys - _TIER_KEYS)
    if unknown:
        raise QueueDepthError(f"tier record has unknown keys: {', '.join(unknown)}")
    return QueueTier(
        name=record["name"],
        depth=record["depth"],
        weight=record["weight"],
        capacity=record["capacity"],
    )


def estimate_drain_ticks(depth: int, workers: int, rate: int = 1) -> int:
    """Ticks needed to empty ``depth`` items with ``workers`` workers at ``rate`` items each per tick.

    Returns 0 for an empty queue. Raises ``QueueDepthError`` when work exists but
    no worker is available, since the drain time is then unbounded.
    """
    _require_int("depth", depth, minimum=0)
    _require_int("workers", workers, minimum=0)
    _require_int("rate", rate, minimum=1)
    if depth == 0:
        return 0
    if workers == 0:
        raise QueueDepthError("cannot estimate drain time with zero workers and pending items")
    capacity_per_tick = workers * rate
    return -(-depth // capacity_per_tick)


def _allocate(needy: list[dict[str, Any]], workers: int) -> dict[str, int]:
    """Split ``workers`` across tiers in ``needy`` by weight, capped by each tier's need."""
    grants = {t["name"]: 0 for t in needy}
    pool = workers
    active = [t for t in needy if t["need"] > 0]
    while pool > 0 and active:
        total_weight = sum(t["weight"] for t in active)
        floors: dict[str, int] = {}
        fractions: list[tuple[int, int, str]] = []
        for t in active:
            quota = pool * t["weight"]
            floors[t["name"]] = quota // total_weight
            fractions.append((quota % total_weight, t["weight"], t["name"]))
        leftover = pool - sum(floors.values())
        # Largest remainder first; ties go to the heavier tier, then by name.
        fractions.sort(key=lambda f: (-f[0], -f[1], f[2]))
        bonus = {name: 0 for _, _, name in fractions}
        for _, _, name in fractions[:leftover]:
            bonus[name] = 1
        granted_this_round = 0
        for t in active:
            give = min(floors[t["name"]] + bonus[t["name"]], t["need"])
            grants[t["name"]] += give
            t["need"] -= give
            granted_this_round += give
        pool -= granted_this_round
        active = [t for t in active if t["need"] > 0]
        if granted_this_round == 0:  # defensive: cannot happen while active and pool > 0
            break
    return grants


def simulate(
    tiers: Sequence[QueueTier],
    workers: int,
    *,
    rate: int = 1,
    starvation_threshold: int = 3,
    max_ticks: int = 10_000,
) -> SimulationReport:
    """Simulate draining ``tiers`` with ``workers`` shared workers.

    Stops when every tier is empty or after ``max_ticks`` ticks, whichever is first.
    With ``workers == 0`` and pending work nothing drains and every non-empty tier
    is reported as starved once the threshold is reached.
    """
    if isinstance(tiers, (str, bytes)) or not isinstance(tiers, Sequence):
        raise QueueDepthError("tiers must be a sequence of QueueTier")
    for index, tier in enumerate(tiers):
        if not isinstance(tier, QueueTier):
            raise QueueDepthError(
                f"tiers[{index}] must be a QueueTier, got {type(tier).__name__}"
            )
    names = [t.name for t in tiers]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise QueueDepthError(f"duplicate tier names: {', '.join(duplicates)}")
    _require_int("workers", workers, minimum=0)
    _require_int("rate", rate, minimum=1)
    _require_int("starvation_threshold", starvation_threshold, minimum=1)
    _require_int("max_ticks", max_ticks, minimum=1)

    ordered = sorted(tiers, key=lambda t: (-t.weight, t.name))
    state = {
        t.name: {
            "name": t.name,
            "weight": t.weight,
            "initial": t.depth,
            "remaining": t.depth,
            "processed": 0,
            "drain_tick": 0 if t.depth == 0 else None,
            "wait": 0,
            "max_wait": 0,
        }
        for t in ordered
    }

    tick = 0
    while tick < max_ticks and any(s["remaining"] > 0 for s in state.values()):
        tick += 1
        needy = [
            {
                "name": s["name"],
                "weight": s["weight"],
                "need": -(-s["remaining"] // rate),  # workers that could be fully used
            }
            for s in state.values()
            if s["remaining"] > 0
        ]
        grants = _allocate(needy, workers)
        for s in state.values():
            if s["remaining"] == 0:
                continue
            granted = grants.get(s["name"], 0)
            if granted == 0:
                s["wait"] += 1
                s["max_wait"] = max(s["max_wait"], s["wait"])
                continue
            s["wait"] = 0
            done = min(s["remaining"], granted * rate)
            s["remaining"] -= done
            s["processed"] += done
            if s["remaining"] == 0:
                s["drain_tick"] = tick

    reports = tuple(
        TierReport(
            name=s["name"],
            weight=s["weight"],
            initial_depth=s["initial"],
            processed=s["processed"],
            remaining=s["remaining"],
            drain_tick=s["drain_tick"],
            max_wait_ticks=s["max_wait"],
            starved=s["max_wait"] >= starvation_threshold,
        )
        for s in state.values()
    )
    return SimulationReport(
        tiers=reports,
        workers=workers,
        rate=rate,
        total_ticks=tick,
        drained=all(r.remaining == 0 for r in reports),
        starved_tiers=tuple(r.name for r in reports if r.starved),
    )

