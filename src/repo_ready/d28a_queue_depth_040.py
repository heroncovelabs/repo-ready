"""Deterministic simulation of bounded multi-tier worker queues (variant d28a-040).

A queue system is a collection of tiers.  Each tier has a unique non-empty
``name``, a positive integer ``weight`` (its share of service), a positive
integer ``capacity`` (the bound on its queue) and a current ``depth``
(``0 <= depth <= capacity``).  Tiers may be given either as :class:`QueueTier`
instances or as mappings with the keys ``name``, ``weight``, ``capacity`` and
an optional ``depth`` (defaults to ``0``).

``queue_depth`` drains the tiers with ``service_rate`` items per tick using a
smooth weighted round-robin: every tick serves exactly ``service_rate`` items
(or fewer if everything is empty) and each item goes to the non-empty tier
with the highest accumulated credit.  Ties are broken by tier name, so the
result does not depend on input ordering.  A tier is *starved* when it has
pending items at the start of ``starvation_ticks`` or more consecutive ticks
without receiving any service.

The module is pure: it performs no I/O, keeps no global state and has no
third-party dependencies.  Malformed input raises :class:`QueueDepthError`
with a message naming the offending field; input values are not echoed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Union

DEFAULT_STARVATION_TICKS = 3
DEFAULT_MAX_TICKS = 100_000


class QueueDepthError(ValueError):
    """Raised when queue tiers or simulation parameters are invalid."""


@dataclass(frozen=True)
class QueueTier:
    """One worker tier: its service weight, queue bound and current depth."""

    name: str
    weight: int
    capacity: int
    depth: int = 0

    def __post_init__(self) -> None:
        _check_name(self.name, "tier name")
        _check_positive_int(self.weight, "weight")
        _check_positive_int(self.capacity, "capacity")
        _check_depth(self.depth, self.capacity)


@dataclass(frozen=True)
class TierReport:
    """Outcome of the simulation for one tier."""

    name: str
    weight: int
    capacity: int
    initial_depth: int
    served: int
    remaining: int
    drained_tick: int | None
    max_starvation_ticks: int
    starved: bool


@dataclass(frozen=True)
class QueueSimulation:
    """Full simulation result.  ``tiers`` is always sorted by tier name."""

    tiers: tuple[TierReport, ...]
    service_rate: int
    starvation_ticks: int
    total_depth: int
    estimated_drain_ticks: int
    ticks: int
    drained: bool
    drain_ticks: int | None
    starved_tiers: tuple[str, ...]


TierInput = Union[QueueTier, Mapping[str, Any]]


def queue_depth(
    tiers: Iterable[TierInput],
    service_rate: int,
    *,
    starvation_ticks: int = DEFAULT_STARVATION_TICKS,
    max_ticks: int = DEFAULT_MAX_TICKS,
) -> QueueSimulation:
    """Simulate draining ``tiers`` at ``service_rate`` items per tick.

    Returns a :class:`QueueSimulation`.  An empty ``tiers`` iterable yields an
    empty, already-drained simulation.  If the queues are not empty after
    ``max_ticks`` ticks, ``drained`` is ``False`` and ``drain_ticks`` is
    ``None``; the per-tier ``remaining`` counts show what is left.
    """
    parsed = _parse_tiers(tiers)
    _check_positive_int(service_rate, "service_rate")
    _check_positive_int(starvation_ticks, "starvation_ticks")
    _check_non_negative_int(max_ticks, "max_ticks")

    total = sum(t.depth for t in parsed)
    estimated = -(-total // service_rate)  # ceiling division

    depth = {t.name: t.depth for t in parsed}
    weight = {t.name: t.weight for t in parsed}
    credit = {t.name: 0 for t in parsed}
    served = {t.name: 0 for t in parsed}
    streak = {t.name: 0 for t in parsed}
    max_streak = {t.name: 0 for t in parsed}
    drained_tick: dict[str, int | None] = {
        t.name: (0 if t.depth == 0 else None) for t in parsed
    }
    order = sorted(depth)  # deterministic tie-break order

    tick = 0
    while tick < max_ticks and any(depth[n] > 0 for n in order):
        tick += 1
        waiting = [n for n in order if depth[n] > 0]
        served_this_tick = {n: 0 for n in order}
        budget = service_rate
        while budget > 0 and any(depth[n] > 0 for n in order):
            active = [n for n in order if depth[n] > 0]
            total_weight = sum(weight[n] for n in active)
            for n in active:
                credit[n] += weight[n]
            chosen = active[0]
            for n in active[1:]:
                if credit[n] > credit[chosen]:
                    chosen = n
            credit[chosen] -= total_weight
            depth[chosen] -= 1
            served[chosen] += 1
            served_this_tick[chosen] += 1
            budget -= 1
            if depth[chosen] == 0:
                drained_tick[chosen] = tick
        for n in waiting:
            if served_this_tick[n] == 0:
                streak[n] += 1
                max_streak[n] = max(max_streak[n], streak[n])
            else:
                streak[n] = 0
        for n in order:
            if depth[n] == 0:
                credit[n] = 0

    drained = all(depth[n] == 0 for n in order)
    reports = tuple(
        TierReport(
            name=t.name,
            weight=t.weight,
            capacity=t.capacity,
            initial_depth=t.depth,
            served=served[t.name],
            remaining=depth[t.name],
            drained_tick=drained_tick[t.name],
            max_starvation_ticks=max_streak[t.name],
            starved=max_streak[t.name] >= starvation_ticks,
        )
        for t in sorted(parsed, key=lambda t: t.name)
    )
    return QueueSimulation(
        tiers=reports,
        service_rate=service_rate,
        starvation_ticks=starvation_ticks,
        total_depth=total,
        estimated_drain_ticks=estimated,
        ticks=tick,
        drained=drained,
        drain_ticks=tick if drained else None,
        starved_tiers=tuple(r.name for r in reports if r.starved),
    )


def _parse_tiers(tiers: object) -> list[QueueTier]:
    if isinstance(tiers, (str, bytes, Mapping)) or not isinstance(tiers, Iterable):
        raise QueueDepthError("tiers must be an iterable of tier records")
    parsed: list[QueueTier] = []
    seen: set[str] = set()
    for index, record in enumerate(tiers):
        tier = _coerce_tier(record, index)
        if tier.name in seen:
            raise QueueDepthError(f"duplicate tier name at index {index}")
        seen.add(tier.name)
        parsed.append(tier)
    return parsed


def _coerce_tier(record: object, index: int) -> QueueTier:
    if isinstance(record, QueueTier):
        return record
    if not isinstance(record, Mapping):
        raise QueueDepthError(f"tier record at index {index} must be a QueueTier or mapping")
    allowed = {"name", "weight", "capacity", "depth"}
    unknown = set(record) - allowed
    if unknown:
        raise QueueDepthError(f"tier record at index {index} has unknown fields")
    missing = {"name", "weight", "capacity"} - set(record)
    if missing:
        raise QueueDepthError(
            f"tier record at index {index} is missing fields: {', '.join(sorted(missing))}"
        )
    return QueueTier(
        name=record["name"],
        weight=record["weight"],
        capacity=record["capacity"],
        depth=record.get("depth", 0),
    )


def _check_name(value: object, field: str) -> None:
    if not isinstance(value, str):
        raise QueueDepthError(f"{field} must be a string")
    if not value.strip():
        raise QueueDepthError(f"{field} must be non-empty")


def _check_positive_int(value: object, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{field} must be an integer")
    if value < 1:
        raise QueueDepthError(f"{field} must be at least 1")


def _check_non_negative_int(value: object, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{field} must be an integer")
    if value < 0:
        raise QueueDepthError(f"{field} must be non-negative")


def _check_depth(depth: object, capacity: int) -> None:
    if isinstance(depth, bool) or not isinstance(depth, int):
        raise QueueDepthError("depth must be an integer")
    if depth < 0:
        raise QueueDepthError("depth must be non-negative")
    if depth > capacity:
        raise QueueDepthError("depth must not exceed capacity")
