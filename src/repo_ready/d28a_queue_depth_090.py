"""Deterministic simulation of bounded multi-tier worker queues (variant d28a-090).

Each tier is a bounded FIFO with a priority ``weight``, a ``capacity`` and a
current ``depth`` (number of queued items).  ``queue_depth_report`` drains all
tiers with ``workers`` service slots per round.  Slots are split across the
non-empty tiers in proportion to their weights using the largest-remainder
method (ties broken by tier name), and no tier is served beyond its remaining
depth; unused slots are redistributed to the tiers that still have work.

The report gives, per tier, the items served, the round the tier drained in
and the longest run of consecutive rounds in which it had work but received no
service (starvation).  It also gives the total number of rounds and an
estimated drain time of ``rounds * round_seconds``.

Input is validated strictly and raises ``QueueDepthError`` with a message that
names the offending field but never echoes the value.  The module is pure: it
uses only the standard library, performs no I/O and has no hidden state.  The
result does not depend on the order of the input records.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

DEFAULT_STARVATION_THRESHOLD = 3
DEFAULT_MAX_ROUNDS = 1_000_000


class QueueDepthError(ValueError):
    """Raised when queue input is malformed or the simulation is invalid."""


@dataclass(frozen=True)
class QueueTier:
    """One bounded queue tier.

    ``name`` is a non-empty string, ``weight`` an integer >= 1 (priority
    share), ``capacity`` an integer >= 1 (maximum items) and ``depth`` an
    integer in ``[0, capacity]`` (items currently queued).
    """

    name: str
    weight: int
    capacity: int
    depth: int

    def __post_init__(self) -> None:
        _check_name(self.name, "name")
        _check_int(self.weight, "weight", minimum=1)
        _check_int(self.capacity, "capacity", minimum=1)
        _check_int(self.depth, "depth", minimum=0)
        if self.depth > self.capacity:
            raise QueueDepthError(
                f"tier {self.name!r}: depth must not exceed capacity"
            )


@dataclass(frozen=True)
class TierResult:
    """Simulation outcome for one tier."""

    name: str
    weight: int
    initial_depth: int
    served: int
    drained_round: int
    max_starvation_streak: int
    starved: bool


@dataclass(frozen=True)
class DrainReport:
    """Simulation outcome for all tiers, tiers sorted by name."""

    tiers: tuple[TierResult, ...]
    rounds: int
    total_served: int
    starved_tiers: tuple[str, ...]
    estimated_drain_s: float


def tier_from_mapping(record: Any) -> QueueTier:
    """Build a ``QueueTier`` from a mapping with keys name, weight, capacity, depth."""
    if not isinstance(record, Mapping):
        raise QueueDepthError("tier record must be a mapping")
    allowed = {"name", "weight", "capacity", "depth"}
    unknown = set(record) - allowed
    if unknown:
        raise QueueDepthError(
            f"tier record has unknown fields: {sorted(map(str, unknown))}"
        )
    for key in ("name", "weight", "capacity", "depth"):
        if key not in record:
            raise QueueDepthError(f"tier record is missing field {key!r}")
    return QueueTier(
        name=record["name"],
        weight=record["weight"],
        capacity=record["capacity"],
        depth=record["depth"],
    )


def queue_depth_report(
    records: Sequence[QueueTier | Mapping[str, Any]],
    *,
    workers: int,
    round_seconds: float = 1.0,
    starvation_threshold: int = DEFAULT_STARVATION_THRESHOLD,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
) -> DrainReport:
    """Simulate draining the tiers and report depth, starvation and drain time.

    ``records`` may hold ``QueueTier`` objects or mappings accepted by
    ``tier_from_mapping``.  ``workers`` is the number of service slots per
    round (>= 1), ``round_seconds`` the duration of one round (finite, > 0),
    ``starvation_threshold`` the number of consecutive unserved rounds with
    pending work that marks a tier as starved (>= 1), and ``max_rounds`` a
    bound on the simulation length (>= 1).  Tier names must be unique.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise QueueDepthError("records must be a sequence of tier records")
    _check_int(workers, "workers", minimum=1)
    _check_int(starvation_threshold, "starvation_threshold", minimum=1)
    _check_int(max_rounds, "max_rounds", minimum=1)
    if isinstance(round_seconds, bool) or not isinstance(round_seconds, (int, float)):
        raise QueueDepthError("round_seconds must be a number")
    if not math.isfinite(round_seconds) or round_seconds <= 0:
        raise QueueDepthError("round_seconds must be a finite number greater than 0")

    tiers: list[QueueTier] = []
    for record in records:
        if isinstance(record, QueueTier):
            tiers.append(record)
        else:
            tiers.append(tier_from_mapping(record))
    tiers.sort(key=lambda t: t.name)
    for previous, current in zip(tiers, tiers[1:]):
        if previous.name == current.name:
            raise QueueDepthError(f"duplicate tier name {current.name!r}")

    remaining = {t.name: t.depth for t in tiers}
    served = {t.name: 0 for t in tiers}
    streak = {t.name: 0 for t in tiers}
    max_streak = {t.name: 0 for t in tiers}
    drained_round = {t.name: 0 for t in tiers}

    rounds = 0
    while any(remaining[t.name] > 0 for t in tiers):
        rounds += 1
        if rounds > max_rounds:
            raise QueueDepthError(f"simulation exceeded max_rounds={max_rounds}")
        active = [(t.name, t.weight, remaining[t.name]) for t in tiers if remaining[t.name] > 0]
        allocation = _allocate(active, workers)
        for t in tiers:
            name = t.name
            if remaining[name] == 0:
                streak[name] = 0
                continue
            got = allocation.get(name, 0)
            remaining[name] -= got
            served[name] += got
            if got == 0:
                streak[name] += 1
                max_streak[name] = max(max_streak[name], streak[name])
            else:
                streak[name] = 0
            if remaining[name] == 0:
                drained_round[name] = rounds

    results = tuple(
        TierResult(
            name=t.name,
            weight=t.weight,
            initial_depth=t.depth,
            served=served[t.name],
            drained_round=drained_round[t.name],
            max_starvation_streak=max_streak[t.name],
            starved=max_streak[t.name] >= starvation_threshold,
        )
        for t in tiers
    )
    return DrainReport(
        tiers=results,
        rounds=rounds,
        total_served=sum(served.values()),
        starved_tiers=tuple(r.name for r in results if r.starved),
        estimated_drain_s=rounds * float(round_seconds),
    )


def _allocate(active: list[tuple[str, int, int]], slots: int) -> dict[str, int]:
    """Split ``slots`` across ``(name, weight, remaining)`` tiers by weight.

    Largest-remainder rounding with ties broken by name; no tier receives more
    than its remaining depth.  Leftover slots are re-split among tiers that
    still have work until either no slots or no work remain.
    """
    allocation: dict[str, int] = {}
    pool = [(name, weight, rem) for name, weight, rem in active if rem > 0]
    left = slots
    while left > 0 and pool:
        total_weight = sum(w for _, w, _ in pool)
        quotas = {name: Fraction(left * w, total_weight) for name, w, _ in pool}
        give = {name: min(int(quotas[name]), rem) for name, _, rem in pool}
        spare = left - sum(give.values())
        order = sorted(pool, key=lambda p: (-(quotas[p[0]] - int(quotas[p[0]])), p[0]))
        for name, _, rem in order:
            if spare <= 0:
                break
            if give[name] < rem:
                give[name] += 1
                spare -= 1
        for name, got in give.items():
            allocation[name] = allocation.get(name, 0) + got
            left -= got
        pool = [(n, w, rem - give[n]) for n, w, rem in pool if rem - give[n] > 0]
    return allocation


def _check_name(value: Any, field: str) -> None:
    if not isinstance(value, str):
        raise QueueDepthError(f"{field} must be a string")
    if not value.strip():
        raise QueueDepthError(f"{field} must be a non-empty string")


def _check_int(value: Any, field: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{field} must be an integer")
    if value < minimum:
        raise QueueDepthError(f"{field} must be >= {minimum}")
