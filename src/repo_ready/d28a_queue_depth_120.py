"""Queue-depth analysis for bounded multi-tier worker queues (variant d28a-120).

A deployment has several queue tiers that share a pool of workers.  Each tier
is described by a :class:`QueueTier`:

* ``name`` - non-empty, unique string identifier;
* ``capacity`` - maximum number of items the tier can hold (integer >= 1);
* ``pending`` - items currently queued, ``0 <= pending <= capacity``;
* ``weight`` - positive integer priority weight used to split workers;
* ``per_worker_rate`` - finite, positive items drained per second by one worker.

:func:`analyze_queue_depth` splits ``workers`` across the tiers that have
pending items, proportionally to their weights (largest-remainder rounding,
ties broken by higher weight then name), and estimates how long each tier
takes to drain.  A tier is *starved* when it has pending items but receives no
workers, or when its drain time exceeds ``starvation_threshold_s``.

The module is pure: it only reads its arguments, performs no I/O and keeps no
state.  Invalid input raises :class:`QueueDepthError` (a ``ValueError``) whose
message names the offending field; input values are not echoed.  Output is
independent of input order: tiers are reported sorted by ``(-weight, name)``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "QueueDepthError",
    "QueueTier",
    "TierReport",
    "QueueDepthReport",
    "allocate_workers",
    "analyze_queue_depth",
    "parse_tier",
]

DEFAULT_STARVATION_THRESHOLD_S = 300.0


class QueueDepthError(ValueError):
    """Raised when queue-depth input is malformed."""


@dataclass(frozen=True)
class QueueTier:
    """One bounded queue tier shared by a worker pool."""

    name: str
    capacity: int
    pending: int
    weight: int
    per_worker_rate: float

    def __post_init__(self) -> None:
        _check_name(self.name)
        _check_int(self.capacity, "capacity", minimum=1)
        _check_int(self.pending, "pending", minimum=0)
        if self.pending > self.capacity:
            raise QueueDepthError("pending must not exceed capacity")
        _check_int(self.weight, "weight", minimum=1)
        _check_rate(self.per_worker_rate)


@dataclass(frozen=True)
class TierReport:
    """Per-tier result of :func:`analyze_queue_depth`.

    ``drain_time_s`` is ``math.inf`` when the tier has pending items but no
    workers.  ``starved`` is true when the tier has pending items and either
    receives no workers or its drain time exceeds the threshold.
    """

    name: str
    weight: int
    pending: int
    capacity: int
    fill_ratio: float
    workers: int
    drain_time_s: float
    starved: bool


@dataclass(frozen=True)
class QueueDepthReport:
    """Result of :func:`analyze_queue_depth`.

    ``tiers`` is sorted by ``(-weight, name)``.  ``max_drain_time_s`` is the
    largest drain time across tiers (``0.0`` when nothing is pending).
    """

    tiers: tuple[TierReport, ...]
    total_workers: int
    total_pending: int
    max_drain_time_s: float
    starved_tiers: tuple[str, ...]


def parse_tier(record: object, index: int = 0) -> QueueTier:
    """Convert a :class:`QueueTier` or a mapping into a validated tier.

    Mappings must provide ``name``, ``capacity``, ``pending``, ``weight`` and
    ``per_worker_rate`` keys.  Raises :class:`QueueDepthError` otherwise.
    """
    if isinstance(record, QueueTier):
        return record
    if not isinstance(record, Mapping):
        raise QueueDepthError(f"tier[{index}] must be a QueueTier or a mapping")
    fields = ("name", "capacity", "pending", "weight", "per_worker_rate")
    missing = [key for key in fields if key not in record]
    if missing:
        raise QueueDepthError(f"tier[{index}] is missing field(s): {', '.join(missing)}")
    try:
        return QueueTier(**{key: record[key] for key in fields})
    except QueueDepthError as exc:
        raise QueueDepthError(f"tier[{index}]: {exc}") from None


def allocate_workers(tiers: Iterable[QueueTier], workers: int) -> dict[str, int]:
    """Split ``workers`` across tiers with pending items, by weight.

    Uses largest-remainder rounding so the allocations sum exactly to
    ``workers`` whenever at least one tier has pending items.  Tiers with no
    pending items receive zero.  Remainder ties go to the higher weight, then
    the lower name.  Returns a mapping of every tier name to its share.
    """
    tier_list = _validate_tiers(tiers)
    _check_int(workers, "workers", minimum=0)
    return _allocate(tier_list, workers)


def analyze_queue_depth(
    tiers: Iterable[QueueTier | Mapping[str, Any]],
    *,
    workers: int,
    starvation_threshold_s: float = DEFAULT_STARVATION_THRESHOLD_S,
) -> QueueDepthReport:
    """Analyse queue depth, worker shares, drain times and starvation.

    ``tiers`` may contain :class:`QueueTier` instances or mappings accepted by
    :func:`parse_tier`.  An empty iterable yields an empty report.  Raises
    :class:`QueueDepthError` for malformed tiers, duplicate names, a negative or
    non-integer ``workers``, or a non-finite or negative threshold.
    """
    parsed = [parse_tier(record, index) for index, record in enumerate(_as_list(tiers))]
    tier_list = _validate_tiers(parsed)
    _check_int(workers, "workers", minimum=0)
    if isinstance(starvation_threshold_s, bool) or not isinstance(
        starvation_threshold_s, (int, float)
    ):
        raise QueueDepthError("starvation_threshold_s must be a number")
    threshold = float(starvation_threshold_s)
    if not math.isfinite(threshold) or threshold < 0:
        raise QueueDepthError("starvation_threshold_s must be finite and non-negative")

    shares = _allocate(tier_list, workers)
    reports = []
    for tier in sorted(tier_list, key=lambda t: (-t.weight, t.name)):
        share = shares[tier.name]
        if tier.pending == 0:
            drain = 0.0
        elif share == 0:
            drain = math.inf
        else:
            drain = tier.pending / (share * tier.per_worker_rate)
        starved = tier.pending > 0 and (share == 0 or drain > threshold)
        reports.append(
            TierReport(
                name=tier.name,
                weight=tier.weight,
                pending=tier.pending,
                capacity=tier.capacity,
                fill_ratio=tier.pending / tier.capacity,
                workers=share,
                drain_time_s=drain,
                starved=starved,
            )
        )

    return QueueDepthReport(
        tiers=tuple(reports),
        total_workers=workers,
        total_pending=sum(t.pending for t in tier_list),
        max_drain_time_s=max((r.drain_time_s for r in reports), default=0.0),
        starved_tiers=tuple(sorted(r.name for r in reports if r.starved)),
    )


# ---------------------------------------------------------------------------
# helpers


def _as_list(tiers: object) -> list[Any]:
    if isinstance(tiers, (str, bytes, Mapping)) or not isinstance(tiers, Iterable):
        raise QueueDepthError("tiers must be an iterable of tiers")
    return list(tiers)


def _validate_tiers(tiers: Iterable[object]) -> list[QueueTier]:
    tier_list = _as_list(tiers)
    seen: set[str] = set()
    for index, tier in enumerate(tier_list):
        if not isinstance(tier, QueueTier):
            raise QueueDepthError(f"tier[{index}] must be a QueueTier")
        if tier.name in seen:
            raise QueueDepthError(f"duplicate tier name: {tier.name!r}")
        seen.add(tier.name)
    return tier_list


def _allocate(tiers: list[QueueTier], workers: int) -> dict[str, int]:
    shares = {tier.name: 0 for tier in tiers}
    active = [tier for tier in tiers if tier.pending > 0]
    if not active or workers == 0:
        return shares
    total_weight = sum(tier.weight for tier in active)
    quotas = {tier.name: workers * tier.weight / total_weight for tier in active}
    for tier in active:
        shares[tier.name] = math.floor(quotas[tier.name])
    leftover = workers - sum(shares.values())
    order = sorted(
        active,
        key=lambda t: (-(quotas[t.name] - math.floor(quotas[t.name])), -t.weight, t.name),
    )
    for tier in order[:leftover]:
        shares[tier.name] += 1
    return shares


def _check_name(value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise QueueDepthError("name must be a non-empty string")


def _check_int(value: object, field: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{field} must be an integer")
    if value < minimum:
        raise QueueDepthError(f"{field} must be >= {minimum}")


def _check_rate(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QueueDepthError("per_worker_rate must be a number")
    if not math.isfinite(value) or value <= 0:
        raise QueueDepthError("per_worker_rate must be finite and positive")
