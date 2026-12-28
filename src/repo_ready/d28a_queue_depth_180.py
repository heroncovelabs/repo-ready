"""Bounded multi-tier worker queue model (variant d28a-180).

Workers are shared between tiers in proportion to each tier's priority
weight.  :func:`analyze_queues` returns a :class:`QueueReport` with per-tier
worker share, drain-time estimate and starvation flag.  Pure and
deterministic; output is ordered by tier name.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

VARIANT = "d28a-180"


class QueueDepthError(ValueError):
    """Raised for invalid queue input."""


def _num(value: object, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QueueDepthError(f"{label} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise QueueDepthError(f"{label} must be finite, got {value!r}")
    if value < 0 or (positive and value == 0):
        raise QueueDepthError(f"{label} must be {'> 0' if positive else '>= 0'}, got {value!r}")
    return float(value)


def _int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueDepthError(f"{label} must be an integer, got {value!r}")
    if value < 0:
        raise QueueDepthError(f"{label} must be >= 0, got {value!r}")
    return value


@dataclass(frozen=True)
class QueueTier:
    """One bounded queue: ``depth`` items waiting out of ``capacity``."""

    name: str
    capacity: int
    depth: int
    weight: float
    oldest_wait_s: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise QueueDepthError(f"tier name must be a non-empty string, got {self.name!r}")
        cap = _int(self.capacity, f"{self.name}: capacity")
        depth = _int(self.depth, f"{self.name}: depth")
        if cap < 1:
            raise QueueDepthError(f"{self.name}: capacity must be >= 1, got {cap}")
        if depth > cap:
            raise QueueDepthError(f"{self.name}: depth {depth} exceeds capacity {cap}")
        _num(self.weight, f"{self.name}: weight", positive=True)
        wait = _num(self.oldest_wait_s, f"{self.name}: oldest_wait_s")
        if depth == 0 and wait > 0:
            raise QueueDepthError(f"{self.name}: empty queue cannot have a wait time")


@dataclass(frozen=True)
class TierStatus:
    name: str
    depth: int
    capacity: int
    utilization: float
    worker_share: float
    drain_time_s: float
    starved: bool


@dataclass(frozen=True)
class QueueReport:
    tiers: tuple[TierStatus, ...]
    total_drain_time_s: float
    starved: tuple[str, ...]


def tier_from_mapping(record: Mapping[str, object]) -> QueueTier:
    """Build a tier from a dict; unknown or missing keys are errors."""
    if not isinstance(record, Mapping):
        raise QueueDepthError(f"tier record must be a mapping, got {type(record).__name__}")
    allowed = {"name", "capacity", "depth", "weight", "oldest_wait_s"}
    required = {"name", "capacity", "depth", "weight"}
    unknown = sorted(str(k) for k in record if k not in allowed)
    if unknown:
        raise QueueDepthError(f"unknown tier keys: {', '.join(unknown)}")
    missing = sorted(required - set(record))
    if missing:
        raise QueueDepthError(f"missing tier keys: {', '.join(missing)}")
    return QueueTier(**dict(record))  # type: ignore[arg-type]


def analyze_queues(
    tiers: Iterable[QueueTier],
    workers: int,
    rate_per_worker: float,
    starvation_after_s: float,
) -> QueueReport:
    """Estimate drain times and flag starved tiers.

    A tier's share of ``workers`` is ``weight / total_weight``; its drain time
    is ``depth / (share * workers * rate_per_worker)`` seconds.  A tier is
    starved when it has items and its oldest wait is >= ``starvation_after_s``.
    """
    w = _int(workers, "workers")
    if w < 1:
        raise QueueDepthError(f"workers must be >= 1, got {w}")
    rate = _num(rate_per_worker, "rate_per_worker", positive=True)
    limit = _num(starvation_after_s, "starvation_after_s", positive=True)
    items = list(tiers)
    for t in items:
        if not isinstance(t, QueueTier):
            raise QueueDepthError(f"tiers must be QueueTier instances, got {type(t).__name__}")
    names = [t.name for t in items]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise QueueDepthError(f"duplicate tier names: {', '.join(dupes)}")
    total_weight = sum(t.weight for t in items)
    out: list[TierStatus] = []
    for t in sorted(items, key=lambda x: x.name):
        share = t.weight / total_weight
        drain = t.depth / (share * w * rate)
        out.append(
            TierStatus(
                name=t.name,
                depth=t.depth,
                capacity=t.capacity,
                utilization=t.depth / t.capacity,
                worker_share=share,
                drain_time_s=drain,
                starved=t.depth > 0 and t.oldest_wait_s >= limit,
            )
        )
    # Tiers drain concurrently on their own worker shares.
    total = max((s.drain_time_s for s in out), default=0.0)
    return QueueReport(tuple(out), total, tuple(s.name for s in out if s.starved))
