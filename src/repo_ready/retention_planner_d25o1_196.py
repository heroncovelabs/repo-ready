"""GFS (hourly/daily/weekly/monthly) artifact retention planner.

``plan_retention`` classifies timestamped artifacts into keep and prune sets.
For each tier the newest artifact in each of the most recent N distinct
buckets is kept (hour, UTC day, ISO week, calendar month).  Pinned artifacts
and the newest ``min_keep`` artifacts are always protected, even when every
retention count is zero.  Naive timestamps are rejected.  Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
]


@dataclass(frozen=True)
class Artifact:
    name: str
    timestamp: datetime
    size: int = 0
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_keep: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_keep"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(field_name + " must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size for a in self.keep)


def _utc(ts: datetime) -> datetime:
    if ts.tzinfo is None or ts.tzinfo.utcoffset(ts) is None:
        raise ValueError("timestamps must be timezone-aware")
    return ts.astimezone(timezone.utc)


def _bucket(tier: str, ts: datetime) -> tuple:
    if tier == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if tier == "daily":
        return (ts.year, ts.month, ts.day)
    if tier == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    return (ts.year, ts.month)


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy,
) -> RetentionPlan:
    for a in artifacts:
        if a.size < 0:
            raise ValueError("negative size for " + a.name)
    names = [a.name for a in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; name breaks ties deterministically.
    ordered = sorted(
        artifacts, key=lambda a: (_utc(a.timestamp), a.name), reverse=True
    )
    reasons: dict[str, list[str]] = {}

    def mark(a: Artifact, why: str) -> None:
        reasons.setdefault(a.name, []).append(why)

    protected: set[str] = set()
    for i, a in enumerate(ordered):
        if a.pinned:
            mark(a, "pinned")
            protected.add(a.name)
        if i < policy.min_keep:
            mark(a, "latest")
            protected.add(a.name)

    for tier in ("hourly", "daily", "weekly", "monthly"):
        limit = getattr(policy, tier)
        seen: set[tuple] = set()
        for a in ordered:
            if len(seen) >= limit:
                break
            b = _bucket(tier, _utc(a.timestamp))
            if b in seen:
                continue
            seen.add(b)
            mark(a, tier)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)
    # Safety invariant: nothing pinned or protected may be pruned.
    if any(a.name in protected for a in prune):
        raise AssertionError("protected artifact marked for pruning")
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={k: tuple(v) for k, v in reasons.items()},
    )
