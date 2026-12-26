"""GFS (hourly/daily/weekly/monthly) artifact retention planner.

``plan_retention`` classifies timestamped build artifacts into keep and prune
sets.  For each granularity the newest artifact of each of the most recent
``N`` non-empty buckets is kept.  Buckets are computed in UTC; naive
timestamps are rejected.  Pinned artifacts and the newest
``min_keep_latest`` artifacts are always kept, even when every count is zero.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

__all__ = ["Artifact", "RetentionPolicy", "RetentionPlan", "plan_retention"]


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_keep_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    reclaimed_bytes: int = 0


def _utc(ts: datetime) -> datetime:
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("created_at must be a timezone-aware datetime")
    return ts.astimezone(timezone.utc)


def _hour(ts: datetime) -> Any:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day(ts: datetime) -> Any:
    return (ts.year, ts.month, ts.day)


def _week(ts: datetime) -> Any:
    iso = ts.isocalendar()
    return (iso[0], iso[1])


def _month(ts: datetime) -> Any:
    return (ts.year, ts.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Any]], ...] = (
    ("hourly", _hour),
    ("daily", _day),
    ("weekly", _week),
    ("monthly", _month),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    for a in items:
        if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) or a.size_bytes < 0:
            raise ValueError("size_bytes must be a non-negative integer")
    stamped = [(_utc(a.created_at), a) for a in items]
    # Newest first; name breaks ties deterministically.
    stamped.sort(key=lambda p: (p[0], p[1].name), reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in items}
    for _, a in stamped:
        if a.pinned:
            reasons[a.name].append("pinned")
    for _, a in stamped[: policy.min_keep_latest]:
        reasons[a.name].append("latest")
    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Any] = set()
        for ts, a in stamped:
            if len(seen) >= limit:
                break
            key = bucket_of(ts)
            if key not in seen:
                seen.add(key)
                reasons[a.name].append(tier)

    keep = tuple(a for _, a in stamped if reasons[a.name])
    prune = tuple(a for _, a in stamped if not reasons[a.name])
    if any(a.pinned for a in prune):  # defensive invariant
        raise RuntimeError("pinned artifact marked for pruning")
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={k: tuple(v) for k, v in reasons.items() if v},
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
