"""GFS (hourly/daily/weekly/monthly) artifact retention planner.

``plan_retention`` classifies timestamped build artifacts into keep and prune
sets.  For each granularity the newest artifact in each of the most recent N
distinct buckets (hour, day, ISO week, month) is kept.  Pinned artifacts and
the newest ``min_latest`` artifacts are always kept, even when every count is
zero.  Timestamps must be timezone-aware and are bucketed in UTC.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone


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
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    reclaimed_bytes: int = 0
    kept_bytes: int = 0


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("artifact timestamps must be timezone-aware datetimes")
    return value.astimezone(timezone.utc)


def _bucket(kind: str, ts: datetime) -> tuple[int, ...]:
    if kind == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if kind == "daily":
        return (ts.year, ts.month, ts.day)
    if kind == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    return (ts.year, ts.month)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Return the keep/prune plan for ``artifacts`` under ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    for a in items:
        if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) or a.size_bytes < 0:
            raise ValueError("size_bytes must be a non-negative integer")
    # Newest first; name breaks ties deterministically.
    ordered = sorted(items, key=lambda a: (_utc(a.created_at), a.name), reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}
    for a in ordered:
        if a.pinned:
            reasons[a.name].append("pinned")
    for a in ordered[: policy.min_latest]:
        reasons[a.name].append("latest")
    for kind in ("hourly", "daily", "weekly", "monthly"):
        limit = getattr(policy, kind)
        seen: set[tuple[int, ...]] = set()
        for a in ordered:
            if len(seen) >= limit:
                break
            key = _bucket(kind, _utc(a.created_at))
            if key not in seen:
                seen.add(key)
                reasons[a.name].append(kind)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    if any(a.pinned for a in prune):
        raise RuntimeError("pinned artifact marked for deletion")
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={k: tuple(v) for k, v in reasons.items() if v},
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        kept_bytes=sum(a.size_bytes for a in keep),
    )
