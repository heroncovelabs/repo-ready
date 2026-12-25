"""GFS (hourly/daily/weekly/monthly) artifact retention planner.

Artifacts are bucketed by UTC hour, day, ISO week and month. For each
granularity the newest artifact of each of the most recent ``N`` non-empty
buckets is kept. Pinned artifacts and the newest ``keep_latest`` artifacts are
always kept, even when every retention count is zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Tuple

GRANULARITIES = ("hourly", "daily", "weekly", "monthly")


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
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in (*GRANULARITIES, "keep_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    keep: Tuple[Artifact, ...]
    prune: Tuple[Artifact, ...]
    reasons: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _utc(ts: datetime) -> datetime:
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware datetimes")
    return ts.astimezone(timezone.utc)


def bucket_key(ts: datetime, granularity: str) -> Tuple[int, ...]:
    """Return the UTC bucket identifier of ``ts`` for ``granularity``."""
    t = _utc(ts)
    if granularity == "hourly":
        return (t.year, t.month, t.day, t.hour)
    if granularity == "daily":
        return (t.year, t.month, t.day)
    if granularity == "weekly":
        iso = t.isocalendar()
        return (iso[0], iso[1])
    if granularity == "monthly":
        return (t.year, t.month)
    raise ValueError(f"unknown granularity: {granularity}")


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    items: List[Artifact] = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    for a in items:
        _utc(a.created_at)
        if (
            isinstance(a.size_bytes, bool)
            or not isinstance(a.size_bytes, int)
            or a.size_bytes < 0
        ):
            raise ValueError(f"invalid size_bytes for {a.name}")

    # Newest first; name breaks ties deterministically.
    ordered = sorted(items, key=lambda a: (_utc(a.created_at), a.name), reverse=True)
    reasons: Dict[str, List[str]] = {a.name: [] for a in ordered}

    for a in ordered:
        if a.pinned:
            reasons[a.name].append("pinned")
    for a in ordered[: policy.keep_latest]:
        reasons[a.name].append("latest")

    for gran in GRANULARITIES:
        limit = getattr(policy, gran)
        seen = set()
        for a in ordered:
            if len(seen) >= limit:
                break
            key = bucket_key(a.created_at, gran)
            if key in seen:
                continue
            seen.add(key)
            reasons[a.name].append(gran)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={k: tuple(v) for k, v in reasons.items() if v},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``AssertionError`` if a pinned or protected artifact is pruned."""
    for a in plan.prune:
        if a.pinned or a.name in plan.reasons:
            raise AssertionError(f"protected artifact marked for deletion: {a.name}")
