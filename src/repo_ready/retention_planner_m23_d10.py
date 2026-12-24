"""GFS (hourly/daily/weekly/monthly) artifact retention planner.

Artifacts are bucketed in UTC.  For each granularity the newest artifact in
each of the most recent ``N`` non-empty buckets is kept.  Pinned artifacts and
the newest ``min_latest`` artifacts are always protected, even when every
retention count is zero.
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

    @property
    def reclaimed_bytes(self) -> int:
        return sum(a.size_bytes for a in self.prune)

    @property
    def kept_bytes(self) -> int:
        return sum(a.size_bytes for a in self.keep)


def _to_utc(ts: datetime) -> datetime:
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("created_at must be a timezone-aware datetime")
    return ts.astimezone(timezone.utc)


def _bucket(kind: str, ts: datetime) -> tuple[int, ...]:
    if kind == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if kind == "daily":
        return (ts.year, ts.month, ts.day)
    if kind == "weekly":
        iso = ts.isocalendar()
        return (iso[0], iso[1])
    return (ts.year, ts.month)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    for a in items:
        if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) or a.size_bytes < 0:
            raise ValueError("size_bytes must be a non-negative integer")
    # Newest first; name as a deterministic tie-breaker.
    ordered = sorted(items, key=lambda a: (_to_utc(a.created_at), a.name), reverse=True)
    reasons: dict[str, list[str]] = {}

    def mark(a: Artifact, why: str) -> None:
        reasons.setdefault(a.name, []).append(why)

    for a in ordered[: policy.min_latest]:
        mark(a, "latest")
    for a in ordered:
        if a.pinned:
            mark(a, "pinned")
    for kind in ("hourly", "daily", "weekly", "monthly"):
        limit = getattr(policy, kind)
        seen: set[tuple[int, ...]] = set()
        for a in ordered:
            if len(seen) >= limit:
                break
            key = _bucket(kind, _to_utc(a.created_at))
            if key not in seen:
                seen.add(key)
                mark(a, kind)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)
    plan = RetentionPlan(keep, prune, {k: tuple(v) for k, v in reasons.items()})
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise if any pinned or protected artifact is marked for deletion."""
    for a in plan.prune:
        if a.pinned or "latest" in plan.reasons.get(a.name, ()):
            raise AssertionError(f"protected artifact {a.name!r} marked for deletion")
