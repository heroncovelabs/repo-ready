"""GFS (hourly/daily/weekly/monthly) artifact retention planner with pin protection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable


class RetentionError(ValueError):
    """Raised for invalid artifacts, policies or an unsafe plan."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_keep_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int
    reasons: dict[str, tuple[str, ...]]


def _utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise RetentionError(f"artifact {artifact.name!r}: created_at must be timezone-aware")
    return ts.astimezone(timezone.utc)


def _hour_key(ts: datetime) -> tuple:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> tuple:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> tuple:
    monday = (ts - timedelta(days=ts.weekday())).date()
    return (monday.year, monday.month, monday.day)


def _month_key(ts: datetime) -> tuple:
    return (ts.year, ts.month)


_BUCKETS: tuple[tuple[str, Callable[[datetime], tuple]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _validate_count(label: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RetentionError(f"{label} must be a non-negative integer")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split artifacts into keep and prune sets.

    For each granularity the newest artifact of each of the N most recent
    non-empty buckets (UTC) is kept. Pinned artifacts and the newest
    ``min_keep_latest`` artifacts are always kept.
    """
    for label in ("hourly", "daily", "weekly", "monthly", "min_keep_latest"):
        _validate_count(label, getattr(policy, label))

    items = list(artifacts)
    seen: set[str] = set()
    for a in items:
        if not isinstance(a.name, str) or not a.name:
            raise RetentionError("artifact name must be a non-empty string")
        if a.name in seen:
            raise RetentionError(f"duplicate artifact name {a.name!r}")
        seen.add(a.name)
        if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) or a.size_bytes < 0:
            raise RetentionError(f"artifact {a.name!r}: size_bytes must be a non-negative integer")
        if not isinstance(a.pinned, bool):
            raise RetentionError(f"artifact {a.name!r}: pinned must be a bool")

    stamped = sorted(((_utc(a), a) for a in items), key=lambda p: (p[0], p[1].name), reverse=True)
    reasons: dict[str, list[str]] = {a.name: [] for a in items}

    for _, a in stamped:
        if a.pinned:
            reasons[a.name].append("pinned")
    for _, a in stamped[: policy.min_keep_latest]:
        reasons[a.name].append("latest")

    for label, keyfn in _BUCKETS:
        limit = getattr(policy, label)
        if limit == 0:
            continue
        buckets: set[tuple] = set()
        for ts, a in stamped:  # newest first, so first hit per bucket is newest
            key = keyfn(ts)
            if key in buckets:
                continue
            if len(buckets) >= limit:
                break
            buckets.add(key)
            reasons[a.name].append(label)

    keep = tuple(a for _, a in stamped if reasons[a.name])
    prune = tuple(a for _, a in stamped if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        reasons={n: tuple(r) for n, r in reasons.items() if r},
    )
    verify_plan(plan, policy)
    return plan


def verify_plan(plan: RetentionPlan, policy: RetentionPolicy) -> None:
    """Raise RetentionError if any pinned or protected artifact is pruned."""
    pruned = {a.name for a in plan.prune}
    for a in plan.prune:
        if a.pinned:
            raise RetentionError(f"pinned artifact {a.name!r} marked for deletion")
    ordered = sorted(
        list(plan.keep) + list(plan.prune), key=lambda a: (_utc(a), a.name), reverse=True
    )
    for a in ordered[: policy.min_keep_latest]:
        if a.name in pruned:
            raise RetentionError(f"protected artifact {a.name!r} marked for deletion")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionError("reclaimed_bytes does not match pruned artifacts")
