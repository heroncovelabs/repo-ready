"""GFS (hourly/daily/weekly/monthly) artifact retention planner with pin protection."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Optional


class RetentionError(ValueError):
    """Raised for invalid artifacts, policies, or unsafe plans."""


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
    min_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _validate_policy(policy: RetentionPolicy) -> None:
    for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
        value = getattr(policy, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RetentionError(f"{name} must be a non-negative integer")


def _validate_artifact(a: Artifact) -> None:
    if not isinstance(a.name, str) or not a.name:
        raise RetentionError("artifact name must be a non-empty string")
    if not isinstance(a.created_at, datetime) or a.created_at.tzinfo is None \
            or a.created_at.utcoffset() is None:
        raise RetentionError(f"{a.name}: created_at must be timezone-aware")
    if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) or a.size_bytes < 0:
        raise RetentionError(f"{a.name}: size_bytes must be a non-negative integer")
    if not isinstance(a.pinned, bool):
        raise RetentionError(f"{a.name}: pinned must be a bool")


def _bucket_keys(ts: datetime) -> dict[str, tuple]:
    u = ts.astimezone(timezone.utc)
    iso = u.isocalendar()
    return {
        "hourly": (u.year, u.month, u.day, u.hour),
        "daily": (u.year, u.month, u.day),
        "weekly": (iso[0], iso[1]),
        "monthly": (u.year, u.month),
    }


def plan_retention(
    artifacts: Iterable[Artifact], policy: Optional[RetentionPolicy] = None
) -> RetentionPlan:
    """Split artifacts into keep/prune sets.

    For each granularity, the newest artifact in each of the most recent N
    non-empty UTC buckets is kept. Pinned artifacts and the newest
    ``min_latest`` artifacts are always kept.
    """
    policy = policy or RetentionPolicy()
    _validate_policy(policy)
    items = list(artifacts)
    seen: set[str] = set()
    for a in items:
        _validate_artifact(a)
        if a.name in seen:
            raise RetentionError(f"duplicate artifact name: {a.name}")
        seen.add(a.name)

    # newest first; name as deterministic tie-breaker
    ordered = sorted(items, key=lambda a: (a.created_at, a.name), reverse=True)
    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}

    for a in ordered:
        if a.pinned:
            reasons[a.name].append("pinned")
    for a in ordered[: policy.min_latest]:
        reasons[a.name].append("latest")

    for gran in ("hourly", "daily", "weekly", "monthly"):
        limit = getattr(policy, gran)
        buckets: set[tuple] = set()
        if limit == 0:
            continue
        for a in ordered:
            key = _bucket_keys(a.created_at)[gran]
            if key in buckets:
                continue
            if len(buckets) >= limit:
                break
            buckets.add(key)
            reasons[a.name].append(gran)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        reasons={k: tuple(v) for k, v in reasons.items() if v},
    )
    verify_plan(plan, min_latest=policy.min_latest)
    return plan


def verify_plan(plan: RetentionPlan, min_latest: int = 0) -> None:
    """Raise RetentionError if any pinned/latest artifact is pruned or bytes mismatch."""
    for a in plan.prune:
        if a.pinned:
            raise RetentionError(f"pinned artifact marked for deletion: {a.name}")
    everything = sorted(plan.keep + plan.prune, key=lambda a: (a.created_at, a.name), reverse=True)
    pruned = {a.name for a in plan.prune}
    for a in everything[:min_latest]:
        if a.name in pruned:
            raise RetentionError(f"protected latest artifact marked for deletion: {a.name}")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionError("reclaimed_bytes does not match pruned artifacts")
