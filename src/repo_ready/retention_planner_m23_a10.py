"""GFS (hourly/daily/weekly/monthly) artifact retention planner with pin protection."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Sequence, Tuple


class RetentionError(ValueError):
    """Raised for invalid retention input or a violated safety invariant."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionConfig:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_keep_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    keep: Tuple[Artifact, ...]
    prune: Tuple[Artifact, ...]
    reclaimed_bytes: int
    reasons: Dict[str, Tuple[str, ...]] = field(default_factory=dict)


def _utc(ts: datetime) -> datetime:
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise RetentionError("timestamps must be timezone-aware datetimes")
    return ts.astimezone(timezone.utc)


def _hour(t: datetime):
    return (t.year, t.month, t.day, t.hour)


def _day(t: datetime):
    return (t.year, t.month, t.day)


def _week(t: datetime):
    iso = t.isocalendar()
    return (iso[0], iso[1])


def _month(t: datetime):
    return (t.year, t.month)


_BUCKETS: Sequence[Tuple[str, Callable[[datetime], tuple]]] = (
    ("hourly", _hour),
    ("daily", _day),
    ("weekly", _week),
    ("monthly", _month),
)


def _count(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RetentionError(f"{name} must be a non-negative integer")
    return value


def validate_config(config: RetentionConfig) -> None:
    for name in ("hourly", "daily", "weekly", "monthly", "min_keep_latest"):
        _count(name, getattr(config, name))


def plan_retention(artifacts: Sequence[Artifact], config: RetentionConfig) -> RetentionPlan:
    validate_config(config)
    seen = set()
    for a in artifacts:
        if not isinstance(a.name, str) or not a.name:
            raise RetentionError("artifact name must be a non-empty string")
        if a.name in seen:
            raise RetentionError(f"duplicate artifact name: {a.name}")
        seen.add(a.name)
        _utc(a.created_at)
        if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) or a.size_bytes < 0:
            raise RetentionError(f"size_bytes must be a non-negative integer: {a.name}")

    ordered = sorted(artifacts, key=lambda a: (_utc(a.created_at), a.name), reverse=True)
    reasons: Dict[str, List[str]] = {a.name: [] for a in ordered}
    protected = set()

    for a in ordered:
        if a.pinned:
            reasons[a.name].append("pinned")
            protected.add(a.name)
    for a in ordered[: config.min_keep_latest]:
        reasons[a.name].append("latest-floor")
        protected.add(a.name)

    for label, keyfn in _BUCKETS:
        limit = getattr(config, label)
        buckets = set()
        for a in ordered:  # newest first: first seen in a bucket is its newest
            if len(buckets) >= limit:
                break
            key = keyfn(_utc(a.created_at))
            if key in buckets:
                continue
            buckets.add(key)
            reasons[a.name].append(label)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        reasons={k: tuple(v) for k, v in reasons.items()},
    )
    verify_plan(plan, protected)
    return plan


def verify_plan(plan: RetentionPlan, protected: Sequence[str] = ()) -> None:
    """Raise RetentionError if any pinned or protected artifact is pruned."""
    protected_names = set(protected)
    for a in plan.prune:
        if a.pinned or a.name in protected_names:
            raise RetentionError(f"protected artifact marked for deletion: {a.name}")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionError("reclaimed_bytes does not match pruned artifacts")


__all__ = [
    "Artifact",
    "RetentionConfig",
    "RetentionError",
    "RetentionPlan",
    "plan_retention",
    "validate_config",
    "verify_plan",
    "timedelta",
]
