"""GFS (hourly/daily/weekly/monthly) artifact retention planner with pin protection."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Tuple


class RetentionError(ValueError):
    """Raised for invalid retention input."""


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
    keep: Tuple[Artifact, ...]
    prune: Tuple[Artifact, ...]
    reclaimed_bytes: int
    reasons: Dict[str, Tuple[str, ...]] = field(default_factory=dict)


def _utc(a: Artifact) -> datetime:
    return a.created_at.astimezone(timezone.utc)


_BUCKETS: Dict[str, Callable[[datetime], tuple]] = {
    "hourly": lambda d: (d.year, d.month, d.day, d.hour),
    "daily": lambda d: (d.year, d.month, d.day),
    "weekly": lambda d: tuple(d.isocalendar())[:2],
    "monthly": lambda d: (d.year, d.month),
}


def _validate(artifacts: List[Artifact], policy: RetentionPolicy) -> None:
    for key in ("hourly", "daily", "weekly", "monthly", "min_latest"):
        v = getattr(policy, key)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise RetentionError(f"{key} must be a non-negative integer")
    seen = set()
    for a in artifacts:
        if not isinstance(a.created_at, datetime) or a.created_at.utcoffset() is None:
            raise RetentionError(f"{a.name}: timestamp must be timezone-aware")
        if isinstance(a.size_bytes, bool) or not isinstance(a.size_bytes, int) or a.size_bytes < 0:
            raise RetentionError(f"{a.name}: size_bytes must be a non-negative integer")
        if not a.name or a.name in seen:
            raise RetentionError(f"empty or duplicate artifact name: {a.name!r}")
        seen.add(a.name)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    items = list(artifacts)
    _validate(items, policy)
    # newest first; name breaks ties deterministically
    ordered = sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)
    reasons: Dict[str, List[str]] = {a.name: [] for a in ordered}
    latest = {a.name for a in ordered[: policy.min_latest]}

    for a in ordered:
        if a.pinned:
            reasons[a.name].append("pinned")
        if a.name in latest:
            reasons[a.name].append("latest")
    for tier, bucket in _BUCKETS.items():
        count = getattr(policy, tier)
        if count == 0:
            continue
        seen = set()
        for a in ordered:  # newest in each bucket wins
            k = bucket(_utc(a))
            if k in seen:
                continue
            if len(seen) >= count:
                break
            seen.add(k)
            reasons[a.name].append(tier)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    for a in prune:
        if a.pinned or a.name in latest:
            raise RetentionError(f"protected artifact marked for deletion: {a.name}")
    return RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        reasons={k: tuple(v) for k, v in reasons.items() if v},
    )
