"""GFS (hourly/daily/weekly/monthly) artifact retention planner with safety pins."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable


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
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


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
    if ts.tzinfo is None or ts.tzinfo.utcoffset(ts) is None:
        raise ValueError("artifact timestamps must be timezone-aware")
    return ts.astimezone(timezone.utc)


def _hour_key(ts: datetime) -> tuple:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day_key(ts: datetime) -> tuple:
    return (ts.year, ts.month, ts.day)


def _week_key(ts: datetime) -> tuple:
    iso = ts.isocalendar()
    return (iso[0], iso[1])


def _month_key(ts: datetime) -> tuple:
    return (ts.year, ts.month)


_TIERS: tuple[tuple[str, Callable[[datetime], tuple]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Split artifacts into keep/prune sets.

    For each tier, the newest artifact of each of the most recent N distinct
    buckets (UTC) is kept. Pinned artifacts and the newest
    ``min_keep_latest`` artifacts are always kept.
    """
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    # Newest first; name breaks ties deterministically.
    ordered = sorted(items, key=lambda a: (_to_utc(a.created_at), a.name), reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}
    for a in ordered:
        if a.pinned:
            reasons[a.name].append("pinned")
    for a in ordered[: policy.min_keep_latest]:
        reasons[a.name].append("latest")

    for tier, key_fn in _TIERS:
        limit = getattr(policy, tier)
        seen: set[tuple] = set()
        for a in ordered:
            if len(seen) >= limit:
                break
            key = key_fn(_to_utc(a.created_at))
            if key in seen:
                continue
            seen.add(key)
            reasons[a.name].append(tier)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={n: tuple(r) for n, r in reasons.items() if r},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise if any pinned or latest-protected artifact is marked for pruning."""
    for a in plan.prune:
        if a.pinned or plan.reasons.get(a.name):
            raise AssertionError(f"protected artifact marked for deletion: {a.name}")
