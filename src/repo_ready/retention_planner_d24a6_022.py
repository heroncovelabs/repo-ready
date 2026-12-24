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
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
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


def _utc(ts: datetime) -> datetime:
    if ts.tzinfo is None or ts.tzinfo.utcoffset(ts) is None:
        raise ValueError("timestamps must be timezone-aware")
    return ts.astimezone(timezone.utc)


_BUCKETS: dict[str, Callable[[datetime], tuple]] = {
    "hourly": lambda t: (t.year, t.month, t.day, t.hour),
    "daily": lambda t: (t.year, t.month, t.day),
    "weekly": lambda t: tuple(t.isocalendar())[:2],
    "monthly": lambda t: (t.year, t.month),
}


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Classify artifacts into keep/prune sets.

    For each granularity the newest artifact of each of the most recent N
    non-empty UTC buckets is kept. Pinned artifacts and the newest
    ``min_keep_latest`` artifacts are always kept.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    for a in items:
        if a.size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")
    # newest first; name as deterministic tie-break
    ordered = sorted(items, key=lambda a: (_utc(a.created_at), a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def mark(a: Artifact, why: str) -> None:
        reasons.setdefault(a.name, []).append(why)

    for a in ordered:
        if a.pinned:
            mark(a, "pinned")
    for a in ordered[: policy.min_keep_latest]:
        mark(a, "latest")
    for kind, keyfn in _BUCKETS.items():
        limit = getattr(policy, kind)
        seen: set[tuple] = set()
        for a in ordered:
            if len(seen) >= limit:
                break
            key = keyfn(_utc(a.created_at))
            if key in seen:
                continue
            seen.add(key)
            mark(a, kind)

    keep = tuple(a for a in ordered if a.name in reasons)
    prune = tuple(a for a in ordered if a.name not in reasons)
    plan = RetentionPlan(keep, prune, {k: tuple(v) for k, v in reasons.items()})
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise AssertionError if a pinned or protected artifact is marked for pruning."""
    kept = {a.name for a in plan.keep}
    for a in plan.prune:
        if a.pinned or a.name in kept or a.name in plan.reasons:
            raise AssertionError(f"protected artifact marked for deletion: {a.name}")
