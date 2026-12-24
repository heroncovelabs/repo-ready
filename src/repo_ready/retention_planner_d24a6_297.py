"""GFS (hourly/daily/weekly/monthly) retention planning for build artifacts.

``plan_retention`` classifies timestamped artifacts into a keep set and a
prune set.  Each artifact is kept when it is:

- pinned (safety pin; always preserved, regardless of policy);
- one of the ``min_latest`` newest artifacts (safety floor);
- the newest artifact in one of the ``hourly`` most recent UTC hour buckets,
  ``daily`` most recent UTC days, ``weekly`` most recent ISO weeks (Monday
  start, UTC), or ``monthly`` most recent UTC calendar months.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive datetimes are rejected rather than guessed at.  The returned plan reports
the reclaimed byte total of the prune set and is self-checked so that no pinned
or floor-protected artifact can ever appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.  ``created_at`` must be timezone-aware."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} timestamp must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """GFS bucket counts plus the latest-N safety floor (all >= 0)."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int = 0
    protected_names: frozenset[str] = field(default_factory=frozenset)


class RetentionSafetyError(RuntimeError):
    """Raised if a plan would delete a pinned or floor-protected artifact."""


def _utc(artifact: Artifact) -> datetime:
    return artifact.created_at.astimezone(timezone.utc)


def _bucket_keys(ts: datetime, granularity: str) -> tuple[object, ...]:
    if granularity == "hourly":
        return (ts.year, ts.month, ts.day, ts.hour)
    if granularity == "daily":
        return (ts.year, ts.month, ts.day)
    if granularity == "weekly":
        monday = ts.date() - timedelta(days=ts.weekday())
        return (monday.isocalendar()[0], monday.isocalendar()[1])
    if granularity == "monthly":
        return (ts.year, ts.month)
    raise ValueError(f"unknown granularity {granularity!r}")


def _gfs_keep_names(
    ordered: Sequence[Artifact], granularity: str, count: int
) -> set[str]:
    """Keep the newest artifact of each of the ``count`` most recent buckets."""
    if count <= 0:
        return set()
    chosen: dict[tuple[object, ...], str] = {}
    # ``ordered`` is newest-first, so the first hit per bucket is its newest.
    for artifact in ordered:
        key = _bucket_keys(_utc(artifact), granularity)
        if key not in chosen:
            chosen[key] = artifact.name
    # Buckets sort chronologically by their key tuples; take the latest ones.
    newest_keys = sorted(chosen, reverse=True)[:count]
    return {chosen[key] for key in newest_keys}


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    items = list(artifacts)
    names = [a.name for a in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)

    protected: set[str] = {a.name for a in items if a.pinned}
    protected.update(a.name for a in ordered[: policy.min_latest])

    keep_names = set(protected)
    keep_names |= _gfs_keep_names(ordered, "hourly", policy.hourly)
    keep_names |= _gfs_keep_names(ordered, "daily", policy.daily)
    keep_names |= _gfs_keep_names(ordered, "weekly", policy.weekly)
    keep_names |= _gfs_keep_names(ordered, "monthly", policy.monthly)

    keep = tuple(a for a in ordered if a.name in keep_names)
    prune = tuple(a for a in ordered if a.name not in keep_names)
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
        protected_names=frozenset(protected),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionSafetyError`` if any pinned or protected artifact is pruned."""
    pruned_names = {a.name for a in plan.prune}
    pinned = {a.name for a in plan.keep + plan.prune if a.pinned}
    unsafe = sorted((pinned | set(plan.protected_names)) & pruned_names)
    if unsafe:
        raise RetentionSafetyError(f"protected artifacts marked for deletion: {unsafe}")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed_bytes does not match prune set")
