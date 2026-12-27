"""GFS (hourly/daily/weekly/monthly) retention planner for build artifacts.

``plan_retention`` classifies timestamped artifacts into ``keep`` and ``prune``
sets.  Each artifact is considered in the UTC calendar:

- hourly tier: the newest artifact in each of the ``hourly`` most recent
  UTC hours that contain artifacts;
- daily tier: the newest artifact in each of the ``daily`` most recent UTC
  dates (``YYYY-MM-DD``) that contain artifacts;
- weekly tier: the newest artifact in each of the ``weekly`` most recent ISO
  weeks (Monday-start) that contain artifacts;
- monthly tier: the newest artifact in each of the ``monthly`` most recent
  UTC calendar months that contain artifacts.

"Most recent" is relative to the newest artifact in the input, never to the
wall clock, so the same inputs always yield the same plan.

Protection rules applied on top of the tiers, all of which keep an artifact
even when every retention count is zero:

- artifacts marked ``pinned``;
- the ``min_latest`` newest artifacts (the safety floor).

Naive (timezone-unaware) timestamps are rejected rather than guessed at.
``RetentionPlan`` records the reclaimed byte total and refuses to be built if a
pinned or floor-protected artifact appears in the prune set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "ProtectedDeletionError",
    "plan_retention",
    "verify_plan",
]


class ProtectedDeletionError(ValueError):
    """Raised when a plan would delete a pinned or floor-protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each tier to keep, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 0

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` hold artifact names in deterministic order (oldest
    first).  ``reasons`` maps each kept name to the tiers or protections that
    kept it.
    """

    keep: tuple[str, ...]
    prune: tuple[str, ...]
    reclaimed_bytes: int
    kept_bytes: int
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if set(self.keep) & set(self.prune):
            raise ValueError("keep and prune sets overlap")


def _ordered(artifacts: list[Artifact]) -> list[Artifact]:
    """Oldest first; ties broken by name so ordering is deterministic."""
    return sorted(artifacts, key=lambda a: (a.created_at, a.name))


def _tier_keys(artifact: Artifact, tier: str) -> tuple[int, ...]:
    t = artifact.created_at
    if tier == "hourly":
        return (t.year, t.month, t.day, t.hour)
    if tier == "daily":
        return (t.year, t.month, t.day)
    if tier == "weekly":
        iso_year, iso_week, _ = t.isocalendar()
        return (iso_year, iso_week)
    if tier == "monthly":
        return (t.year, t.month)
    raise AssertionError(tier)  # pragma: no cover


def _tier_selection(ordered: list[Artifact], tier: str, count: int) -> set[str]:
    """Newest artifact of each of the ``count`` most recent buckets."""
    if count == 0:
        return set()
    newest_per_bucket: dict[tuple[int, ...], Artifact] = {}
    for artifact in ordered:  # oldest first, so later overwrites with newer
        newest_per_bucket[_tier_keys(artifact, tier)] = artifact
    recent_keys = sorted(newest_per_bucket, reverse=True)[:count]
    return {newest_per_bucket[k].name for k in recent_keys}


def plan_retention(artifacts: list[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    ordered = _ordered(list(artifacts))
    names = [a.name for a in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}

    def mark(names_: set[str], reason: str) -> None:
        for n in names_:
            reasons.setdefault(n, []).append(reason)

    mark({a.name for a in ordered if a.pinned}, "pinned")
    if policy.min_latest:
        mark({a.name for a in ordered[-policy.min_latest:]}, "min_latest")
    for tier, count in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
    ):
        mark(_tier_selection(ordered, tier, count), tier)

    keep = tuple(n for n in names if n in reasons)
    prune = tuple(n for n in names if n not in reasons)
    by_name = {a.name: a for a in ordered}
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reclaimed_bytes=sum(by_name[n].size_bytes for n in prune),
        kept_bytes=sum(by_name[n].size_bytes for n in keep),
        reasons={n: tuple(reasons[n]) for n in keep},
    )
    verify_plan(plan, artifacts, policy)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: list[Artifact], policy: RetentionPolicy) -> None:
    """Raise ``ProtectedDeletionError`` if ``plan`` would delete a protected artifact.

    Also checks that every input artifact is classified exactly once and that
    the reclaimed byte total matches the pruned artifacts.
    """
    by_name = {a.name: a for a in artifacts}
    if set(plan.keep) | set(plan.prune) != set(by_name) or len(plan.keep) + len(plan.prune) != len(by_name):
        raise ValueError("plan does not classify every artifact exactly once")
    ordered = _ordered(list(artifacts))
    protected = {a.name for a in ordered if a.pinned}
    if policy.min_latest:
        protected |= {a.name for a in ordered[-policy.min_latest:]}
    doomed = sorted(protected & set(plan.prune))
    if doomed:
        raise ProtectedDeletionError(f"protected artifacts marked for deletion: {doomed}")
    if plan.reclaimed_bytes != sum(by_name[n].size_bytes for n in plan.prune):
        raise ValueError("reclaimed_bytes does not match pruned artifacts")
