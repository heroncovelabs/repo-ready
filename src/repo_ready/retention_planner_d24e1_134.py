"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` classifies artifacts into *keep* and *prune* sets.  Each
GFS tier (hourly, daily, weekly, monthly) walks the artifacts newest first,
groups them into UTC calendar buckets and keeps the newest artifact of the
``N`` most recent buckets, where ``N`` is the tier's configured count.  Weeks
are ISO weeks (Monday to Sunday).

Two safety rules apply regardless of the tier counts, even when all are zero:

- artifacts with ``pinned=True`` are always kept;
- the ``keep_latest`` newest artifacts form a safety floor and are always kept.

Pinned and floor artifacts are *protected*.  Every plan is checked with
``verify_plan`` before it is returned, so a protected artifact can never be
marked for deletion.  ``RetentionPlan.reclaimed_bytes`` totals the sizes of
the pruned artifacts.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "plan_retention",
    "verify_plan",
]


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by a unique ``name``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware datetime")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets each GFS tier keeps, plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """The outcome of ``plan_retention``; both sets are sorted newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


def _select_buckets(
    ordered: list[Artifact], count: int, bucket_key: Callable[[datetime], Hashable]
) -> list[Artifact]:
    """Return the newest artifact of each of the ``count`` most recent buckets."""
    selected: list[Artifact] = []
    seen: set[Hashable] = set()
    for artifact in ordered:
        if len(selected) >= count:
            break
        key = bucket_key(artifact.created_utc)
        if key not in seen:
            seen.add(key)
            selected.append(artifact)
    return selected


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    # Newest first; the name breaks timestamp ties so the plan is deterministic.
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=lambda a: a.created_utc, reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {}

    def mark(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in ordered:
        if artifact.pinned:
            mark(artifact, "pinned")
    for artifact in ordered[: policy.keep_latest]:
        mark(artifact, "latest")
    protected = frozenset(reasons)

    for tier, bucket_key in _TIERS:
        for artifact in _select_buckets(ordered, getattr(policy, tier), bucket_key):
            mark(artifact, tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items()},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} is marked for deletion")
        if artifact.name in kept:
            raise ValueError(f"artifact {artifact.name!r} is both kept and pruned")
