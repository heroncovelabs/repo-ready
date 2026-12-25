"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits a collection of :class:`Artifact` records into keep
and prune sets according to a :class:`RetentionPolicy`:

- for each tier (hourly, daily, weekly, monthly) the newest artifact of each of
  the ``N`` most recent UTC buckets that contain an artifact is kept, where a
  bucket is a calendar hour, day, ISO week or month;
- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts form a safety floor that is kept even
  when every tier count is zero.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing
so equivalent instants in different zones land in the same bucket.  Every plan
is checked with :func:`verify_plan` before it is returned, so a pinned or
protected artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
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
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day)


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


def _validate(artifacts: Iterable[Artifact]) -> list[Artifact]:
    items = list(artifacts)
    seen: set[str] = set()
    for artifact in items:
        if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name!r} has an invalid size {size!r}")
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
    return items


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = _validate(artifacts)
    # Newest first; the name breaks ties so identical input yields an identical plan.
    newest_first = sorted(items, key=lambda a: a.name)
    newest_first.sort(key=lambda a: a.created_at, reverse=True)

    reasons: dict[str, list[str]] = {}

    def keep(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    protected: set[str] = set()
    for artifact in newest_first:
        if artifact.pinned:
            keep(artifact, "pinned")
            protected.add(artifact.name)
    for artifact in newest_first[: policy.keep_latest]:
        keep(artifact, "latest")
        protected.add(artifact.name)

    for tier, bucket_key in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in newest_first:
            if len(buckets) >= limit:
                break
            key = bucket_key(artifact.created_at.astimezone(timezone.utc))
            if key not in buckets:
                buckets.add(key)
                keep(artifact, tier)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if a.name in reasons),
        prune=tuple(a for a in newest_first if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=frozenset(protected),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if a pinned or protected artifact would be pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RuntimeError(f"protected artifact {artifact.name!r} is marked for deletion")
