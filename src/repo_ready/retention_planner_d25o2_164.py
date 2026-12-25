"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits a collection of :class:`Artifact` records into keep
and prune sets according to a :class:`RetentionPolicy`:

- ``hourly``, ``daily``, ``weekly`` and ``monthly`` give the number of distinct
  UTC buckets (clock hour, calendar day, ISO week, calendar month) for which the
  newest artifact is kept.  Buckets are counted from the newest artifact
  backwards and only buckets that actually contain an artifact count;
- ``keep_latest`` is a safety floor: the newest N artifacts are always kept,
  even when every bucket count is zero;
- pinned artifacts are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant lands in the same bucket whatever offset it was
recorded with.  The plan records why each artifact is kept, how many bytes the
prune set reclaims, and is verified so that no pinned or floor-protected
artifact can ever be marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention", "verify_plan"]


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
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> Hashable:
    return moment.date()


def _week_bucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def _to_utc(artifact: Artifact) -> datetime:
    moment = artifact.created_at
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use timezone-aware datetimes")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size {size!r}")


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RuntimeError`` if a pinned or protected artifact is in the prune set."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RuntimeError(f"refusing to prune protected artifact {artifact.name!r}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets, newest first."""
    items = list(artifacts)
    _validate(items)
    utc = {artifact.name: _to_utc(artifact) for artifact in items}
    ordered = sorted(items, key=lambda artifact: (utc[artifact.name], artifact.name), reverse=True)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(utc[artifact.name])
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(tier)

    protected = frozenset(
        name for name, why in reasons.items() if "pinned" in why or "latest" in why
    )
    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan
