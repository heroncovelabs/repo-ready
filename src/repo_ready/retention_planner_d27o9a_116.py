"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` sorts artifacts newest first and walks four tiers:

- ``hourly``: keep the newest artifact of each of the latest N UTC hours;
- ``daily``: the same per UTC calendar day;
- ``weekly``: the same per ISO week (Monday to Sunday, UTC);
- ``monthly``: the same per UTC calendar month.

Buckets are counted only when they contain an artifact, so a gap in builds
does not consume retention slots.  On top of the tiers two safety rules always
apply, even when every tier count is zero:

- pinned artifacts are never pruned;
- the ``keep_latest`` newest artifacts are never pruned (the safety floor).

Timestamps must be timezone-aware; they are normalised to UTC before bucketing
so the same instant lands in the same bucket regardless of its offset.  The
returned plan lists kept and pruned artifacts, the reasons each artifact was
kept and the bytes reclaimed by the prune set.  ``verify_plan`` re-checks that
no pinned or protected artifact was marked for deletion and is run on every
plan before it is returned.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = ["Artifact", "RetentionPlan", "RetentionPolicy", "plan_retention", "verify_plan"]

PINNED = "pinned"
LATEST = "latest"


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return moment.date()


def _week_key(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


# Tier name and the function mapping a UTC timestamp to its bucket.
_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_key),
    ("daily", _day_key),
    ("weekly", _week_key),
    ("monthly", _month_key),
)


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp; use a timezone-aware one")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has a negative size")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            if getattr(self, name) < 0:
                raise ValueError(f"retention count {name!r} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    protected: frozenset[str] = frozenset()

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    ordered = sorted(artifacts, key=lambda artifact: (artifact.created_at, artifact.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(LATEST)
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(tier)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in ordered if reasons[artifact.name]),
        prune=tuple(artifact for artifact in ordered if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if a pinned or protected artifact is marked for deletion."""
    unsafe = sorted(
        artifact.name for artifact in plan.prune if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise ValueError(f"protected artifacts marked for deletion: {', '.join(unsafe)}")
