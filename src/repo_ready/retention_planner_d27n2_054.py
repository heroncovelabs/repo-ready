"""GFS retention planner: decide which build artifacts to keep or prune.

A grandfather-father-son (GFS) policy keeps the newest artifact in each of the
most recent ``hourly`` hours, ``daily`` days, ``weekly`` ISO weeks and
``monthly`` calendar months.  Buckets are computed on UTC timestamps, so
artifacts created with any timezone offset land in the same bucket as their
UTC instant.  Naive timestamps are rejected because their bucket is ambiguous.

Two protections apply regardless of the tier counts, even when all are zero:

* pinned artifacts are always kept;
* the newest ``keep_latest`` artifacts form a safety floor and are always kept.

:func:`plan_retention` returns a :class:`RetentionPlan` with the keep and prune
sets, the reasons each artifact is kept, and the bytes reclaimed by pruning.
:func:`verify_plan` re-checks that no pinned or protected artifact was marked
for deletion; ``plan_retention`` runs it before returning.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

REASON_PINNED = "pinned"
REASON_LATEST = "latest"
REASON_HOURLY = "hourly"
REASON_DAILY = "daily"
REASON_WEEKLY = "weekly"
REASON_MONTHLY = "monthly"


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` with a timezone-aware timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"artifact {self.name!r} size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} size_bytes must be >= 0")

    @property
    def created_at_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


@dataclass(frozen=True)
class RetentionPolicy:
    """Per-tier bucket counts plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of applying a policy; ``keep`` and ``prune`` are newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: Mapping[str, tuple[str, ...]]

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
    (REASON_HOURLY, _hour_bucket),
    (REASON_DAILY, _day_bucket),
    (REASON_WEEKLY, _week_bucket),
    (REASON_MONTHLY, _month_bucket),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Each tier walks artifacts newest first and keeps the newest artifact of
    each distinct UTC bucket until it has kept ``count`` buckets.  Raises
    ``ValueError`` when two artifacts share a name.
    """
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    names = [artifact.name for artifact in ordered]
    if len(names) != len(set(names)):
        raise ValueError("artifact names must be unique")

    reasons: dict[str, list[str]] = {name: [] for name in names}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append(REASON_LATEST)

    for reason, bucket_of in _TIERS:
        count = getattr(policy, reason)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= count:
                break
            bucket = bucket_of(artifact.created_at_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons[artifact.name].append(reason)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if reasons[a.name]),
        prune=tuple(a for a in ordered if not reasons[a.name]),
        reasons={name: tuple(found) for name, found in reasons.items() if found},
    )
    verify_plan(plan, ordered, policy)
    return plan


def verify_plan(
    plan: RetentionPlan, artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> None:
    """Raise ``AssertionError`` if ``plan`` would delete a pinned or protected artifact."""
    ordered = sorted(artifacts, key=lambda a: (a.created_at_utc, a.name), reverse=True)
    protected = {a.name for a in ordered if a.pinned}
    protected.update(a.name for a in ordered[: policy.keep_latest])
    pruned = {a.name for a in plan.prune}
    violations = sorted(protected & pruned)
    if violations:
        raise AssertionError(f"protected artifacts marked for deletion: {violations}")
    kept = {a.name for a in plan.keep}
    if kept & pruned:
        raise AssertionError(f"artifacts both kept and pruned: {sorted(kept & pruned)}")
