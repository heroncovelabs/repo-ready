"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  Every artifact
carries a timezone-aware ``created_at`` timestamp that is normalised to UTC
before bucketing, so the same instant always lands in the same bucket no
matter which offset it was recorded with.

For each granularity the newest artifact of each of the most recent ``N``
distinct buckets is kept:

- ``hourly``: UTC calendar hour;
- ``daily``: UTC calendar day;
- ``weekly``: ISO-8601 week (Monday to Sunday);
- ``monthly``: UTC calendar month.

Independently of those counts, pinned artifacts and the ``keep_latest`` newest
artifacts are always kept, even when every count is zero.  Each kept artifact
lists every reason it survived.  The plan reports the bytes reclaimed by
pruning and is checked by ``verify_plan`` before it is returned, so a pinned or
protected artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]

REASON_PINNED = "pinned"
REASON_LATEST = "latest"


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} needs a timezone-aware timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size")

    @property
    def created_utc(self) -> datetime:
        return self.created_at.astimezone(timezone.utc)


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
                raise ValueError(f"{name} must be >= 0")


@dataclass
class RetentionPlan:
    keep: list[Artifact]
    prune: list[Artifact]
    reasons: dict[str, list[str]]
    protected: frozenset[str] = field(default_factory=frozenset)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)

    @property
    def retained_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.keep)


def _hour_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day)


def _week_bucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso[0], iso[1])


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(items, key=lambda a: a.name)
    ordered.sort(key=lambda a: a.created_utc, reverse=True)

    reasons: dict[str, list[str]] = {}
    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append(REASON_PINNED)
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append(REASON_LATEST)
    protected = frozenset(reasons)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_utc)
            if bucket not in seen:
                seen.add(bucket)
                reasons.setdefault(artifact.name, []).append(tier)

    plan = RetentionPlan(
        keep=[a for a in ordered if a.name in reasons],
        prune=[a for a in ordered if a.name not in reasons],
        reasons=reasons,
        protected=protected,
    )
    verify_plan(plan, items)
    return plan


def verify_plan(plan: RetentionPlan, artifacts: Iterable[Artifact]) -> None:
    """Raise ``RetentionSafetyError`` if the plan deletes a pinned or protected artifact."""
    pruned = {artifact.name for artifact in plan.prune}
    kept = {artifact.name for artifact in plan.keep}
    if pruned & kept:
        raise RetentionSafetyError(f"artifacts both kept and pruned: {sorted(pruned & kept)}")
    unsafe = sorted(
        artifact.name
        for artifact in artifacts
        if artifact.name in pruned and (artifact.pinned or artifact.name in plan.protected)
    )
    if unsafe:
        raise RetentionSafetyError(f"plan would delete protected artifacts: {unsafe}")
