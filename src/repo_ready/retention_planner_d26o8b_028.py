"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into keep and prune sets:

- each tier (``hourly``, ``daily``, ``weekly``, ``monthly``) keeps the newest
  artifact of each of its N most recent non-empty buckets.  Buckets are
  computed in UTC: hours, calendar days, ISO weeks and calendar months;
- the ``keep_latest`` safety floor always keeps the N newest artifacts, even
  when every tier count is zero;
- pinned artifacts are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing so the same instant expressed in different zones lands in the same
bucket.  The resulting :class:`RetentionPlan` reports the bytes reclaimed by
pruning, and :func:`verify_plan` asserts that no pinned or protected artifact
was marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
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
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of buckets to keep per tier plus the latest-N safety floor."""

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
    """Outcome of a retention run; artifacts are ordered newest first."""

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


def _to_utc(artifact: Artifact) -> datetime:
    moment = artifact.created_at
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use an aware datetime")
    return moment.astimezone(timezone.utc)


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"artifact {artifact.name!r} size_bytes must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size_bytes")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    # Newest first; the name breaks timestamp ties so the plan is deterministic.
    ordered = sorted(
        ((_to_utc(artifact), artifact) for artifact in artifacts),
        key=lambda pair: (pair[0], pair[1].name),
        reverse=True,
    )

    reasons: dict[str, list[str]] = {artifact.name: [] for _, artifact in ordered}
    protected: set[str] = set()

    for _, artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
            protected.add(artifact.name)

    for _, artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
        protected.add(artifact.name)

    for tier, bucket_key in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for moment, artifact in ordered:
            if len(buckets) >= limit:
                break
            key = bucket_key(moment)
            if key not in buckets:
                buckets.add(key)
                reasons[artifact.name].append(tier)

    keep = tuple(artifact for _, artifact in ordered if reasons[artifact.name])
    prune = tuple(artifact for _, artifact in ordered if not reasons[artifact.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=frozenset(protected),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if a pinned or protected artifact is marked for deletion."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} is marked for deletion")
    kept = {artifact.name for artifact in plan.keep}
    missing = sorted(plan.protected - kept)
    if missing:
        raise ValueError(f"protected artifacts missing from keep set: {', '.join(missing)}")
