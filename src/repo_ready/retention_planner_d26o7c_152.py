"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets:

- each of the ``hourly``, ``daily``, ``weekly`` and ``monthly`` counts keeps
  the newest artifact of that many distinct, most recent UTC buckets (an hour,
  a calendar day, an ISO week, a calendar month) that contain artifacts;
- the newest ``keep_latest`` artifacts are always kept as a safety floor;
- pinned artifacts are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing, so the same instant always lands in the same bucket regardless of
the offset it was recorded with.  Before a plan is returned it is checked by
:func:`verify_plan`, which refuses any plan that would delete a pinned or
protected artifact.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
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


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)
        if artifact.created_at.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int):
            raise ValueError(f"artifact {artifact.name!r} size_bytes must be an integer")
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size_bytes")


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if the plan would delete a pinned or protected artifact."""
    unsafe = sorted(
        artifact.name for artifact in plan.prune if artifact.pinned or artifact.name in plan.protected
    )
    if unsafe:
        raise ValueError(f"plan would prune protected artifacts: {', '.join(unsafe)}")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    # Newest first; ties broken by name so the plan does not depend on input order.
    ordered = sorted(
        artifacts,
        key=lambda a: (-a.created_at.timestamp(), a.name),
    )
    reasons: dict[str, list[str]] = {}

    for artifact in ordered:
        if artifact.pinned:
            reasons.setdefault(artifact.name, []).append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons.setdefault(artifact.name, []).append("latest")
    protected = frozenset(reasons)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        seen: set[Hashable] = set()
        for artifact in ordered:
            if len(seen) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in seen:
                seen.add(bucket)
                reasons.setdefault(artifact.name, []).append(tier)

    plan = RetentionPlan(
        keep=tuple(a for a in ordered if a.name in reasons),
        prune=tuple(a for a in ordered if a.name not in reasons),
        reasons={name: tuple(tiers) for name, tiers in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan
