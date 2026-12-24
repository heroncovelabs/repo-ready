"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` takes a sequence of :class:`Artifact` records and a
:class:`RetentionPolicy` and splits the artifacts into ``keep`` and ``prune``
sets.  Every timestamp must be timezone-aware; it is converted to UTC before
bucketing so the same instant always lands in the same bucket regardless of
the offset it was recorded with.

For each tier the newest artifact of a bucket represents that bucket, and the
``N`` most recent distinct buckets are kept:

- ``hourly``: one artifact per UTC hour;
- ``daily``: one artifact per UTC calendar day;
- ``weekly``: one artifact per ISO week (Monday to Sunday, UTC);
- ``monthly``: one artifact per UTC calendar month.

Independently of those counts, pinned artifacts and the ``keep_latest`` newest
artifacts are *protected*: they are always kept, even when every tier count is
zero.  ``verify_plan`` re-checks that no protected artifact was marked for
deletion and ``plan_retention`` runs it before returning.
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
        for field_name in ("hourly", "daily", "weekly", "monthly", "keep_latest"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def _to_utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp; use timezone-aware datetimes")
    return ts.astimezone(timezone.utc)


def _validate(artifacts: Sequence[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if isinstance(artifact.size_bytes, bool) or not isinstance(artifact.size_bytes, int) or artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} must have a non-negative integer size_bytes")


def plan_retention(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    _validate(artifacts)
    # Newest first; ties broken by name so the plan is independent of input order.
    ordered = sorted(artifacts, key=lambda a: a.name)
    ordered.sort(key=_to_utc, reverse=True)

    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in ordered}
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(_to_utc(artifact))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(tier)

    keep = tuple(artifact for artifact in ordered if reasons[artifact.name])
    prune = tuple(artifact for artifact in ordered if not reasons[artifact.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        protected=protected,
        reasons={name: tuple(why) for name, why in reasons.items() if why},
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    keep_names = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} is marked for deletion")
        if artifact.name in keep_names:
            raise ValueError(f"artifact {artifact.name!r} is in both keep and prune sets")
