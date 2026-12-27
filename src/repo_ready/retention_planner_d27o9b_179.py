"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into *keep* and *prune* sets.  Every
timestamp must be timezone-aware; it is normalised to UTC before bucketing so
artifacts produced in different zones land in the same calendar buckets.

For each tier of :class:`RetentionPolicy` (hourly, daily, weekly, monthly) the
artifacts are walked newest first and the newest artifact of each distinct
bucket is kept until the tier's count of buckets is filled:

- hourly: UTC calendar hour;
- daily: UTC calendar date;
- weekly: ISO year and week (weeks start on Monday);
- monthly: UTC calendar year and month.

Two safety rules apply regardless of the tier counts, even when all are zero:

- pinned artifacts are always kept;
- the ``keep_latest`` newest artifacts are always kept.

Pinned and latest-N artifacts are *protected*.  ``verify_plan`` asserts that
no protected artifact is ever pruned and that ``reclaimed_bytes`` equals the
total size of the prune set; ``plan_retention`` runs it before returning.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "Artifact",
    "RetentionPlan",
    "RetentionPolicy",
    "RetentionSafetyError",
    "plan_retention",
    "verify_plan",
]


class RetentionSafetyError(AssertionError):
    """Raised when a plan would delete a protected artifact or is inconsistent."""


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
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    protected: frozenset[str]
    reasons: dict[str, tuple[str, ...]]
    reclaimed_bytes: int


_TIERS: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", lambda ts: (ts.year, ts.month, ts.day, ts.hour)),
    ("daily", lambda ts: ts.date()),
    ("weekly", lambda ts: ts.isocalendar()[:2]),
    ("monthly", lambda ts: (ts.year, ts.month)),
)


def _utc(artifact: Artifact) -> datetime:
    ts = artifact.created_at
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return ts.astimezone(timezone.utc)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen.add(artifact.name)
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has a negative size")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    _validate(items)
    # Newest first; ties broken by name so the plan is deterministic.
    ordered = sorted(items, key=lambda a: a.name)
    ordered.sort(key=_utc, reverse=True)

    reasons: dict[str, list[str]] = {a.name: [] for a in ordered}
    for artifact in ordered:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
    for artifact in ordered[: policy.keep_latest]:
        reasons[artifact.name].append("latest")
    protected = frozenset(name for name, why in reasons.items() if why)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[Hashable] = set()
        for artifact in ordered:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(tier)

    keep = tuple(a for a in ordered if reasons[a.name])
    prune = tuple(a for a in ordered if not reasons[a.name])
    plan = RetentionPlan(
        keep=keep,
        prune=prune,
        protected=protected,
        reasons={a.name: tuple(reasons[a.name]) for a in keep},
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise :class:`RetentionSafetyError` if ``plan`` is unsafe or inconsistent."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(f"protected artifact {artifact.name!r} marked for deletion")
    kept = {a.name for a in plan.keep}
    if kept & {a.name for a in plan.prune}:
        raise RetentionSafetyError("an artifact is both kept and pruned")
    if not plan.protected <= kept:
        raise RetentionSafetyError("a protected artifact is missing from the keep set")
    if plan.reclaimed_bytes != sum(a.size_bytes for a in plan.prune):
        raise RetentionSafetyError("reclaimed bytes do not match the prune set")
