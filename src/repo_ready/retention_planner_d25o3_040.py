"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` classifies artifacts into keep and prune sets.  Every
timestamp must be timezone-aware; it is normalised to UTC before bucketing so
artifacts produced in different zones land in the same calendar buckets.

For each granularity of :class:`RetentionPolicy` (hourly, daily, ISO weekly
and monthly) artifacts are walked newest first and the newest artifact of each
distinct bucket is kept until the configured number of buckets is reached.  On
top of that two safety rules always apply, even when every count is zero:

- pinned artifacts are never pruned;
- the ``keep_latest`` newest artifacts form a protected safety floor.

The resulting :class:`RetentionPlan` reports why each artifact is kept, how
many bytes pruning reclaims, and is checked by :func:`verify_plan` so that no
pinned or protected artifact can ever be marked for deletion.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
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


def _hour_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_bucket(moment: datetime) -> Hashable:
    return moment.date()


def _week_bucket(moment: datetime) -> Hashable:
    iso = moment.isocalendar()
    return (iso.year, iso.week)


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


_GRANULARITIES: tuple[tuple[str, Callable[[datetime], Hashable]], ...] = (
    ("hourly", _hour_bucket),
    ("daily", _day_bucket),
    ("weekly", _week_bucket),
    ("monthly", _month_bucket),
)


def _validate(artifacts: list[Artifact]) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            raise ValueError(f"duplicate artifact name: {artifact.name!r}")
        seen.add(artifact.name)
        moment = artifact.created_at
        if moment.tzinfo is None or moment.utcoffset() is None:
            raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
        size = artifact.size_bytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"artifact {artifact.name!r} has invalid size {size!r}")


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``."""
    items = list(artifacts)
    _validate(items)
    newest_first = sorted(
        items,
        key=lambda artifact: (artifact.created_at.astimezone(timezone.utc), artifact.name),
        reverse=True,
    )
    reasons: dict[str, list[str]] = {artifact.name: [] for artifact in newest_first}

    protected = frozenset(artifact.name for artifact in newest_first[: policy.keep_latest])
    for artifact in newest_first:
        if artifact.pinned:
            reasons[artifact.name].append("pinned")
        if artifact.name in protected:
            reasons[artifact.name].append("latest")

    for label, bucket_of in _GRANULARITIES:
        limit = getattr(policy, label)
        buckets: set[Hashable] = set()
        for artifact in newest_first:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(artifact.created_at.astimezone(timezone.utc))
            if bucket not in buckets:
                buckets.add(bucket)
                reasons[artifact.name].append(label)

    plan = RetentionPlan(
        keep=tuple(artifact for artifact in newest_first if reasons[artifact.name]),
        prune=tuple(artifact for artifact in newest_first if not reasons[artifact.name]),
        reasons={name: tuple(why) for name, why in reasons.items() if why},
        protected=protected,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``ValueError`` if ``plan`` would delete a pinned or protected artifact."""
    kept = {artifact.name for artifact in plan.keep}
    for artifact in plan.prune:
        if artifact.pinned:
            raise ValueError(f"pinned artifact {artifact.name!r} is marked for deletion")
        if artifact.name in plan.protected:
            raise ValueError(f"protected artifact {artifact.name!r} is marked for deletion")
        if artifact.name in kept:
            raise ValueError(f"artifact {artifact.name!r} is both kept and pruned")
