"""Plan grandfather-father-son (GFS) retention for timestamped build artifacts.

``plan_retention`` splits artifacts into keep and prune sets.  For each of the
hourly, daily, weekly and monthly tiers it walks artifacts newest-first and
keeps the newest artifact of each distinct UTC bucket until the tier's count
is reached.  Buckets are the UTC calendar hour, the UTC calendar day, the ISO
week (Monday start) and the UTC calendar month.

Two safety rules apply regardless of the tier counts, even when all are zero:

- pinned artifacts are always kept;
- the newest ``keep_latest`` artifacts (at least one) are always kept.

Timestamps must be timezone-aware; they are normalised to UTC before
bucketing.  Every plan is checked by ``verify_plan`` before it is returned, so
a pinned or protected artifact can never appear in the prune set.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

BucketKey = tuple[int, ...]


class RetentionSafetyError(RuntimeError):
    """Raised when a plan would delete a pinned or protected artifact."""


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts per GFS tier plus the latest-N safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    keep_latest: int = 1

    def __post_init__(self) -> None:
        for tier in ("hourly", "daily", "weekly", "monthly"):
            if getattr(self, tier) < 0:
                raise ValueError(f"{tier} must be >= 0")
        if self.keep_latest < 1:
            raise ValueError("keep_latest must be >= 1")


@dataclass(frozen=True)
class RetentionPlan:
    """Outcome of applying a policy.

    ``keep`` and ``prune`` are sorted newest-first; ``reasons`` maps each kept
    artifact name to the rules that retained it; ``protected`` holds the names
    covered by the pin or latest-N safety rules.
    """

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reasons: dict[str, tuple[str, ...]]
    protected: frozenset[str]

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour(ts: datetime) -> BucketKey:
    return (ts.year, ts.month, ts.day, ts.hour)


def _day(ts: datetime) -> BucketKey:
    return (ts.year, ts.month, ts.day)


def _week(ts: datetime) -> BucketKey:
    iso = ts.isocalendar()
    return (iso.year, iso.week)


def _month(ts: datetime) -> BucketKey:
    return (ts.year, ts.month)


_TIERS: tuple[tuple[str, Callable[[datetime], BucketKey]], ...] = (
    ("hourly", _hour),
    ("daily", _day),
    ("weekly", _week),
    ("monthly", _month),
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
        _utc(artifact)


def verify_plan(plan: RetentionPlan) -> None:
    """Raise ``RetentionSafetyError`` if any pinned or protected artifact is pruned."""
    for artifact in plan.prune:
        if artifact.pinned or artifact.name in plan.protected:
            raise RetentionSafetyError(
                f"plan would delete protected artifact {artifact.name!r}"
            )


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    items = list(artifacts)
    _validate(items)
    newest_first = sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)

    reasons: dict[str, list[str]] = {}

    def keep(artifact: Artifact, reason: str) -> None:
        reasons.setdefault(artifact.name, []).append(reason)

    for artifact in newest_first[: policy.keep_latest]:
        keep(artifact, "latest")
    for artifact in newest_first:
        if artifact.pinned:
            keep(artifact, "pinned")
    protected = frozenset(reasons)

    for tier, bucket_of in _TIERS:
        limit = getattr(policy, tier)
        buckets: set[BucketKey] = set()
        for artifact in newest_first:
            if len(buckets) >= limit:
                break
            bucket = bucket_of(_utc(artifact))
            if bucket not in buckets:
                buckets.add(bucket)
                keep(artifact, tier)

    plan = RetentionPlan(
        keep=tuple(a for a in newest_first if a.name in reasons),
        prune=tuple(a for a in newest_first if a.name not in reasons),
        reasons={name: tuple(why) for name, why in reasons.items()},
        protected=protected,
    )
    verify_plan(plan)
    return plan
