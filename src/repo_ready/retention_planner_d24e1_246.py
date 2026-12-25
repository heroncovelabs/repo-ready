"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son buckets evaluated in UTC:

- ``hourly``: the newest artifact in each of the most recent ``hourly`` hours;
- ``daily``: the newest artifact in each of the most recent ``daily`` days;
- ``weekly``: the newest artifact in each of the most recent ``weekly`` ISO
  weeks (Monday-based);
- ``monthly``: the newest artifact in each of the most recent ``monthly``
  calendar months.

Independently of the bucket counts, pinned artifacts and the ``min_latest``
newest artifacts are always kept.  Artifacts are never deleted by this module;
the returned ``RetentionPlan`` only reports what would be pruned and how many
bytes that would reclaim.

Timestamps must be timezone-aware; naive datetimes raise ``ValueError``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

UTC = timezone.utc


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r} has a naive timestamp")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r} has negative size_bytes")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the latest-N safety floor; all values must be >= 0."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``; ``keep`` and ``prune`` are newest first."""

    keep: tuple[Artifact, ...] = field(default_factory=tuple)
    prune: tuple[Artifact, ...] = field(default_factory=tuple)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for pruning."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> tuple[int, ...]:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> tuple[int, ...]:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> tuple[int, ...]:
    iso_year, iso_week, _ = moment.isocalendar()
    return (iso_year, iso_week)


def _month_key(moment: datetime) -> tuple[int, ...]:
    return (moment.year, moment.month)


def _select_buckets(ordered: list[Artifact], key_of, count: int) -> set[str]:
    """Names of the newest artifact in each of the ``count`` newest buckets.

    ``ordered`` must be sorted newest first, so the first artifact seen in a
    bucket is that bucket's newest.
    """
    chosen: set[str] = set()
    seen: set[tuple[int, ...]] = set()
    for artifact in ordered:
        key = key_of(artifact.created_at.astimezone(UTC))
        if key in seen:
            continue
        if len(seen) >= count:
            break
        seen.add(key)
        chosen.add(artifact.name)
    return chosen


def plan_retention(
    artifacts: list[Artifact] | tuple[Artifact, ...],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Pinned artifacts and the ``policy.min_latest`` newest artifacts are always
    kept.  Artifact names must be unique.
    """
    if policy is None:
        policy = RetentionPolicy()

    names = [artifact.name for artifact in artifacts]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(
        artifacts,
        key=lambda artifact: (artifact.created_at.astimezone(UTC), artifact.name),
        reverse=True,
    )

    protected: set[str] = {artifact.name for artifact in ordered if artifact.pinned}
    protected.update(artifact.name for artifact in ordered[: policy.min_latest])
    protected.update(_select_buckets(ordered, _hour_key, policy.hourly))
    protected.update(_select_buckets(ordered, _day_key, policy.daily))
    protected.update(_select_buckets(ordered, _week_key, policy.weekly))
    protected.update(_select_buckets(ordered, _month_key, policy.monthly))

    keep = tuple(a for a in ordered if a.name in protected)
    prune = tuple(a for a in ordered if a.name not in protected)

    if any(a.pinned for a in prune):
        raise RuntimeError("pinned artifact selected for pruning")

    return RetentionPlan(keep=keep, prune=prune)
