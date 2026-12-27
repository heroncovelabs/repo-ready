"""GFS (hourly/daily/weekly/monthly) retention planning for build artifacts.

``plan_retention`` classifies timestamped artifacts into a keep set and a
prune set.  Retention works like grandfather-father-son rotation:

- For each granularity (hour, day, ISO week, month) the newest artifact in
  each bucket is kept, for the ``N`` most recent buckets that contain
  artifacts, where ``N`` is the configured count for that granularity.
- Buckets are computed in UTC.  Naive timestamps are rejected rather than
  guessed at.
- Pinned artifacts are always kept.
- The ``min_latest`` newest artifacts are always kept as a safety floor, even
  when every retention count is zero.

The planner is pure: it never touches the filesystem.  Reclaimed bytes are the
sum of the sizes of the artifacts marked for pruning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

__all__ = [
    "Artifact",
    "RetentionPolicy",
    "RetentionPlan",
    "plan_retention",
    "bucket_key",
]


@dataclass(frozen=True)
class Artifact:
    """A timestamped build artifact.

    ``created_at`` must be timezone-aware; it is normalised to UTC.
    """

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("artifact name must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class RetentionPolicy:
    """How many buckets of each granularity to keep, and the safety floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of ``plan_retention``.

    ``keep`` and ``prune`` are sorted by ``(created_at, name)``.
    ``protected`` is the subset of ``keep`` kept by pins or the latest-N floor
    rather than by a GFS bucket.
    """

    keep: Tuple[Artifact, ...]
    prune: Tuple[Artifact, ...]
    protected: Tuple[Artifact, ...]
    reclaimed_bytes: int = field(default=0)

    @property
    def keep_names(self) -> List[str]:
        return [a.name for a in self.keep]

    @property
    def prune_names(self) -> List[str]:
        return [a.name for a in self.prune]


def bucket_key(granularity: str, when: datetime) -> Hashable:
    """Return the bucket identifier for ``when`` at ``granularity`` in UTC."""
    if when.tzinfo is None or when.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    utc = when.astimezone(timezone.utc)
    if granularity == "hourly":
        return (utc.year, utc.month, utc.day, utc.hour)
    if granularity == "daily":
        return (utc.year, utc.month, utc.day)
    if granularity == "weekly":
        iso = utc.isocalendar()
        return (iso[0], iso[1])
    if granularity == "monthly":
        return (utc.year, utc.month)
    raise ValueError(f"unknown granularity {granularity!r}")


_GRANULARITIES = ("hourly", "daily", "weekly", "monthly")


def _gfs_keep_names(artifacts: Sequence[Artifact], policy: RetentionPolicy) -> Set[str]:
    """Names kept by GFS buckets: newest artifact in each of the N newest buckets."""
    kept: Set[str] = set()
    for granularity in _GRANULARITIES:
        count = getattr(policy, granularity)
        if count == 0:
            continue
        newest_per_bucket: Dict[Hashable, Artifact] = {}
        # Artifacts are visited newest-first, so the first seen per bucket wins.
        for art in artifacts:
            key = bucket_key(granularity, art.created_at)
            if key not in newest_per_bucket:
                newest_per_bucket[key] = art
        # Buckets ordered newest-first by the newest artifact they contain.
        recent = sorted(newest_per_bucket.values(), key=_sort_key, reverse=True)
        for art in recent[:count]:
            kept.add(art.name)
    return kept


def _sort_key(art: Artifact) -> Tuple[datetime, str]:
    return (art.created_at, art.name)


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: Optional[RetentionPolicy] = None,
) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` on duplicate artifact names.  Pinned artifacts and the
    ``min_latest`` newest artifacts are never pruned.
    """
    policy = policy or RetentionPolicy()
    items = list(artifacts)

    seen: Set[str] = set()
    for art in items:
        if art.name in seen:
            raise ValueError(f"duplicate artifact name {art.name!r}")
        seen.add(art.name)

    ordered = sorted(items, key=_sort_key, reverse=True)  # newest first

    pinned = {a.name for a in ordered if a.pinned}
    floor = {a.name for a in ordered[: policy.min_latest]}
    gfs = _gfs_keep_names(ordered, policy)

    keep_names = pinned | floor | gfs
    protected_names = pinned | floor

    keep = tuple(sorted((a for a in ordered if a.name in keep_names), key=_sort_key))
    prune = tuple(sorted((a for a in ordered if a.name not in keep_names), key=_sort_key))
    protected = tuple(sorted((a for a in ordered if a.name in protected_names), key=_sort_key))

    # Invariant check: a pinned or protected artifact must never be pruned.
    pruned_names = {a.name for a in prune}
    if pruned_names & protected_names:
        raise AssertionError("internal error: protected artifact marked for pruning")

    return RetentionPlan(
        keep=keep,
        prune=prune,
        protected=protected,
        reclaimed_bytes=sum(a.size_bytes for a in prune),
    )
