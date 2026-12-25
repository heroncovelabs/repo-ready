"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies artifacts into ``keep`` and ``prune`` sets using
grandfather-father-son buckets evaluated in UTC:

- ``hourly``: the newest artifact in each of the most recent N distinct hours;
- ``daily``: the newest artifact in each of the most recent N distinct days;
- ``weekly``: the newest artifact in each of the most recent N ISO weeks
  (weeks start on Monday);
- ``monthly``: the newest artifact in each of the most recent N calendar months.

Two protections are applied on top of the bucket counts and can never be
overridden by a zero retention count:

- every artifact with ``pinned=True`` is kept;
- the ``latest_min`` newest artifacts form a safety floor and are always kept.

Timestamps must be timezone-aware; naive datetimes are rejected rather than
guessed at.  The planner is pure: it never touches the filesystem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from collections.abc import Callable, Iterable


@dataclass(frozen=True)
class Artifact:
    """A build artifact identified by ``name`` and created at ``created_at``."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and safety floor.  All values must be non-negative."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    latest_min: int = 0

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "latest_min"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: ``keep`` and ``prune`` are newest-first tuples.

    ``reclaimed_bytes`` is the total size of the pruned artifacts.
    """

    keep: tuple[Artifact, ...] = field(default_factory=tuple)
    prune: tuple[Artifact, ...] = field(default_factory=tuple)

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _to_utc(artifact: Artifact) -> datetime:
    stamp = artifact.created_at
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return stamp.astimezone(timezone.utc)


def _hour_key(stamp: datetime) -> tuple[int, int, int, int]:
    return (stamp.year, stamp.month, stamp.day, stamp.hour)


def _day_key(stamp: datetime) -> tuple[int, int, int]:
    return (stamp.year, stamp.month, stamp.day)


def _week_key(stamp: datetime) -> tuple[int, int]:
    iso_year, iso_week, _ = stamp.isocalendar()
    return (iso_year, iso_week)


def _month_key(stamp: datetime) -> tuple[int, int]:
    return (stamp.year, stamp.month)


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``ValueError`` for duplicate names, naive timestamps, or negative
    sizes.
    """
    items = list(artifacts)
    seen_names: set[str] = set()
    for artifact in items:
        if artifact.name in seen_names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        seen_names.add(artifact.name)
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size")

    stamps = {artifact.name: _to_utc(artifact) for artifact in items}
    ordered = sorted(items, key=lambda a: (stamps[a.name], a.name), reverse=True)

    keep: set[str] = {a.name for a in ordered if a.pinned}
    keep.update(a.name for a in ordered[: policy.latest_min])

    bucket_rules: tuple[tuple[Callable[[datetime], object], int], ...] = (
        (_hour_key, policy.hourly),
        (_day_key, policy.daily),
        (_week_key, policy.weekly),
        (_month_key, policy.monthly),
    )
    for key_fn, count in bucket_rules:
        buckets: set[object] = set()
        for artifact in ordered:
            # Ordered newest-first, so the first artifact seen in a bucket is
            # the newest one in that bucket.
            key = key_fn(stamps[artifact.name])
            if key in buckets:
                continue
            if len(buckets) < count:
                keep.add(artifact.name)
            buckets.add(key)

    kept = tuple(a for a in ordered if a.name in keep)
    pruned = tuple(a for a in ordered if a.name not in keep)

    for artifact in pruned:
        if artifact.pinned:
            raise RuntimeError(f"pinned artifact {artifact.name!r} marked for pruning")

    return RetentionPlan(keep=kept, prune=pruned)
