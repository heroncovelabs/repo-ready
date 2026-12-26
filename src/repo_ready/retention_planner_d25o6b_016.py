"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` splits artifacts into ``keep`` and ``prune`` tuples.  An
artifact is kept when any of these hold:

- it is pinned (pins always win);
- it is among the ``min_latest`` newest artifacts (safety floor);
- it is the newest artifact of one of the most recent ``hourly`` UTC hours,
  ``daily`` UTC days, ``weekly`` ISO weeks, or ``monthly`` UTC months that
  contain artifacts.

Timestamps must be timezone-aware; they are normalised to UTC before bucketing.
Naive timestamps raise ``ValueError`` rather than being guessed at.  Both
output tuples are sorted newest first.  ``reclaimed_bytes`` is the total size
of the pruned artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Hashable, Iterable


@dataclass(frozen=True)
class Artifact:
    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False


@dataclass(frozen=True)
class RetentionPolicy:
    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]

    @property
    def reclaimed_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.prune)


def _utc(artifact: Artifact) -> datetime:
    if artifact.created_at.tzinfo is None or artifact.created_at.utcoffset() is None:
        raise ValueError(f"artifact {artifact.name!r} has a naive timestamp")
    return artifact.created_at.astimezone(timezone.utc)


def _hour_bucket(moment: datetime) -> Hashable:
    return moment.replace(minute=0, second=0, microsecond=0)


def _day_bucket(moment: datetime) -> Hashable:
    return moment.date()


def _week_bucket(moment: datetime) -> Hashable:
    iso_year, iso_week, _ = moment.isocalendar()
    return (iso_year, iso_week)


def _month_bucket(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


def _select_buckets(
    newest_first: Iterable[Artifact],
    count: int,
    bucket_of: Callable[[datetime], Hashable],
) -> set[str]:
    """Return names of the newest artifact in each of the ``count`` latest buckets."""
    chosen: set[str] = set()
    seen: set[Hashable] = set()
    if count <= 0:
        return chosen
    for artifact in newest_first:
        bucket = bucket_of(_utc(artifact))
        if bucket in seen:
            continue
        if len(seen) >= count:
            break
        seen.add(bucket)
        chosen.add(artifact.name)
    return chosen


def plan_retention(
    artifacts: Iterable[Artifact],
    policy: RetentionPolicy | None = None,
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``."""
    policy = policy or RetentionPolicy()
    for label, value in (
        ("hourly", policy.hourly),
        ("daily", policy.daily),
        ("weekly", policy.weekly),
        ("monthly", policy.monthly),
        ("min_latest", policy.min_latest),
    ):
        if value < 0:
            raise ValueError(f"{label} must be >= 0, got {value}")

    items = list(artifacts)
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")
    for artifact in items:
        if artifact.size_bytes < 0:
            raise ValueError(f"artifact {artifact.name!r} has negative size")
        _utc(artifact)

    newest_first = sorted(items, key=lambda a: (_utc(a), a.name), reverse=True)

    keep_names: set[str] = {a.name for a in newest_first if a.pinned}
    keep_names.update(a.name for a in newest_first[: policy.min_latest])
    keep_names |= _select_buckets(newest_first, policy.hourly, _hour_bucket)
    keep_names |= _select_buckets(newest_first, policy.daily, _day_bucket)
    keep_names |= _select_buckets(newest_first, policy.weekly, _week_bucket)
    keep_names |= _select_buckets(newest_first, policy.monthly, _month_bucket)

    keep = tuple(a for a in newest_first if a.name in keep_names)
    prune = tuple(a for a in newest_first if a.name not in keep_names)
    return RetentionPlan(keep=keep, prune=prune)
