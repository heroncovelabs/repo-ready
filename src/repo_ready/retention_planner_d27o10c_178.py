"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` classifies :class:`Artifact` records into ``keep`` and
``prune`` tuples using a :class:`RetentionPolicy` with grandfather-father-son
counts:

- ``hourly``: the newest artifact of each of the most recent ``hourly`` UTC
  hours that contain at least one artifact;
- ``daily``: the same per UTC calendar day;
- ``weekly``: the same per ISO week (weeks start on Monday, UTC);
- ``monthly``: the same per UTC calendar month.

Three protections apply on top of the counts and are never overridden:

- every pinned artifact is kept;
- the ``min_latest`` newest artifacts are kept, even when every count is zero;
- nothing else is kept.

Timestamps must be timezone-aware; they are compared in UTC.  ``reclaimed_bytes``
is the total ``size_bytes`` of the pruned artifacts.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["Artifact", "RetentionPolicy", "RetentionPlan", "plan_retention"]


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation time and size in bytes."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime) or self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be a timezone-aware datetime")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError(f"artifact {self.name!r}: size_bytes must be an integer")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must not be negative")
        if not isinstance(self.pinned, bool):
            raise ValueError(f"artifact {self.name!r}: pinned must be a boolean")


@dataclass(frozen=True)
class RetentionPolicy:
    """Bucket counts and the latest-N safety floor; all values must be non-negative ints."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            if not _is_count(getattr(self, field_name)):
                raise ValueError(f"{field_name} must be a non-negative integer")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of :func:`plan_retention`; both tuples are ordered newest first."""

    keep: tuple[Artifact, ...]
    prune: tuple[Artifact, ...]
    reclaimed_bytes: int


def _utc(moment: datetime) -> datetime:
    return moment.astimezone(timezone.utc)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> Hashable:
    iso_year, iso_week, _ = moment.isocalendar()
    return (iso_year, iso_week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


def _newest_per_bucket(
    ordered: list[Artifact], key: Callable[[datetime], Hashable], count: int
) -> list[Artifact]:
    """Return the newest artifact of the ``count`` most recent buckets."""
    if count == 0:
        return []
    newest: dict[Hashable, Artifact] = {}
    for artifact in ordered:
        # ``ordered`` is newest first, so the first artifact seen per bucket is its newest.
        newest.setdefault(key(_utc(artifact.created_at)), artifact)
    return list(newest.values())[:count]


def plan_retention(
    artifacts: Iterable[Artifact], policy: RetentionPolicy | None = None
) -> RetentionPlan:
    """Classify ``artifacts`` into keep and prune sets under ``policy``.

    Raises ``TypeError`` for a non-``Artifact`` item or a wrong policy type, and
    ``ValueError`` for duplicate artifact names.
    """
    if policy is None:
        policy = RetentionPolicy()
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    items = list(artifacts)
    for artifact in items:
        if not isinstance(artifact, Artifact):
            raise TypeError("artifacts must be Artifact instances")
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    ordered = sorted(items, key=lambda a: (_utc(a.created_at), a.name), reverse=True)

    keep = {artifact.name for artifact in ordered if artifact.pinned}
    keep.update(artifact.name for artifact in ordered[: policy.min_latest])
    rules = (
        (policy.hourly, _hour_key),
        (policy.daily, _day_key),
        (policy.weekly, _week_key),
        (policy.monthly, _month_key),
    )
    for count, key in rules:
        keep.update(artifact.name for artifact in _newest_per_bucket(ordered, key, count))

    kept = tuple(artifact for artifact in ordered if artifact.name in keep)
    pruned = tuple(artifact for artifact in ordered if artifact.name not in keep)
    return RetentionPlan(
        keep=kept,
        prune=pruned,
        reclaimed_bytes=sum(artifact.size_bytes for artifact in pruned),
    )
