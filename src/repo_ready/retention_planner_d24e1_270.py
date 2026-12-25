"""Plan which timestamped build artifacts to keep under GFS retention rules.

``plan_retention`` classifies artifacts into a keep set and a prune set.
Buckets are computed in UTC so results do not depend on the host timezone:

- hourly: the newest artifact in each of the ``hourly`` most recent UTC hours;
- daily: the newest artifact in each of the ``daily`` most recent UTC days;
- weekly: the newest artifact in each of the ``weekly`` most recent ISO weeks
  (Monday to Sunday);
- monthly: the newest artifact in each of the ``monthly`` most recent UTC
  months.

Two safeguards are applied on top of the counts and are never overridden:
pinned artifacts are always kept, and the ``min_latest`` newest artifacts are
always kept, even when every retention count is zero.

Naive datetimes are rejected rather than guessed at, and duplicate artifact
names are rejected so a prune decision can never refer to two artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Hashable, Iterable


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation timestamp."""

    name: str
    created_at: datetime
    size_bytes: int
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError(f"created_at for {self.name!r} must be timezone-aware")
        if not isinstance(self.size_bytes, int) or isinstance(self.size_bytes, bool):
            raise TypeError("size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must not be negative")


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of hourly, daily, weekly and monthly buckets to keep, plus the latest-N floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 0

    def __post_init__(self) -> None:
        for field_name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{field_name} must be an int")
            if value < 0:
                raise ValueError(f"{field_name} must not be negative")


@dataclass(frozen=True)
class RetentionPlan:
    """Result of planning: ``keep`` and ``prune`` partition the input artifacts."""

    keep: tuple[Artifact, ...] = field(default_factory=tuple)
    prune: tuple[Artifact, ...] = field(default_factory=tuple)

    @property
    def reclaimed_bytes(self) -> int:
        """Total size of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(dt: datetime) -> Hashable:
    return (dt.year, dt.month, dt.day, dt.hour)


def _day_key(dt: datetime) -> Hashable:
    return (dt.year, dt.month, dt.day)


def _week_key(dt: datetime) -> Hashable:
    iso = dt.isocalendar()
    return (iso[0], iso[1])


def _month_key(dt: datetime) -> Hashable:
    return (dt.year, dt.month)


def _select_buckets(
    newest_first: list[tuple[Artifact, datetime]],
    count: int,
    key: Callable[[datetime], Hashable],
) -> set[str]:
    """Return names of the newest artifact in each of the ``count`` most recent buckets."""
    selected: set[str] = set()
    if count == 0:
        return selected
    seen: list[Hashable] = []
    for artifact, utc_time in newest_first:
        bucket = key(utc_time)
        if bucket in seen:
            continue
        if len(seen) == count:
            break
        seen.append(bucket)
        selected.add(artifact.name)
    return selected


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets according to ``policy``.

    Pinned artifacts and the ``policy.min_latest`` newest artifacts are always
    kept. Each returned tuple is ordered newest first.
    """
    items = list(artifacts)
    names = [artifact.name for artifact in items]
    if len(set(names)) != len(names):
        raise ValueError("artifact names must be unique")

    # Normalise to UTC and sort newest first; name breaks ties deterministically.
    ordered = sorted(
        ((artifact, artifact.created_at.astimezone(timezone.utc)) for artifact in items),
        key=lambda pair: (pair[1], pair[0].name),
        reverse=True,
    )

    keep_names: set[str] = {artifact.name for artifact in items if artifact.pinned}
    keep_names.update(artifact.name for artifact, _ in ordered[: policy.min_latest])
    keep_names |= _select_buckets(ordered, policy.hourly, _hour_key)
    keep_names |= _select_buckets(ordered, policy.daily, _day_key)
    keep_names |= _select_buckets(ordered, policy.weekly, _week_key)
    keep_names |= _select_buckets(ordered, policy.monthly, _month_key)

    keep = tuple(artifact for artifact, _ in ordered if artifact.name in keep_names)
    prune = tuple(artifact for artifact, _ in ordered if artifact.name not in keep_names)
    return RetentionPlan(keep=keep, prune=prune)
