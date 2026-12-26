"""Plan which timestamped build artifacts to keep under GFS retention.

``plan_retention`` splits artifacts into a keep set and a prune set using
grandfather-father-son style buckets, all evaluated in UTC:

- ``hourly``: the newest artifact in each of the most recent N UTC hours;
- ``daily``: the newest artifact in each of the most recent N UTC days;
- ``weekly``: the newest artifact in each of the most recent N ISO weeks
  (Monday to Sunday);
- ``monthly``: the newest artifact in each of the most recent N UTC months.

Two kinds of artifacts are always kept, whatever the counts are:

- pinned artifacts (``Artifact.pinned``);
- the ``min_latest`` newest artifacts, a safety floor.

Timezone-aware timestamps in any offset are converted to UTC before
bucketing. Naive timestamps are rejected.  Reclaimed bytes are the sum of
``size_bytes`` over the prune set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Hashable, Iterable, List, Sequence

__all__ = ["Artifact", "RetentionPolicy", "RetentionPlan", "plan_retention"]


@dataclass(frozen=True)
class Artifact:
    """A build artifact with a timezone-aware creation timestamp."""

    name: str
    created_at: datetime
    size_bytes: int = 0
    pinned: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("artifact name must be a non-empty string")
        if not isinstance(self.created_at, datetime):
            raise TypeError(f"artifact {self.name!r}: created_at must be a datetime")
        if self.created_at.utcoffset() is None:
            raise ValueError(f"artifact {self.name!r}: created_at must be timezone-aware")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError(f"artifact {self.name!r}: size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError(f"artifact {self.name!r}: size_bytes must be >= 0")


@dataclass(frozen=True)
class RetentionPolicy:
    """Number of hourly, daily, weekly and monthly buckets to keep, plus the floor."""

    hourly: int = 0
    daily: int = 0
    weekly: int = 0
    monthly: int = 0
    min_latest: int = 1

    def __post_init__(self) -> None:
        for name in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be >= 0")


@dataclass
class RetentionPlan:
    """Result of ``plan_retention``; both lists are ordered newest first."""

    keep: List[Artifact] = field(default_factory=list)
    prune: List[Artifact] = field(default_factory=list)

    @property
    def reclaimed_bytes(self) -> int:
        """Total ``size_bytes`` of the artifacts marked for deletion."""
        return sum(artifact.size_bytes for artifact in self.prune)


def _hour_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day, moment.hour)


def _day_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month, moment.day)


def _week_key(moment: datetime) -> Hashable:
    iso_year, iso_week, _ = moment.isocalendar()
    return (iso_year, iso_week)


def _month_key(moment: datetime) -> Hashable:
    return (moment.year, moment.month)


def _select_buckets(
    order: Sequence[int],
    stamps: Sequence[datetime],
    limit: int,
    key_of: Callable[[datetime], Hashable],
) -> set:
    """Indices of the newest artifact in each of the ``limit`` newest buckets.

    ``order`` lists indices newest first, so bucket keys appear in
    non-increasing order and selection can stop once ``limit`` buckets are seen.
    """
    selected: set = set()
    seen: set = set()
    if limit == 0:
        return selected
    for index in order:
        key = key_of(stamps[index])
        if key in seen:
            continue
        if len(seen) >= limit:
            break
        seen.add(key)
        selected.add(index)
    return selected


def plan_retention(artifacts: Iterable[Artifact], policy: RetentionPolicy) -> RetentionPlan:
    """Split ``artifacts`` into keep and prune sets under ``policy``.

    Pinned artifacts and the ``policy.min_latest`` newest artifacts are always
    kept. Pinned artifacts also occupy their own GFS buckets like any other.
    Raises ``TypeError`` for wrong types and ``ValueError`` for duplicate names.
    """
    if not isinstance(policy, RetentionPolicy):
        raise TypeError("policy must be a RetentionPolicy")
    items = list(artifacts)
    names: set = set()
    for artifact in items:
        if not isinstance(artifact, Artifact):
            raise TypeError("artifacts must be Artifact instances")
        if artifact.name in names:
            raise ValueError(f"duplicate artifact name {artifact.name!r}")
        names.add(artifact.name)

    stamps = [artifact.created_at.astimezone(timezone.utc) for artifact in items]
    order = sorted(
        range(len(items)),
        key=lambda i: (stamps[i], items[i].name),
        reverse=True,
    )

    protected = {i for i, artifact in enumerate(items) if artifact.pinned}
    protected.update(order[: policy.min_latest])

    keep_indices = set(protected)
    keep_indices |= _select_buckets(order, stamps, policy.hourly, _hour_key)
    keep_indices |= _select_buckets(order, stamps, policy.daily, _day_key)
    keep_indices |= _select_buckets(order, stamps, policy.weekly, _week_key)
    keep_indices |= _select_buckets(order, stamps, policy.monthly, _month_key)

    plan = RetentionPlan(
        keep=[items[i] for i in order if i in keep_indices],
        prune=[items[i] for i in order if i not in keep_indices],
    )
    marked = {id(artifact) for artifact in plan.prune}
    if any(id(items[i]) in marked for i in protected):
        raise RuntimeError("retention plan would delete a protected artifact")
    return plan
